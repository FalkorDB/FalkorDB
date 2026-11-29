#!/usr/bin/env python3
"""Claims: the entries of proofs/<project>/CLAIMS.md and the Lean text tagged with them.

The format is proofs/CLAIMS-TEMPLATE.md's. Under `## Claims`, each claim is an
entry headed `### <ID>` (such as `### BT-1`) that runs to the next heading of
level 3 or less; its `Needs:` and `Checked by:` lines say what evidence the
claim needs and has, and a `Withdrawn:` line retires it. The Lean definition
that states a claim, and every theorem that proves it, carry `-- CLAIM: <ID>`
at the end of the line holding the `def`/`abbrev`/`theorem`/`lemma` keyword
(several IDs: `-- CLAIM: BT-1, BT-3`).

A tagged declaration's Lean text is, for a theorem or lemma, its statement (the
signature up to `:=`, read by lean_decls.py exactly as the proof-apply gate
reads it), and for a definition, its whole text with the docstring directly
above it, up to the next declaration.

The check fails when, against --base:
  - a claim's tagged Lean text changed (a declaration tagged, untagged, added,
    removed or edited), but its entry did not;
  - its entry changed, but none of its tagged Lean text did. An edit to the
    `Needs:` and `Checked by:` lines alone is not a change here, and a claim
    nothing is tagged with, in base or head, is exempt;
and, with or without --base, when CLAIMS.md is malformed (a `###` heading under
`## Claims` that is not an ID, or an ID twice) or a tag is not on a declaration
line, names a malformed ID, or names no live entry.

The report, which never fails, gives each project with a CLAIMS.md "N of M
claims proved" (a claim is proved when a theorem or lemma carries its tag;
withdrawn claims are not counted) and lists the claims not proved, with their
Needs and Checked by lines.

A project with no CLAIMS.md and no tag, in base or head, prints nothing.

Usage: claims.py [--base REV] [--failed FILE] [PROJECT ...]
  PROJECT names a directory next to this script (default: every Lake project there). The head side is the work
  tree; --base is a commit of the same repository. --failed writes the names
  of the failing projects to FILE, one per line. Exit status 1 iff the check
  fails.
"""
import argparse
import bisect
import os
import re
import subprocess
import sys
import types
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load_source(path, name):
    """The module in the .py file `path`, compiled from its source. Never through
    sys.path or a bytecode cache: the proof-apply gate runs this file inside a
    PR's proofs/ tree (copied there from the base), where a PR could add a
    package, an extension module or an unchecked .pyc that an import would prefer."""
    module = types.ModuleType(name)
    module.__file__ = path
    with open(path, encoding='utf-8') as f:
        exec(compile(f.read(), path, 'exec'), module.__dict__)
    return module


_decls = load_source(os.path.join(HERE, 'lean_decls.py'), 'lean_decls')
CONTEXT_RE, MODIFIERS, NEXT_RE, blank_strings, declarations, squash, statement, strip_comments = (
    _decls.CONTEXT_RE, _decls.MODIFIERS, _decls.NEXT_RE, _decls.blank_strings, _decls.declarations,
    _decls.squash, _decls.statement, _decls.strip_comments)
ID_RE = re.compile(r'[A-Z][A-Z0-9]*-[1-9][0-9]*')
TAG_RE = re.compile(r'--\s*CLAIM:(.*)')
# A comment that looks like a tag naming an ID but is not spelt as one
# (`-- Claim: BT-1`, `-- CLAIM : BT-1`, `-- CLAIMS: BT-1`, `--- CLAIM: BT-1`).
LOOSE_TAG_RE = re.compile(r'-{2,}\s*claims?\s*:\s*[A-Za-z][A-Za-z0-9]*-[0-9]', re.I)
# Text worth parsing for tags, as a quick filter (also for `git grep` on the base).
TAG_TEXT_RE = re.compile(r'\bclaims?\s*:', re.I)
TAG_TEXT_GREP = r'(^|[^[:alnum:]_])[Cc][Ll][Aa][Ii][Mm][Ss]?[[:space:]]*:'
CLAIM_HEAD_RE = re.compile(r'(?P<kind>theorem|lemma|def|abbrev)\s+(?P<name>[^\s(:{\[]+)')
# A heading of level 1-3: hashes, then a space or tab and its title, or nothing (`###` alone).
HEADING_RE = re.compile(r'(#{1,3})(?:[ \t]+(.*))?')
FIELD_RE = re.compile(r'(Needs|Checked by|Withdrawn):')
FENCE_RE = re.compile(r'(```|~~~)')
MODIFIER_TAIL_RE = re.compile(r'(?:private|protected|noncomputable|partial|unsafe|nonrec)\Z')
# Commands neither NEXT_RE nor CONTEXT_RE lists that also end a definition's text.
OTHER_COMMAND_RE = re.compile(r'^' + MODIFIERS + r'(?:macro_rules|elab_rules|elab|alias|deriving|'
                              r'declare_syntax_cat|initialize|add_decl_doc)\b', re.M)


class Entry:
    """One `### <ID>` entry of CLAIMS.md.

    body:      the whole entry, whitespace collapsed (the forward rule compares it)
    statement: the entry without its Needs/Checked by/Withdrawn lines (the
               reverse rule compares it)
    """

    def __init__(self, cid, line):
        self.id, self.line = cid, line
        self.lines, self.fields = [], {}

    def finish(self):
        text, field = [], None
        for raw in self.lines:
            s = raw.strip()
            m = FIELD_RE.match(s)
            if m:
                field = m.group(1)
                self.fields[field] = s[m.end():].strip()
            elif field and s:
                self.fields[field] += ' ' + s      # a field wrapped onto the next line
            else:
                field = None
                text.append(raw)
        self.body = ' '.join(' '.join(self.lines).split())
        self.statement = ' '.join(' '.join(text).split())
        self.withdrawn = 'Withdrawn' in self.fields
        return self


def parse_claims(text, path):
    """({ID: Entry}, [error]) for the text of one CLAIMS.md."""
    entries, errors = {}, []
    section, entry, fence = None, None, None
    for n, raw in enumerate(text.split('\n'), 1):
        line = raw.rstrip()
        if fence:
            if line.lstrip().startswith(fence):
                fence = None
            if entry:
                entry.lines.append(line)
            continue
        if m := FENCE_RE.match(line.lstrip()):
            fence = m.group(1)
            if entry:
                entry.lines.append(line)
            continue
        h = HEADING_RE.fullmatch(line)
        if not h:
            if entry:
                entry.lines.append(line)
            continue
        if entry:
            entries[entry.id] = entry.finish()
            entry = None
        level, title = len(h.group(1)), (h.group(2) or '').strip()
        if level < 3:
            section = title if level == 2 else None
        elif section == 'Claims':
            if not ID_RE.fullmatch(title):
                errors.append(f'{path}:{n}: heading `{line}` under `## Claims` is not a claim ID '
                              f'(such as `BT-1`)')
            elif title in entries:
                errors.append(f'{path}:{n}: claim {title} has a second entry (the first is at line '
                              f'{entries[title].line})')
            else:
                entry = Entry(title, n)
    if entry:
        entries[entry.id] = entry.finish()
    return entries, errors


def open_bracket(code, i):
    """Index of the `[` matching the `]` at code[i], or -1."""
    depth = 0
    for j in range(i, -1, -1):
        depth += (code[j] == ']') - (code[j] == '[')
        if depth == 0:
            return j
    return -1


def block_comments(text, i, end):
    """(start, end) of each outermost `/- -/` comment in text[i:end]; `--` comments skipped."""
    out = []
    while i < end:
        if text.startswith('--', i):
            nl = text.find('\n', i, end)
            i = end if nl < 0 else nl
        elif text.startswith('/-', i):
            start, depth, i = i, 1, i + 2
            while i < end and depth:
                if text.startswith('/-', i):
                    depth, i = depth + 1, i + 2
                elif text.startswith('-/', i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            out.append((start, i))
        else:
            i += 1
    return out


def docstring_above(text, code, k):
    """The last `/-- ... -/` docstring above the declaration whose keyword is at
    offset k, with only comments, attributes and modifiers between (where Lean
    still attaches it), or ''. `code` is `text` with comments and strings blanked."""
    j = k
    while True:                 # back over blanks (comments included), modifiers and attributes
        while j and code[j - 1] in ' \t\n':
            j -= 1
        m = MODIFIER_TAIL_RE.search(code, max(0, j - 16), j)
        if m and (m.start() == 0 or not (code[m.start() - 1].isalnum() or code[m.start() - 1] in "_'.")):
            j = m.start()
            continue
        if j and code[j - 1] == ']' and (a := open_bracket(code, j - 1)) > 0 and code[a - 1] == '@':
            j = a - 1
            continue
        break
    docs = [(a, b) for a, b in block_comments(text, j, k) if text.startswith('/--', a)]
    return text[docs[-1][0]:docs[-1][1]] if docs else ''


def definition_end(src, k):
    """Where the definition whose name ends at k stops: the next command NEXT_RE
    knows (a declaration, namespace, section, end, open, ...), or the next other
    command (notation, macro, syntax, universe, ...) at the start of a line."""
    ends = [m.start() for m in (NEXT_RE.search(src, k),) if m]
    ends += [m.start() for m in CONTEXT_RE.finditer(src, k) if src[m.start()] not in ' \t'][:1]
    ends += [m.start() for m in (OTHER_COMMAND_RE.search(src, k),) if m]
    return min(ends, default=len(src))


def tagged(text, path):
    """([(ID, kind, name, Lean text, line)], [error]) for one .lean file."""
    if not TAG_TEXT_RE.search(text):
        return [], []
    comments = []
    strip_comments(text, comments)
    tags = [(o, m.group(1)) for o, c in comments if (m := TAG_RE.match(c))]
    loose = [o for o, c in comments if not TAG_RE.match(c) and LOOSE_TAG_RE.match(c)]
    if not tags and not loose:
        return [], []
    src, found = declarations(text, CLAIM_HEAD_RE)
    code = blank_strings(src)
    starts = [0] + [i + 1 for i, c in enumerate(text) if c == '\n']
    line_of = lambda off: bisect.bisect_right(starts, off)  # noqa: E731
    decl_lines = {line_of(d[1].start()) for d in found}
    # On a declaration line a near-miss is a misspelt tag; elsewhere it may be prose.
    errors = [f'{path}:{line_of(o)}: write the tag exactly as `-- CLAIM: <ID>`' for o in loose
              if line_of(o) in decl_lines]
    out = []
    for off, rest in tags:
        ln = line_of(off)
        on_line = [d for d in found if d[1].start() < off and line_of(d[1].start()) == ln]
        ids = [x.strip() for x in rest.split(',')]
        if not on_line:
            errors.append(f'{path}:{ln}: `-- CLAIM:` is not at the end of a def, abbrev, theorem or lemma line')
            continue
        if not all(ID_RE.fullmatch(x) for x in ids):
            errors.append(f'{path}:{ln}: `-- CLAIM:{rest}` does not name claim IDs (`-- CLAIM: BT-1, BT-3`)')
            continue
        name, m, _ = on_line[-1]
        kind = m.group('kind')
        if kind in ('theorem', 'lemma'):
            lean = statement(src, m.end())
        else:
            lean = squash(docstring_above(text, code, m.start()) + '\n' + src[m.start():definition_end(src, m.end())])
        for cid in dict.fromkeys(ids):
            out.append((cid, kind, name, lean, ln))
    return out, errors


class State:
    """A project's claims on one side (base or head)."""

    def __init__(self, project, claims_text, lean_files):
        self.project = project
        self.path = f'{project}/CLAIMS.md'
        self.has_file = claims_text is not None
        self.entries, self.errors = parse_claims(claims_text, self.path) if self.has_file else ({}, [])
        self.tags = defaultdict(list)          # ID -> sorted [(kind, name, Lean text)]
        self.where = defaultdict(list)         # ID -> ['File.lean:line']
        for rel, text in sorted(lean_files.items()):
            found, errors = tagged(text, rel)
            self.errors += errors
            for cid, kind, name, lean, ln in found:
                self.tags[cid].append(('theorem' if kind == 'lemma' else kind, name, lean))
                self.where[cid].append(f'{rel}:{ln}')
        for v in self.tags.values():
            v.sort()

    def active(self):
        return self.has_file or bool(self.tags) or bool(self.errors)

    def proved(self, cid):
        return any(kind == 'theorem' for kind, _, _ in self.tags.get(cid, []))


def nested_projects(paths, project):
    """Directories below `project` that hold their own Lake project (lean_ci.sh skips them too)."""
    return {os.path.dirname(p) for p in paths
            if os.path.basename(p) in ('lakefile.toml', 'lakefile.lean') and os.path.dirname(p) != project}


def skipped(rel, nested):
    parts = rel.split('/')
    return any(x.startswith('.') for x in parts[:-1]) or any(rel.startswith(d + '/') for d in nested)


def read(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return f.read()


def head_state(proofs, project):
    """The work tree's claims for `project`."""
    root = os.path.join(proofs, project)
    claims_path = os.path.join(root, 'CLAIMS.md')
    all_files = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if not d.startswith('.'))
        all_files += [os.path.relpath(os.path.join(dp, f), proofs).replace(os.sep, '/') for f in fns]
    nested = nested_projects(all_files, project)
    lean = {}
    for rel in all_files:
        if rel.endswith('.lean') and not skipped(rel, nested):
            text = read(os.path.join(proofs, rel))
            if TAG_TEXT_RE.search(text):
                lean[rel] = text
    return State(project, read(claims_path) if os.path.isfile(claims_path) else None, lean)


def git(top, *args, ok=(0,)):
    r = subprocess.run(['git', '-C', top, *args], capture_output=True, text=True, encoding='utf-8',
                       errors='surrogateescape')
    if r.returncode not in ok:
        sys.exit(f'claims.py: git {" ".join(args)} failed: {r.stderr.strip()}')
    return r.stdout


def base_states(proofs, base, projects):
    """{project: State} for commit `base`; reads only CLAIMS.md and the .lean files that may hold a tag."""
    # From the directory above proofs/, never from inside it: git looks for a
    # repository starting where it runs, and in the proof-apply gate proofs/ is the
    # PR's, which could make it look like a bare repository with a config of its own.
    top = git(os.path.dirname(os.path.realpath(proofs)), 'rev-parse', '--show-toplevel').strip()
    sha = git(top, 'rev-parse', '--verify', '--quiet', f'{base}^{{commit}}').strip()
    rel = os.path.relpath(os.path.realpath(proofs), os.path.realpath(top)).replace(os.sep, '/')
    prefix = '' if rel == '.' else rel + '/'
    specs = [f'{prefix}{p}/' for p in projects]
    # NUL-separated, so paths come raw: by default git quotes a path with a non-ASCII
    # character (`"proofs/demo/Caf\303\251.lean"`), which would match no project.
    listed = git(top, 'ls-tree', '-r', '-z', '--name-only', sha, '--', *specs).split('\0') if specs else []
    hits = set(git(top, 'grep', '-l', '-z', '-E', TAG_TEXT_GREP, sha, '--', *specs, ok=(0, 1)).split('\0')) if specs else set()
    out = {}
    for p in projects:
        mine = [f[len(prefix):] for f in listed if f.startswith(f'{prefix}{p}/')]
        nested = nested_projects(mine, p)
        claims = git(top, 'show', f'{sha}:{prefix}{p}/CLAIMS.md') if f'{p}/CLAIMS.md' in mine else None
        lean = {f: git(top, 'show', f'{sha}:{prefix}{f}') for f in mine
                if f.endswith('.lean') and not skipped(f, nested) and f'{sha}:{prefix}{f}' in hits}
        out[p] = State(p, claims, lean)
    return out


def describe(before, after):
    """What changed between two sorted [(kind, name, Lean text)] lists, in words."""
    b, a = defaultdict(list), defaultdict(list)
    for kind, name, lean in before:
        b[(kind, name)].append(lean)
    for kind, name, lean in after:
        a[(kind, name)].append(lean)
    out = []
    for kind, name in sorted(set(b) | set(a), key=lambda x: (x[1], x[0])):
        what = 'statement' if kind == 'theorem' else 'text'
        if (kind, name) not in b:
            out.append(f'{kind} {name} newly tagged')
        elif (kind, name) not in a:
            out.append(f'{kind} {name} untagged or removed')
        elif sorted(b[(kind, name)]) != sorted(a[(kind, name)]):
            out.append(f'{what} of {kind} {name} changed')
    return '; '.join(out)


def check(head, base=None):
    """The check's findings for one project, as messages."""
    out = list(head.errors)
    for cid in sorted(head.tags):
        where = ', '.join(head.where[cid])
        if cid not in head.entries:
            has = f'{head.path} has no entry for it' if head.has_file else f'{head.project} has no CLAIMS.md'
            out.append(f'{cid}: tagged at {where}, but {has}')
        elif head.entries[cid].withdrawn:
            out.append(f'{cid}: tagged at {where}, but its entry ({head.path}:{head.entries[cid].line}) is withdrawn')
    if base is None:
        return out
    for cid in sorted(set(base.tags) | set(head.tags) | set(base.entries) | set(head.entries)):
        tb, th = base.tags.get(cid, []), head.tags.get(cid, [])
        eb, eh = base.entries.get(cid), head.entries.get(cid)
        if eh is None or eb is None or eh.withdrawn:
            continue                # added, removed or withdrawn: changed; a tag left on it is reported above
        if tb != th and eb.body == eh.body:
            out.append(f'{cid}: its Lean text changed ({describe(tb, th)}), but its entry '
                       f'({head.path}:{eh.line}) did not. Update the entry to match, or undo the Lean change.')
        elif tb == th and tb and eb.statement != eh.statement:
            names = ', '.join(f'{kind} {name}' for kind, name, _ in th)
            out.append(f'{cid}: its entry ({head.path}:{eh.line}) changed, but none of its tagged Lean text did '
                       f'({names}). Change the Lean to match, or undo the entry change; edits to the Needs: '
                       f'and Checked by: lines alone are allowed.')
    return out


def summary(state):
    """(proved, live, [(ID, Entry)] not proved) for a project's CLAIMS.md."""
    live = [(cid, e) for cid, e in sorted(state.entries.items()) if not e.withdrawn]
    unproved = [(cid, e) for cid, e in live if not state.proved(cid)]
    return len(live) - len(unproved), len(live), unproved


def report(state):
    """The stated-but-not-proved report for one project, as lines."""
    if not state.has_file:
        return []
    proved, live, unproved = summary(state)
    out = [f'{proved} of {live} claims proved' + ('. Not proved:' if unproved else '.')]
    for cid, e in unproved:
        if state.tags.get(cid):
            lean = 'stated in Lean (' + ', '.join(name for _, name, _ in state.tags[cid]) + ')'
        elif e.fields.get('Needs', 'proved').lower().startswith('proved'):
            lean = 'not stated in Lean'
        else:
            lean = ''           # a tested, benchmarked or assumed claim gets no Lean definition
        fields = '; '.join(f'{k}: {e.fields[k]}' for k in ('Needs', 'Checked by') if k in e.fields)
        out.append(f'  {cid}: ' + '. '.join(x for x in (lean, fields) if x))
    return out


def project_tags(proofs, project):
    """{fully qualified name: [ID]} for the declarations tagged in the work tree of `project`."""
    names = defaultdict(list)
    state = head_state(proofs, project)
    for cid, decls in state.tags.items():
        for _, name, _ in decls:
            names[name].append(cid)
    return {k: sorted(set(v)) for k, v in names.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--base')
    ap.add_argument('--failed')
    ap.add_argument('projects', nargs='*')
    a = ap.parse_args()
    projects = [p.strip('/') for p in a.projects] or sorted(
        d for d in os.listdir(HERE)
        if os.path.isfile(os.path.join(HERE, d, 'lakefile.toml')) or os.path.isfile(os.path.join(HERE, d, 'lakefile.lean')))
    heads = {p: head_state(HERE, p) for p in projects}
    bases = base_states(HERE, a.base, projects) if a.base else {}
    failed, lines = [], []
    for p in projects:
        head, base = heads[p], bases.get(p)
        if not head.active() and not (base and base.active()):
            continue
        findings = check(head, base)
        if findings:
            failed.append(p)
        lines.append(f'{p:22} {"CLAIMS OUT OF STEP" if findings else "claims ok"}')
        lines += [f'    {f}' for f in findings] + [f'    {r}' for r in report(head)]
    if lines:
        print('claims (CLAIMS.md and -- CLAIM: tags' + (f', against {a.base}' if a.base else '') + '):')
        print('\n'.join(lines))
    if a.failed:
        with open(a.failed, 'w') as f:
            f.write(''.join(p + '\n' for p in failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
