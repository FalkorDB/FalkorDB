#!/usr/bin/env python3
"""Lean-free checks of a re-prove patch, for proof_gate.sh (run from proofs-src/
with the patch staged).

Usage: proof_gate_checks.py <base sha> <impact.json> <verdicts.json> <added_theorems.json out> <trusted root>

<base sha> is the PR head the patch was made for; <trusted root> a checkout of
the PR's base commit holding its proofs/ tree.

Prints the Markdown report; its last line holds the tags REJECT (drop the patch),
UNBUILT (the PR head changes what building runs, so the gate must not build it),
HELD (a theorem statement, its context or a coverage row changed) and INCOMPLETE
(a changed function has no valid verdict).
"""
import json, os, re, subprocess, sys
base, impact_path, verdicts_path, added_path, trusted_root = sys.argv[1:]

def git(*a):
    return subprocess.run(['git', *a], capture_output=True, text=True).stdout

def read_json(path):
    with open(path) as f:
        return json.load(f)

# The declaration parser (what a theorem statement and its context are) is
# shared with claims.py: lean_decls.py from this file's own directory (the
# trusted base checkout), compiled from its source, never found through sys.path.
_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lean_decls.py')
_decls = {'__file__': _path, '__name__': 'lean_decls'}
with open(_path, encoding='utf-8') as _f:
    exec(compile(_f.read(), _path, 'exec'), _decls)
decls, strip_comments = _decls['decls'], _decls['strip_comments']

problems = []
# Build-time code added to a .lean file: code that runs while Lean elaborates,
# and unproven declarations. Each file is compared after stripping its comments,
# before and after the patch, so a word inside a doc comment does not count and
# uncommenting existing code (a deletion-only hunk) does.
FORBID = re.compile(r'(#eval|#exec|#exit|\brun_cmd\b|\brun_elab\b|\brun_meta\b|\brun_tac\b|'
                    r'\binitialize\b|\bbuiltin_initialize\b|\belab\b|\belab_rules\b|'
                    r'\bmacro_rules\b|\bIO\b|\bunsafe\b|\bimplemented_by\b|\bextern\b|'
                    # A syntax quotation: only metaprogramming uses one, and text
                    # in it (`(command| theorem t : False := ...)) is not a declaration.
                    r'`\(|'
                    # Turns an elaboration error into a passing build, so a theorem
                    # under it would be counted as compiled though it failed.
                    r'#guard_msgs|'
                    r'\baxiom\b|\bsorry\b|\badmit\b|\bsorryAx\b|AXIOM-OK)')
# The part of FORBID that runs code while Lean builds (the rest only leaves a
# theorem unproven, which lean_ci.sh reports).
BUILDTIME = re.compile(FORBID.pattern.replace(r'|\baxiom\b|\bsorry\b|\badmit\b|\bsorryAx\b|AXIOM-OK', ''))
assert BUILDTIME.pattern != FORBID.pattern and not BUILDTIME.search('sorry')

def added_lines(before_text, after_text, pattern):
    """(line number, match, line) for each line of after_text matching pattern that
    before_text did not have: the lines it had stay allowed, once each."""
    before = {}
    for line in strip_comments(before_text).split('\n'):
        if pattern.search(line):
            before[line.strip()] = before.get(line.strip(), 0) + 1
    out = []
    for n, line in enumerate(strip_comments(after_text).split('\n'), 1):
        m = pattern.search(line)
        if not m:
            continue
        if before.get(line.strip(), 0):
            before[line.strip()] -= 1
            continue
        out.append((n, m.group(1), line.strip()))
    return out

for f in git('diff', '--cached', '--name-only', '--no-renames', '--diff-filter=AM', '--', '*.lean').split():
    for n, what, line in added_lines(git('show', f'{base}:{f}'), git('show', f':{f}'), FORBID):
        problems.append(f'- `{f}:{n}` adds `{what}`: `{line[:120]}`')
if problems:
    print('Patch dropped: it adds build-time code or an unproven declaration:')
    print('\n'.join(problems))
    print('REJECT')
    sys.exit(0)

# The PR head itself, with the patch, against the PR's base: building runs the
# head's Lake configuration (a lakefile.lean is Lean code Lake executes, and a
# manifest or toolchain picks what else runs) and every build-time command in
# its .lean files. The checks above only saw the patch, so a head that changes
# any of these is not built: its result could not be trusted, nor could the
# gate's own outputs, which such code could rewrite.
BUILD_INPUTS = re.compile(r'^proofs/[^/]+/(lakefile\.lean|lakefile\.toml|lean-toolchain|lake-manifest\.json)$')

def trusted(path):
    p = os.path.join(trusted_root, path)
    if not os.path.isfile(p):
        return None
    with open(p, encoding='utf-8', errors='replace') as fh:
        return fh.read()

def trusted_files():
    root = os.path.join(trusted_root, 'proofs')
    for d, _, names in os.walk(root):
        for name in names:
            yield os.path.relpath(os.path.join(d, name), trusted_root)

untrusted = []
head_files = set(git('ls-files', '--', 'proofs').split())
# Only regular files: a symlink is read here by its target's name while Lake
# follows it to content nothing checked, and a submodule is someone else's tree.
for entry in git('ls-files', '-s', '--', 'proofs').splitlines():
    mode, _, rest = entry.partition(' ')
    path = rest.split('\t', 1)[-1]
    if mode in ('120000', '160000'):
        untrusted.append(f'- `{path}` is a {"symlink" if mode == "120000" else "submodule"}')
# Build outputs in the tree would pass for this build's: the fresh-.olean check
# trusts that this runner produced every .olean it finds.
for f in sorted(head_files):
    if '/.lake/' in f or f.endswith(('.olean', '.ilean')):
        untrusted.append(f'- `{f}` is a tracked build output')
for f in sorted({p for p in head_files | set(trusted_files()) if BUILD_INPUTS.match(p)}):
    if (git('show', f':{f}') if f in head_files else None) != trusted(f):
        untrusted.append(f'- `{f}` differs from the base branch')
changed_lean = []
for f in sorted(p for p in head_files if p.endswith('.lean')):
    now, was = git('show', f':{f}'), trusted(f)
    if now != was:
        changed_lean.append(f)
    for n, what, line in added_lines(was or '', now, BUILDTIME):
        untrusted.append(f'- `{f}:{n}` adds `{what}`: `{line[:120]}`')
# Every .lean file the PR or the patch adds or changes against the base: the
# gate checks each was built (a fresh .olean), not only the patch's.
with open(os.path.join(os.path.dirname(added_path), 'changed_lean.txt'), 'w') as out:
    out.write(''.join(f + '\n' for f in changed_lean))
if untrusted:
    print('Not built: the PR changes what building the proofs runs, so the gate would run code it has not '
          'checked. Review these by hand; the `Lean proofs` check builds the PR as usual:')
    print('\n'.join(untrusted))

held = []
# Existing theorems: the statement and the context above it must be unchanged.
files = git('diff', '--cached', '--name-only', '--no-renames', '--diff-filter=MD', '--', '*.lean').split()
for f in files:
    old, new = decls(git('show', f'{base}:{f}')), decls(git('show', f':{f}'))
    for name, st in old.items():
        if name not in new:
            held.append(f'- `{f}` `{name}`: removed')
        elif st is None or new[name] is None:
            held.append(f'- `{f}` `{name}`: name declared more than once; review by hand')
        elif new[name][0] != st[0]:
            held.append(f'- `{f}` `{name}`: statement changed')
        elif new[name][1] != st[1]:
            came = [c for c in new[name][1] if c not in st[1]]
            gone = [c for c in st[1] if c not in new[name][1]]
            what = '; '.join([f'adds `{c[:80]}`' for c in came] + [f'removes `{c[:80]}`' for c in gone]) or 'reordered'
            held.append(f'- `{f}` `{name}`: context above it changed ({what})')

# The theorems the patch adds: fully qualified names of declarations in the
# patched .lean files (comments stripped, so neither a comment nor a Markdown
# file counts). lean_ci.sh builds them below; the report job posts a
# counterexample review only for a theorem named here.
added_thms = []
for f in git('diff', '--cached', '--name-only', '--no-renames', '--diff-filter=AM', '--', '*.lean').split():
    old, new = decls(git('show', f'{base}:{f}')), decls(git('show', f':{f}'))
    added_thms += [n for n, st in new.items() if st is not None and n not in old]
with open(added_path, 'w') as out:
    json.dump(sorted(set(added_thms)), out)

# COVERAGE.tsv: no existing function may lose its row or move to a worse bucket
# (a function counts no better than its worst row). A row that claims more
# coverage than before (a new row above NOT COVERED, or a better bucket) is held
# too: its Lean names are free text, so nothing here checks they prove that
# function.
RANK = {b: i for i, b in enumerate(['PROVEN', 'CONDITIONAL', 'AXIOMATISED', 'MODELLED', 'NOT COVERED', 'TEST-ONLY'])}
# coverage.sh's bucket aliases: a row it counts in a bucket must rank here as that bucket.
ALIASES = {'AXIOMATIZED': 'AXIOMATISED', 'MODELED': 'MODELLED', 'NOT_COVERED': 'NOT COVERED',
           'NOTCOVERED': 'NOT COVERED', 'UNCOVERED': 'NOT COVERED', 'TEST_ONLY': 'TEST-ONLY',
           'TESTONLY': 'TEST-ONLY', 'COND': 'CONDITIONAL'}

def bucket(cols):
    b = cols[3].strip().upper()
    b = ALIASES.get(b.replace(' ', '_'), ALIASES.get(b, b))
    if b == 'NOT COVERED' and len(cols) > 4 and cols[4].strip().upper().startswith('TEST-ONLY'):
        b = 'TEST-ONLY'
    return b

def worst(text):
    # Read rows as coverage.sh does: a header anywhere (or none), '#' comments,
    # buckets in any case or alias. Skipping only the first line would let a
    # row put above the header count in coverage.sh yet go unseen here.
    out = {}
    for line in text.splitlines():
        cols = line.split('\t')
        if len(cols) < 4 or cols[0].strip().lower() == 'file' or not cols[0].strip() or line.startswith('#'):
            continue
        key, rank = (cols[0], cols[1]), RANK.get(bucket(cols), len(RANK))
        out[key] = max(out.get(key, rank), rank)
    return out

impact = read_json(impact_path)
gone_ok = {(r.get('file'), r.get('fn')) for r in impact.get('removed', []) if isinstance(r, dict)}

def bare(key):
    # pr_impact.load_rows()'s name: `Lexer::set_pos` -> `set_pos`, `f/Arm` -> `f`.
    name = key[1].strip().split('/')[0].split('::')[-1].split('.')[-1].split('(')[0].strip()
    return (key[0].strip().lstrip('./'), name)

# A: an added COVERAGE.tsv starts from no rows, so its claims are held too.
for f in git('diff', '--cached', '--name-only', '--no-renames', '--diff-filter=AMD', '--', 'proofs/*/COVERAGE.tsv').split():
    old, new = worst(git('show', f'{base}:{f}')), worst(git('show', f':{f}'))
    names = {v: k for k, v in RANK.items()}
    for key, rank in old.items():
        if key not in new and bare(key) not in gone_ok:
            held.append(f'- `{f}` `{key[0]}` `{key[1]}`: coverage row removed')
        elif key in new and new[key] > rank:
            held.append(f'- `{f}` `{key[0]}` `{key[1]}`: coverage {names.get(rank, "?")} → {names.get(new[key], "unknown bucket")}')
    for key, rank in new.items():
        was = old.get(key, RANK['NOT COVERED'])
        if rank < was:
            held.append(f'- `{f}` `{key[0]}` `{key[1]}`: claims {names.get(rank)} (was {names.get(old[key]) if key in old else "no row"}); check its Lean names prove it')
if held:
    print('Held for review: an existing theorem statement, the context above one, or a coverage row changed:')
    print('\n'.join(held))

VERDICTS = {'unchanged', 'model updated', 'counterexample'}
# A counterexample is posted as a review only with all of these (as in the report job).
CEX_FIELDS = ('theorem', 'why', 'repro', 'before', 'after')
try:
    records = [v for v in read_json(verdicts_path) if isinstance(v, dict)]
    keys = [(str(v['file']), str(v['fn']), int(v['line'])) for v in records]
    given_full = dict(zip(keys, records))
    dups = sorted({k for k in keys if keys.count(k) > 1})
except Exception:
    given_full, dups = {}, []
given = {k: v.get('verdict') if isinstance(v.get('verdict'), str) else None for k, v in given_full.items()}
missing = [c for c in impact['changed']
           if given.get((c['file'], c['fn'], int(c['line']))) not in VERDICTS
           or (c['file'], c['fn'], int(c['line'])) in dups]
noname = [k for k, v in given.items() if v in VERDICTS and not given_full[k].get('theorems')]
nocex = [k for k, v in given.items() if v == 'counterexample'
         and not all(isinstance(given_full[k].get(f), str) and given_full[k].get(f).strip()
                     for f in CEX_FIELDS)]
if nocex:
    print('Counterexamples missing theorem, why, repro, before or after, so not posted as a review (reported, not gated):')
    print('\n'.join(f'- `{f}` `{fn}` (line {ln})' for f, fn, ln in nocex))
if noname:
    print('Verdicts that name no Lean theorem (reported, not gated):')
    print('\n'.join(f'- `{f}` `{fn}` (line {ln})' for f, fn, ln in noname))
if missing:
    print('No valid verdict for:')
    print('\n'.join(f"- `{c['file']}` `{c['fn']}` (line {c['line']})" for c in missing))
print('UNBUILT' if untrusted else '', 'HELD' if held else '', 'INCOMPLETE' if missing else '')
