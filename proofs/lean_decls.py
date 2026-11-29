#!/usr/bin/env python3
"""Lean declarations and their statements, read from source text without Lean.

Shared by proof_gate_checks.py (the proof-apply gate holds a patch that changes
a theorem's statement or the context above it) and claims.py (the claim-tag
check pairs a claim-tagged declaration with its CLAIMS.md entry), so the two
agree on what a statement is.
"""
import re

# A character literal such as '"' (not the prime in a name like h'): it holds no
# string, comment or bracket, so the scanners below copy it as it is.
CHAR_RE = re.compile(r"(?<![\w'.!?])'(?:\\(?:u\{[0-9A-Fa-f]+\}|x[0-9A-Fa-f]{2}|.)|[^\\'\n])'")

def strip_comments(src, line_comments=None):
    """Blank -- and nested /- -/ comments, keeping string literals and newlines.

    When `line_comments` is a list, each blanked `--` comment is appended to it as
    (offset, text): a real comment, never `--` inside a string or a block comment.
    """
    out, i, n, depth, in_str = [], 0, len(src), 0, False
    while i < n:
        c = src[i]
        if in_str:
            if c == '\\' and i + 1 < n:
                out.append(src[i:i + 2]); i += 2; continue
            if c == '"':
                in_str = False
            out.append(c); i += 1; continue
        if depth == 0 and c == "'" and (m := CHAR_RE.match(src, i)):
            out.append(m.group(0)); i = m.end(); continue
        if depth == 0 and c == '"':
            in_str = True; out.append(c); i += 1; continue
        if src.startswith('/-', i):
            depth += 1; out.append('  '); i += 2; continue
        if depth and src.startswith('-/', i):
            depth -= 1; out.append('  '); i += 2; continue
        if depth:
            out.append('\n' if c == '\n' else ' '); i += 1; continue
        if src.startswith('--', i):
            j = src.find('\n', i)
            j = n if j < 0 else j
            if line_comments is not None:
                line_comments.append((i, src[i:j]))
            out.append(' ' * (j - i)); i = j; continue
        out.append(c); i += 1
    return ''.join(out)

def blank_strings(src):
    """src with the inside of every string literal blanked (same length), so a
    declaration keyword inside a string is not taken for a declaration."""
    return re.sub(CHAR_RE.pattern + r'|"(?:\\.|[^"\\])*"',
                  lambda m: m.group(0) if m.group(0)[0] == "'" else '"' + re.sub(r'[^\n]', ' ', m.group(0)[1:-1]) + '"', src)

HEAD_RE = re.compile(r'(?:theorem|lemma)\s+(?P<name>[^\s(:{\[]+)')
# `mutual ... end` is a scope too: its `end` must not close the namespace around it.
NS_RE = re.compile(r'^\s*(?:noncomputable[ \t]+)?(namespace|section|mutual|end)\b[ \t]*([^\s]*)', re.M)
# Where the next command starts: the limit of a statement with no `:=`.
NEXT_RE = re.compile(r'\n(?=[ \t]*(?:@\[[^\n]*\][ \t\n]*)?(?:(?:private|protected|noncomputable|partial|unsafe|nonrec)[ \t]+)*'
                     r'(?:theorem|lemma|def|abbrev|instance|example|structure|inductive|class|opaque|axiom|'
                     r'namespace|section|end|mutual|open|variable|set_option|attribute|#)\b)')

BINDER_RE = re.compile(r"(?:let|have|letI|haveI)(?![\w'!?])")
# What opens match arms inside a statement, so its `|` lines are not clauses.
MATCH_OPEN_RE = re.compile(r"\bwith\b|(?<![\w'.])(?:fun|λ)\s*\||\bfunction\b")

def statement(src, k):
    """Text from k to the first := outside brackets and strings.

    A theorem proved by equation clauses (`| pat => proof`, no `:=`) ends at its
    first clause instead: the line-leading `|` at the least indentation before
    the next command or the first `:=` (a `match` in the statement has its arms
    indented deeper).

    A `let`/`have` in the statement (`theorem t : let m := v; P m := proof`)
    owns the next `:=`, so the proof separator is the one after them. A binder
    with no `:=` of its own makes the statement run on to the next command,
    proof included: a proof edit is then held, never passed unseen.
    """
    depth, i, in_str, binders = 0, k, False, 0
    while i < len(src):
        c = src[i]
        if in_str:
            if c == '\\':
                i += 2; continue
            if c == '"':
                in_str = False
        elif c == "'" and (m := CHAR_RE.match(src, i)):
            i = m.end(); continue
        elif c == '"':
            in_str = True
        elif c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif (m := BINDER_RE.match(src, i)) and (i == 0 or not re.match(r"[\w.'!?]", src[i - 1])):
            binders += 1; i = m.end(); continue
        elif src.startswith(':=', i):
            if binders:
                binders -= 1; i += 2; continue
            if depth == 0:
                break
        i += 1
    nxt = NEXT_RE.search(src, k)
    stop = nxt.start() if nxt and nxt.start() < i else None
    bars = list(re.finditer(r'\n([ \t]*)\|', src[k:stop if stop is not None else i]))
    # Bars before the `:=` are clauses too when nothing above them opens a
    # match (`match .. with`, `fun |`, `λ |`, `function`): the `:=` was then
    # inside a clause's proof (`obtain ⟨a, b⟩ := h`, a `calc` step), not the
    # separator. The search runs through the first bar, so a `fun` that ends
    # its line is seen with the `|` that follows it.
    if bars and (stop is not None or not MATCH_OPEN_RE.search(src[k:k + bars[0].end()])):
        i = k + min(bars, key=lambda m: (len(m.group(1)), m.start())).start()
    elif stop is not None:
        i = stop
    return squash(src[k:i])

def squash(text):
    """`text` with its whitespace collapsed, outside string literals only."""
    parts = re.split(r'("(?:\\.|[^"\\])*")', text)
    return ''.join(p if p.startswith('"') else ' '.join(p.split()) + ' ' for p in parts).strip()

# Commands that change what an unchanged statement means: section variables
# (`variable (h : False)` + `include h` gives a theorem an impossible
# premise), name resolution (`open`), typeclass resolution (`instance`,
# `attribute [instance]`) and notation. Any attributes and modifiers may come
# first (`@[simp] private instance (priority := 2000) : LE Nat := ...`).
MODIFIERS = (r'(?:@\[[^\]]*\][ \t\n]*)*'
             r'(?:(?:private|protected|noncomputable|local|scoped|partial|unsafe|nonrec)[ \t]+)*')
CONTEXT_RE = re.compile(r'^[ \t]*' + MODIFIERS + r'(variable|include|omit|open|export|attribute|instance|notation|'
                        r'infix|infixl|infixr|prefix|postfix|macro|syntax|universe|set_option)\b', re.M)
# A declaration made an instance by attribute (`@[instance] def leAll : LE Nat`)
# changes typeclass resolution just as `instance` does.
INSTANCE_ATTR_RE = re.compile(r'^[ \t]*@\[[^\]]*\b(?:instance|default_instance)\b[^\]]*\]', re.M)

def command_text(src, k):
    """A command from k: its line plus the indented lines that continue it."""
    lines = src[k:].split('\n')
    out = [lines[0]]
    for line in lines[1:]:
        if not line.strip() or line[0] not in ' \t':
            break
        out.append(line)
    return ' '.join(' '.join(out).split())

def declarations(text, head=HEAD_RE):
    """(src, [(fully qualified name, match, context)]): `src` is `text` with its
    comments blanked (same offsets), and each declaration `head` finds (a regex
    with a `name` group; theorems and lemmas by default) comes in source order
    with its match in `src` and the context commands above it, as a tuple.

    The context is every namespace/section/end and context command above the
    declaration, so adding, editing or moving one changes it.
    """
    src = strip_comments(text)
    # Find commands with strings blanked; read their text from src (same offsets).
    code = blank_strings(src)
    scopes, events, ctx = [], [], []
    for m in NS_RE.finditer(code):
        events.append((m.start(), m.group(1), m.group(2)))
    for m in CONTEXT_RE.finditer(code):
        events.append((m.start(), 'context', command_text(src, m.start())))
    for m in INSTANCE_ATTR_RE.finditer(code):
        # The attribute and the whole declaration it marks, up to the next command.
        nxt = NEXT_RE.search(src, m.end())
        events.append((m.start(), 'context', ' '.join(src[m.start():nxt.start() if nxt else len(src)].split())))
    for m in head.finditer(code):
        if m.start() and code[m.start() - 1] not in ' \t\n]':
            continue
        events.append((m.start(), 'decl', m))
    found = []
    for pos, kind, arg in sorted(events, key=lambda e: e[0]):
        if kind in ('namespace', 'section', 'mutual'):
            # `namespace A.B` opens A, then B; `end B` closes only B.
            for part in (arg.split('.') if arg else ['']):
                scopes.append((kind, part))
            ctx.append(f'{kind} {arg}')
        elif kind == 'end':
            for _ in (arg.split('.') if arg else ['']):
                if scopes:
                    scopes.pop()
            ctx.append(f'end {arg}')
        elif kind == 'context':
            ctx.append(arg)
        else:
            ns = [name for k2, name in scopes if k2 == 'namespace' and name]
            found.append(('.'.join(ns + [arg.group('name')]), arg, tuple(ctx)))
    return src, found

def decls(text):
    """Fully qualified name -> (statement, the context commands before it, in order).

    A name seen twice maps to None. See declarations() for the context.
    """
    src, found = declarations(text)
    out = {}
    for full, m, ctx in found:
        out[full] = None if full in out else (statement(src, m.end()), ctx)
    return out
