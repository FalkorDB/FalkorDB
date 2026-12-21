#!/usr/bin/env bash
# Aggregate Lean-verification coverage.
#
# Reads every coverage row, a comment in a proofs/*/ .lean file above the
# definition or theorem that covers one Rust function:
#
#   -- RUST graph/src/runtime/ops/merge.rs `MergeOp::new` [PROVEN] mergeNew_spec
#
# (file, function, bucket, then free text: the Lean names or the reason),
# cross-checks each row against the Rust functions found in graph/src and src,
# and prints per-file and total counts / % by bucket.
#
# A row names its function without a line number, so moving Rust code never
# touches a row: `f`, `Type::f`, `<Type as Trait>::f`, `module::f` or
# `outer_fn::inner_fn`. Type arguments are left out (`Matrix::new`) unless the
# file has several such functions (`Matrix<u64>::new`, `Matrix<bool>::new`).
# `coverage.sh --fns FILE` prints the name to use for every function of a file.
# A row that names no function, or several, is unmatched.
#
# Functions declared in an `extern` block (the C API bindings) need no row:
# they count as AXIOMATISED.
#
# Rust source root: $COVERAGE_RUST_ROOT if set, else this checkout. The proofs
# cite origin/main; when this checkout is on another branch, point
# COVERAGE_RUST_ROOT at a worktree of origin/main (`git worktree add --detach
# <dir> origin/main`).
#
# Buckets: PROVEN, CONDITIONAL, AXIOMATISED, MODELLED, NOT COVERED. A function
# listed by several projects counts once, in its best bucket (PROVEN >
# CONDITIONAL > AXIOMATISED > MODELLED > NOT COVERED). Rust functions no row
# mentions are UNLISTED.
#
# Arm rows: a project may split one function into rows named `fn/Arm` (one per
# match arm). Those rows are parts of one proof, and a whole-function row for the
# same function relies on them for the arms it does not prove itself, so a
# function with arm rows counts no better than its WORST arm, whatever its other
# rows say: one MODELLED arm keeps the whole function from counting as PROVEN.
#
# CONDITIONAL: the theorem holds only under an undischarged hypothesis about
# *other Rust code* (a contract of a fn modelled/proven in another project, an
# invariant maintained elsewhere, or one known to be false); the reason column
# names the hypothesis. It counts as covered (cov%) but NOT as proven: prov%
# and the "non-FFI PROVEN" numerator count PROVEN only. FFI hypothesis
# structures (GraphBLAS/RediSearch/Redis/QuickJS C APIs) stay AXIOMATISED-style
# and do not make a row CONDITIONAL.
#
# Test code (wave 5 change): a function is TEST if it is
#   - inside a `#[cfg(test)]` or `#[cfg(all(test, ...))]` module (inline, or an
#     out-of-line `mod x;` file),
#   - a single `#[cfg(test)]` fn,
#   - in a file named *_bench.rs, tests.rs or test_aux.rs, or
#   - listed by some row whose bucket is TEST-ONLY, or NOT COVERED with a
#     reason starting `TEST-ONLY:` (and by no row with a better bucket).
# TEST functions are excluded from every denominator (fns, cov%, prov%) and
# reported in the separate TEST column / totals. TEST-ONLY rows pointing at a
# function the scanner considers production code are listed as warnings.
# "non-FFI" totals additionally drop AXIOMATISED (true-FFI) fns from the
# denominator: prov% = PROVEN / (non-test fns - AXIOMATISED).
#
# Usage: proofs/coverage.sh [--all-files] [--unmatched] [--fns FILE]
#   --all-files   also print files with no coverage rows
#   --unmatched   list rows that match no Rust fn, or several (stale name/path)
#   --fns FILE    print "line<TAB>name<TAB>test|prod|extern<TAB>row name" for one
#                 Rust file and exit
#   --rows        print every row as "file<TAB>row name<TAB>bucket<TAB>text<TAB>
#                 project<TAB>lean file:line" and exit
set -euo pipefail
PROOFS="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$PROOFS/.." && pwd)"
if [[ -n "${COVERAGE_RUST_ROOT:-}" ]]; then
  RUST_ROOT="$COVERAGE_RUST_ROOT"
else
  RUST_ROOT="$REPO"
fi
exec python3 - "$PROOFS" "$RUST_ROOT" "$@" <<'PY'
import os, re, sys
from collections import defaultdict

proofs, repo, *flags = sys.argv[1:]
ALL_FILES = '--all-files' in flags
UNMATCHED = '--unmatched' in flags
FNS_FILE = flags[flags.index('--fns') + 1] if '--fns' in flags else None
BUCKETS = ['PROVEN', 'CONDITIONAL', 'AXIOMATISED', 'MODELLED', 'NOT COVERED']
RANK = {b: i for i, b in enumerate(BUCKETS)}
TEST = 'TEST-ONLY'
ALIASES = {'AXIOMATIZED': 'AXIOMATISED', 'MODELED': 'MODELLED', 'NOT_COVERED': 'NOT COVERED',
           'NOTCOVERED': 'NOT COVERED', 'UNCOVERED': 'NOT COVERED', 'TEST_ONLY': TEST,
           'TESTONLY': TEST, 'COND': 'CONDITIONAL'}
FN_RE = re.compile(r'\bfn\s+([A-Za-z_][A-Za-z0-9_]*)')
MOD_BLOCK = re.compile(r'(pub(\([^)]*\))?\s+)?mod\s+\w+\s*\{')
MOD_DECL = re.compile(r'(pub(\([^)]*\))?\s+)?mod\s+(\w+)\s*;')
TEST_FILES = re.compile(r'(_bench|^tests|^test_aux)\.rs$')
ROW = re.compile(r'^\s*-- RUST\b')
ROW_PARTS = re.compile(r'^\s*-- RUST (\S+\.rs) `([^`]+)` \[([^\]]*)\]\s*(.*?)\s*$')

def lean_rows():
    """(project, 'lean file:line', file, fn, bucket, text) for every `-- RUST` comment;
    file is None for one that does not parse."""
    for d in sorted(os.listdir(proofs)):
        for dp, dns, fs in os.walk(os.path.join(proofs, d)):
            dns[:] = sorted(x for x in dns if x != '.lake')
            for f in sorted(x for x in fs if x.endswith('.lean')):
                path = os.path.join(dp, f)
                for k, line in enumerate(open(path, encoding='utf-8', errors='replace'), 1):
                    if not ROW.match(line):
                        continue
                    m = ROW_PARTS.match(line.rstrip('\n'))
                    loc = f'{os.path.relpath(path, proofs)}:{k}'
                    yield (d, loc, *(m.groups() if m else (None, line.strip(), '', '')))

if '--rows' in flags:
    for proj, loc, f, fn, b, text in lean_rows():
        if f:
            print('\t'.join((f, fn, b, text.replace('\t', ' '), proj, loc)))
    sys.exit(0)

# ---- names that need no line number: the scopes (impl / trait / mod / fn) around each fn ----
TOKEN = re.compile(r'''//[^\n]*|/\*.*?\*/|b?r(\#*)".*?"\1|b?c?"(?:\\.|[^"\\])*"|b?'(?:\\.[^']*|[^'\\\n])'|[A-Za-z_]\w*|.''', re.S)

def drop_type_args(s):
    out, d = '', 0
    for i, ch in enumerate(s):
        if ch == '<':
            d += 1
        elif ch == '>' and s[i - 1:i] != '-':
            d -= 1
        elif d == 0:
            out += ch
    return out.strip()

def impl_scope(head):
    """`impl<T> Tr for Ty<T> where ..` -> `<Ty<T> as Tr>`; `impl<T> Ty<T>` -> `Ty<T>`."""
    h = head[4:].strip()
    if h.startswith('<'):                       # the impl's own generics
        d = 0
        for i, ch in enumerate(h):
            if ch == '<':
                d += 1
            elif ch == '>' and h[i - 1] != '-':
                d -= 1
                if d == 0:
                    h = h[i + 1:]
                    break
    h = re.split(r'\bwhere\b', ' '.join(h.split()))[0].strip()
    h = re.sub(r'<\s*>', '', re.sub(r"'\w+\s*,?\s*", '', h)).replace('crate::', '')   # no lifetimes
    m = re.search(r'\sfor\s', h)
    return f'<{h[m.end():].strip()} as {h[:m.start()].strip()}>' if m else h

def qualified(text):
    """{(line, name): (name with its scopes, declared in an extern block)} for a Rust file."""
    stack, out = [], {}
    head, prev, line, nest, fn = '', '', 1, 0, None
    for m in TOKEN.finditer(text):
        t, at = m[0], line
        line += t.count('\n')
        if t.startswith(('//', '/*')):
            continue
        if t.isspace():
            head += ' '
            continue
        nest += (t in '([') - (t in ')]')
        if prev == 'fn' and re.match(r'[A-Za-z_]\w*$', t):
            out.setdefault((at, t), ('::'.join([c for c, _ in stack if c] + [t]), any(e for _, e in stack)))
            fn = t
        prev = t
        if t == '{':
            h = re.sub(r'#\[[^\]]*\]', '', head).strip()
            h = re.sub(r'^(pub(\([^)]*\))?\s+|unsafe\s+|default\s+)*', '', h)
            scope = ''
            if fn is not None and nest == 0:
                scope, fn = fn, None
            elif re.match(r'impl\b', h):
                scope = impl_scope(h)
            elif k := re.match(r'(?:auto\s+)?trait\s+(\w+)|mod\s+(\w+)', h):
                scope = k[1] or k[2]
            stack.append((scope, bool(re.match(r'extern\s*("[^"]*"\s*)?$', h))))
            head = ''
        elif t == '}':
            if stack:
                stack.pop()
            head = ''
        elif t == ';' and nest == 0:
            head, fn = '', None
        else:
            head += t
    return out

def short(q):
    """The row name without type arguments; a trait impl keeps them (they tell impls apart)."""
    return q if q.startswith('<') or '::<' in q else drop_type_args(q)

# ---- 1. Rust functions (grep -n "fn "), each tagged test / prod ----
rust = {}            # relpath -> {line: name}
qual = {}            # relpath -> {line: name with its scopes}
extern = set()       # (relpath, line) of fns declared in an `extern` block
test_fns = set()     # (relpath, line) of test functions
test_mod_files = set()
files = []
for top in ('graph/src', 'src'):
    for dp, dns, fns in os.walk(os.path.join(repo, top)):
        dns[:] = sorted(d for d in dns if d not in ('tests', 'target'))
        files += [os.path.join(dp, f) for f in sorted(fns) if f.endswith('.rs')]

def is_cfg_test(s):
    """True for `#[cfg(test)]` and `#[cfg(all(.., test, ..))]` (parentheses balanced, so
    `all(any(unix, windows), test)` counts: `test` is a top-level argument of `all`)."""
    m = re.match(r'#\[cfg\((.*)\)\]\s*(//.*)?$', s)
    if not m:
        return False
    def top(arg):
        out, d, cur = [], 0, ''
        for ch in arg:
            if ch == '(': d += 1
            if ch == ')': d -= 1
            if ch == ',' and d == 0:
                out.append(cur.strip()); cur = ''
            else:
                cur += ch
        out.append(cur.strip())
        return out
    inner = m.group(1).strip()
    if inner == 'test':
        return True
    if inner.startswith('all(') and inner.endswith(')'):
        return 'test' in top(inner[4:-1])
    return False

def scan(p):
    rel = os.path.relpath(p, repo)
    text = open(p, encoding='utf-8', errors='replace').read()
    lines = text.split('\n')
    found, tests = {}, set()
    in_test, depth, pending_cfg_test = False, 0, False
    whole = bool(TEST_FILES.search(os.path.basename(p)))
    for k, line in enumerate(lines, 1):
        s = line.strip()
        code = line.split('//')[0]
        m = None if s.startswith('//') else FN_RE.search(code)
        if m and 'fn(' in code[:m.start() + 3]:
            m = None
        if in_test:
            if m:
                found[k] = m.group(1); tests.add(k)
            depth += line.count('{') - line.count('}')
            if depth <= 0:
                in_test = False
            continue
        if is_cfg_test(s):
            pending_cfg_test = True
            continue
        if pending_cfg_test:
            if s.startswith('#['):
                continue
            pending_cfg_test = False
            if MOD_BLOCK.match(s) or re.match(r'(unsafe\s+)?impl\b', s):
                in_test, depth = True, line.count('{') - line.count('}')
                if depth <= 0:
                    in_test = False
                continue
            md = MOD_DECL.match(s)
            if md:                      # out-of-line test module file
                d = os.path.dirname(p)
                if os.path.basename(p) not in ('mod.rs', 'lib.rs', 'main.rs'):
                    d = os.path.join(d, os.path.basename(p)[:-3])
                for c in (os.path.join(d, md.group(3) + '.rs'), os.path.join(d, md.group(3), 'mod.rs')):
                    test_mod_files.add(os.path.relpath(c, repo))
                continue
            if m:                       # a single #[cfg(test)] fn
                found[k] = m.group(1); tests.add(k)
                continue
        if m:
            found[k] = m.group(1)
            if whole:
                tests.add(k)
    names = qualified(text)
    qual[rel] = {k: names.get((k, n), (n, False))[0] for k, n in found.items()}
    extern.update((rel, k) for k, n in found.items() if names.get((k, n), (n, False))[1])
    return rel, found, tests

for p in files:
    rel, found, tests = scan(p)
    if found:
        rust[rel] = found
        test_fns.update((rel, k) for k in tests)
for rel in test_mod_files:          # out-of-line #[cfg(test)] module files
    for k in rust.get(rel, {}):
        test_fns.add((rel, k))

def row_name(rel, ln):
    """The shortest name that tells this fn from every other fn of its file."""
    q = qual[rel][ln]
    return short(q) if sum(short(x) == short(q) for x in set(qual[rel].values())) == 1 else q

if FNS_FILE:
    rel = os.path.relpath(os.path.join(repo, FNS_FILE), repo)
    for ln, nm in sorted(rust.get(rel, {}).items()):
        kind = 'test' if (rel, ln) in test_fns else 'extern' if (rel, ln) in extern else 'prod'
        print(f"{ln}\t{nm}\t{kind}\t{row_name(rel, ln)}")
    sys.exit(0)

def resolve(rel, name):
    """(rel, line) of every fn a row names: one, or several `#[cfg]` variants with the same name."""
    fns = qual.get(rel, {})
    hits = [ln for ln, q in fns.items() if q == name] or [ln for ln, q in fns.items() if short(q) == name]
    return [(rel, ln) for ln in hits] if len({fns[ln] for ln in hits}) == 1 else []

# ---- 2. the coverage rows ----
best = {}                       # (rel, line) -> bucket (BUCKETS or TEST)
arms = defaultdict(list)        # (rel, line) -> buckets of its `fn/Arm` rows, all projects
test_rows = {}                  # (rel, line) -> row location, for TEST-ONLY rows
unmatched, bad_bucket, nrows, row_projects = [], [], 0, set()
for proj, loc, f, fn, b, reason in lean_rows():
    nrows += 1
    row_projects.add(proj)
    if f is None:
        unmatched.append(f'{loc}: not `-- RUST <file>.rs `<fn>` [<bucket>] ..`: {fn}')
        continue
    b = b.strip().upper()
    b = ALIASES.get(b.replace(' ', '_'), ALIASES.get(b, b))
    if b == 'NOT COVERED' and reason.upper().startswith('TEST-ONLY'):
        b = TEST
    if b not in RANK and b != TEST:
        bad_bucket.append(f'{loc}: bucket {b!r}')
        continue
    name, _, arm = fn.partition('/')
    hits = resolve(f, name)
    if not hits:
        unmatched.append(f'{loc}: {f}\t{fn}')
        continue
    for hit in hits:
        if b == TEST:
            test_rows.setdefault(hit, loc)
            best.setdefault(hit, TEST)
        elif arm:
            arms[hit].append(b)                  # merged below: capped by the worst arm
        elif hit not in best or best[hit] == TEST or RANK[b] < RANK[best[hit]]:
            best[hit] = b
for hit in extern:                               # the C API bindings need no row
    best.setdefault(hit, 'AXIOMATISED')

for hit, bs in arms.items():
    worst = max(bs, key=RANK.get)                # the function's worst arm
    if hit not in best or best[hit] == TEST or RANK[best[hit]] < RANK[worst]:
        best[hit] = worst                        # no row counts better than it

# a fn is TEST if the scanner says so, or its best row is TEST-ONLY
suspicious = [f'{loc}: {r}:{ln} {rust[r][ln]}' for (r, ln), loc in sorted(test_rows.items())
              if (r, ln) not in test_fns]
for hit, b in best.items():
    if b == TEST:
        test_fns.add(hit)

# ---- 3. report ----
per = defaultdict(lambda: defaultdict(int))
for rel in rust:
    for ln in rust[rel]:
        key = (rel, ln)
        if key in test_fns:
            per[rel]['TEST'] += 1
            if key in best:
                per[rel]['_listed'] += 1
        elif key in best:
            per[rel][best[key]] += 1
            per[rel]['_listed'] += 1
hdr = (f"{'file':58} {'fns':>5} {'PROV':>5} {'COND':>5} {'AXIOM':>5} {'MODEL':>5} {'NOTCV':>5} {'UNLST':>5} "
       f"{'cov%':>6} {'prov%':>6} {'TEST':>5}")
print(f'Rust root: {repo}')
print(hdr); print('-' * len(hdr))
def row(label, n, c):
    listed = sum(c[b] for b in BUCKETS)
    cov = c['PROVEN'] + c['CONDITIONAL'] + c['AXIOMATISED'] + c['MODELLED']
    pct = lambda x: f'{100.0 * x / n:5.1f}%' if n else '    -'
    return (f"{label[:58]:58} {n:5d} {c['PROVEN']:5d} {c['CONDITIONAL']:5d} {c['AXIOMATISED']:5d} {c['MODELLED']:5d} "
            f"{c['NOT COVERED']:5d} {n - listed:5d} {pct(cov):>6} {pct(c['PROVEN']):>6} {c['TEST']:5d}")
tot, tc = defaultdict(int), defaultdict(int)
tot_n = tf = touched = 0
for rel in sorted(rust):
    c = defaultdict(int, per.get(rel, {}))
    n = len(rust[rel]) - c['TEST']          # non-test fns
    listed = c['_listed'] > 0
    tot_n += n
    for b in BUCKETS + ['TEST']:
        tot[b] += c[b]
    if listed:
        touched += 1; tf += n
        for b in BUCKETS + ['TEST']:
            tc[b] += c[b]
    if listed or ALL_FILES:
        print(row(rel, n, c))
print('-' * len(hdr))
print(row(f'TOTAL over {touched} targeted files', tf, tc))
print(row(f'TOTAL over all {len(rust)} Rust files (graph/src + src)', tot_n, tot))
all_fns = sum(len(v) for v in rust.values())
nonffi = tot_n - tot['AXIOMATISED']
print()
print(f'all fns {all_fns} = non-test {tot_n} + TEST {tot["TEST"]} (excluded from denominators)')
print(f'non-test PROVEN {tot["PROVEN"]}/{tot_n} = {100.0 * tot["PROVEN"] / max(tot_n, 1):.1f}%; '
      f'non-FFI non-test PROVEN {tot["PROVEN"]}/{nonffi} = {100.0 * tot["PROVEN"] / max(nonffi, 1):.1f}% '
      f'(AXIOMATISED {tot["AXIOMATISED"]} dropped)')
print(f'non-FFI non-test CONDITIONAL {tot["CONDITIONAL"]}/{nonffi} (covered, not proven: rests on an '
      f'undischarged hypothesis about other Rust code); PROVEN+CONDITIONAL '
      f'{tot["PROVEN"] + tot["CONDITIONAL"]}/{nonffi}')
print(f'{nrows} rows in {len(row_projects)} projects, {len(best)} distinct fns matched, '
      f'{len(unmatched)} rows unmatched, {len(bad_bucket)} bad buckets')
for b in bad_bucket:
    print('  bad bucket:', b)
if suspicious:
    print(f'TEST-ONLY rows on fns the scanner sees as production code ({len(suspicious)}):')
    for s in suspicious:
        print('  test-only?:', s)
if UNMATCHED:
    for u in unmatched:
        print('  unmatched:', u)
elif unmatched:
    print('  (run with --unmatched to list them)')
PY
