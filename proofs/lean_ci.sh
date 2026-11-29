#!/usr/bin/env bash
# Lean proof CI for proofs/*/ .
#
# For every top-level Lake project proofs/<dir>/ (has lakefile.toml|lakefile.lean):
#   1. `lake build` must succeed;
#   2. its own .lean sources (excluding .lake/ and nested Lake projects)
#      must contain no `sorry` (nor `sorryAx`, nor `Foo.sorry`), no `admit`, no
#      `native_decide` (also inside the `{..}` of an `s!".."` string), and no `axiom`
#      unless that same line carries a `-- AXIOM-OK: <non-empty justification>` comment.
#   A named directory that is not a Lake project fails (also with --no-build).
#      Comments and docstrings are stripped before the scan,
#      so prose like "zero sorry" is fine.
#   A project may import another through a Lake path dependency
#   (`[[require]] path = "../value_order"`): `lake build` builds it first, in its own
#   .lake/, and its sources are scanned when that project itself is checked.
#   3. claims (claims.py), for a project with a CLAIMS.md or a `-- CLAIM:` tag: the
#      file and the tags must be well formed, and with --base, a claim's tagged Lean
#      text and its CLAIMS.md entry must change together (claims.py says exactly
#      what that means). The report of claims stated but not proved never fails.
#      A project with neither, in the work tree or at --base, prints nothing.
#
# Usage: proofs/lean_ci.sh [--no-build] [--no-claims] [--base REV] [dir ...]   (default: all projects)
#   --base REV   the commit the claim-tag check compares the work tree with
#   --no-claims  skip step 3 (proof_gate.sh runs claims.py on its own)
# Exit status: 0 iff every project builds, is clean and passes the claims check.
set -uo pipefail
PROOFS="$(cd "$(dirname "$0")" && pwd)"
BUILD=1
CLAIMS=1
BASE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-build) BUILD=0; shift ;;
    --no-claims) CLAIMS=0; shift ;;
    --base) BASE="${2:?--base needs a commit}"; shift 2 ;;
    *) break ;;
  esac
done

if [[ $# -gt 0 ]]; then
  DIRS=("$@")
else
  DIRS=()
  for d in "$PROOFS"/*/; do
    d="${d%/}"
    [[ -f "$d/lakefile.toml" || -f "$d/lakefile.lean" ]] && DIRS+=("$(basename "$d")")
  done
fi

scan() { # $1 = project dir; prints offending "file:line: kind: text", exit 1 if any
  python3 - "$1" <<'PY'
import os, re, sys
root = sys.argv[1]
bad = 0

def interp_end(src, i):
    """Index of the `}` closing the interpolation opened by the `{` at src[i], skipping
    nested braces and string literals; -1 if unbalanced."""
    d, j, n = 0, i, len(src)
    while j < n:
        c = src[j]
        if c == '"':
            j += 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == '\\' else 1
        elif c == '{':
            d += 1
        elif c == '}':
            d -= 1
            if d == 0:
                return j
        j += 1
    return -1

def strip_comments(src):
    """Blank out -- line comments and nested /- -/ block comments (incl. docstrings),
    keeping newlines so line numbers survive. String literals are respected."""
    out, i, n, depth = [], 0, len(src), 0
    in_str, interp = False, False
    while i < n:
        c = src[i]
        if depth == 0 and not in_str and c == '"':
            in_str = True
            interp = src[max(0, i - 2):i] in ('s!', 'm!', 'f!')
            out.append(c); i += 1; continue
        if in_str:
            if c == '\\' and i + 1 < n:
                out.append('  '); i += 2; continue
            if c == '"': in_str = False
            if c == '{' and interp:
                # `s!"..{e}.."` interpolation: the braces hold code (which may itself
                # contain string literals and nested `s!` strings): scan it recursively
                j = interp_end(src, i)
                if j > 0:
                    out.append('{' + strip_comments(src[i + 1:j]) + '}'); i = j + 1; continue
            out.append(c if c in '"\n' else ' '); i += 1; continue
        if src.startswith('/-', i):
            depth += 1; out.append('  '); i += 2; continue
        if depth > 0 and src.startswith('-/', i):
            depth -= 1; out.append('  '); i += 2; continue
        if depth > 0:
            out.append('\n' if c == '\n' else ' '); i += 1; continue
        if src.startswith('--', i):
            j = src.find('\n', i)
            j = n if j < 0 else j
            out.append(' ' * (j - i)); i = j; continue
        out.append(c); i += 1
    return ''.join(out)

nested = set()
for dp, dns, fns in os.walk(root):
    if dp != root and ('lakefile.toml' in fns or 'lakefile.lean' in fns):
        nested.add(dp); dns[:] = []
for dp, dns, fns in os.walk(root):
    dns[:] = [d for d in dns if d != '.lake' and os.path.join(dp, d) not in nested]
    for fn in sorted(fns):
        if not fn.endswith('.lean'):
            continue
        p = os.path.join(dp, fn)
        src = open(p, encoding='utf-8', errors='replace').read()
        orig = src.split('\n')
        for k, line in enumerate(strip_comments(src).split('\n'), 1):
            rel = os.path.relpath(p, os.path.dirname(root))
            # `sorryAx` is what `sorry` elaborates to; `Foo.sorry` and `sorry.x` are flagged too
            if re.search(r'(?<![\w])(sorry|sorryAx|admit|native_decide)(?![\w])', line):
                print(f"{rel}:{k}: sorry/admit/native_decide: {orig[k-1].strip()[:120]}"); bad += 1
            if re.search(r'(?<![\w.])axiom(?![\w.])', line) and not re.search(r'-- AXIOM-OK:\s*\S', orig[k-1]):
                print(f"{rel}:{k}: axiom without a non-empty '-- AXIOM-OK: <justification>': {orig[k-1].strip()[:120]}"); bad += 1
sys.exit(1 if bad else 0)
PY
}

FAILED=()
for d in "${DIRS[@]}"; do
  dir="$PROOFS/$d"
  status=ok; msgs=""
  if [[ ! -f "$dir/lakefile.toml" && ! -f "$dir/lakefile.lean" ]]; then
    printf '%-22s %s\n' "$d" "NOT A LAKE PROJECT"
    FAILED+=("$d"); continue
  fi
  if [[ $BUILD == 1 ]]; then
    log="$(mktemp)"
    if ! (cd "$dir" && lake build >"$log" 2>&1); then
      status="BUILD FAILED"
      msgs+="$(grep -E "^error" "$log" | head -5 | sed "s|^|    |")"$'\n'
    fi
    rm -f "$log"
  fi
  if ! out="$(scan "$dir")"; then
    [[ $status == ok ]] && status="UNCLEAN" || status="$status+UNCLEAN"
    msgs+="$(printf '%s\n' "$out" | head -20 | sed 's/^/    /')"$'\n'
    n="$(printf '%s\n' "$out" | wc -l | tr -d ' ')"
    [[ $n -gt 20 ]] && msgs+="    ... ($n findings)"$'\n'
  fi
  printf '%-22s %s\n' "$d" "$status"
  [[ -n $msgs ]] && printf '%s' "$msgs"
  [[ $status != ok ]] && FAILED+=("$d")
done

# Claims: one claims.py run over every Lake project named (it reads git once for
# --base). It prints nothing when no project has a CLAIMS.md or a tag.
PROJECTS=()
for d in "${DIRS[@]}"; do
  [[ -f "$PROOFS/$d/lakefile.toml" || -f "$PROOFS/$d/lakefile.lean" ]] && PROJECTS+=("$d")
done
if [[ $CLAIMS == 1 && ${#PROJECTS[@]} -gt 0 ]]; then
  failed_list="$(mktemp)"
  if [[ -n $BASE ]]; then
    claims="$(python3 "$PROOFS/claims.py" --base "$BASE" --failed "$failed_list" "${PROJECTS[@]}" 2>&1)"; rc=$?
  else
    claims="$(python3 "$PROOFS/claims.py" --failed "$failed_list" "${PROJECTS[@]}" 2>&1)"; rc=$?
  fi
  if [[ -n $claims ]]; then
    printf '%s\n' "$claims"
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
      # shellcheck disable=SC2016  # literal Markdown backticks
      printf '### Claims\n\n```\n%s\n```\n' "$claims" >> "$GITHUB_STEP_SUMMARY"
    fi
  fi
  while IFS= read -r p; do [[ -n $p ]] && FAILED+=("$p:claims"); done < "$failed_list"
  # A crash (or an unreadable --base) names no project, and is still a failure.
  [[ $rc -ne 0 && ! -s $failed_list ]] && FAILED+=("claims.py")
  rm -f "$failed_list"
fi

echo "----"
echo "${#DIRS[@]} projects, ${#FAILED[@]} failing${FAILED[*]:+: ${FAILED[*]}}"
[[ ${#FAILED[@]} -eq 0 ]]
