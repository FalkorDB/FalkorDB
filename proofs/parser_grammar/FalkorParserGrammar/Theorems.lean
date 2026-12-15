/-
# Precedence, associativity and agreement with the grammar
-/
import FalkorParserGrammar.Grammar

namespace FalkorParserGrammar

/-- Binary / postfix operator spellings, one per precedence family. -/
def binOps : List (List Tok) :=
  [[.kw .or_], [.kw .xor], [.kw .and_], [.eq], [.neq], [.lt], [.le], [.gt], [.ge],
   [.kw .in_], [.kw .starts, .kw .with_], [.kw .ends, .kw .with_], [.kw .contains], [.regex],
   [.plus], [.dash], [.star], [.slash], [.percent], [.pow]]

/-- `1 op1 2 op2 3`. -/
def triple (o1 o2 : List Tok) : List Tok := [.int 1] ++ o1 ++ [.int 2] ++ o2 ++ [.int 3]

/-- **Every pair of binary operators** is parsed by the Rust model exactly as
the openCypher grammar parses it (same tree, same associativity). -/
theorem binary_pairs_agree :
    ∀ o1 ∈ binOps, ∀ o2 ∈ binOps, parseAll 400 (triple o1 o2) = G.all 200 (triple o1 o2) := by
  decide

/-! ## Precedence and associativity for arbitrary literals

These hold for *every* integer literal `a b c` (the parser never looks at a
literal's value), by evaluation. -/

/-- `-a ^ b` is `(-a) ^ b`: unary minus binds tighter than `^` (Cypher.g4:342-347). On a
literal the `-` is folded into the constant (#3437); on any other operand it is a `Negate`. -/
theorem neg_binds_tighter_than_pow (a b x : Nat) :
    parseAll 400 [.dash, .int a, .pow, .int b] = .ok (.node .pow [lf (.int (-(a : Int))), lf (.int b)]) [] ∧
    parseAll 400 [.dash, .ident x, .pow, .int b] = .ok (.node .pow [.node .neg [lf (.var x)], lf (.int b)]) [] := by
  constructor <;> rfl

/-- **A negated numeric literal is a constant** (#3437, cypher.rs level 9): `-a` is
`Constant(-a)`, not `Negate(a)`, wherever it stands (`x = -a` compares against a constant);
a negated non-literal, `-x`, `-(a)` or `-a.p`, keeps its `Negate`. -/
theorem neg_literal_folds (a x p : Nat) :
    parseAll 400 [.dash, .int a] = .ok (lf (.int (-(a : Int)))) [] ∧
    parseAll 400 [.ident x, .eq, .dash, .int a] =
      .ok (.node .eq [lf (.var x), lf (.int (-(a : Int)))]) [] ∧
    parseAll 400 [.dash, .ident x] = .ok (.node .neg [lf (.var x)]) [] ∧
    parseAll 400 [.dash, .lparen, .int a, .rparen] = .ok (.node .neg [.node .paren [lf (.int a)]]) [] ∧
    parseAll 400 [.dash, .int a, .dot, .ident p] = .ok (.node .neg [.node (.prop p) [lf (.int a)]]) [] := by
  refine ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- `a ^ b ^ c` is left-associative: one `Pow[a,b,c]`, folded left by the evaluator. -/
theorem pow_left_assoc (a b c : Nat) :
    parseAll 400 [.int a, .pow, .int b, .pow, .int c] =
      .ok (.node .pow [lf (.int a), lf (.int b), lf (.int c)]) [] := by
  rfl

/-- `a - b - c` is `(a - b) - c`; `a - b + c` is `(a - b) + c`. -/
theorem sub_left_assoc (a b c : Nat) :
    parseAll 400 [.int a, .dash, .int b, .dash, .int c] =
      .ok (.node .sub [lf (.int a), lf (.int b), lf (.int c)]) [] ∧
    parseAll 400 [.int a, .dash, .int b, .plus, .int c] =
      .ok (.node .add [.node .sub [lf (.int a), lf (.int b)], lf (.int c)]) [] := by
  constructor <;> rfl

/-- `a * b + c * d` and `a + b * c`: `*` binds tighter than `+`. -/
theorem mul_over_add (a b c : Nat) :
    parseAll 400 [.int a, .plus, .int b, .star, .int c] =
      .ok (.node .add [lf (.int a), .node .mul [lf (.int b), lf (.int c)]]) [] := by
  rfl

/-- `a < b < c` is `a < b AND b < c`; a longer chain nests to the right. -/
theorem chained_comparison (a b c d : Nat) :
    parseAll 400 [.int a, .lt, .int b, .le, .int c] =
      .ok (.node .and_ [.node .lt [lf (.int a), lf (.int b)], .node .le [lf (.int b), lf (.int c)]]) [] ∧
    parseAll 400 [.int a, .lt, .int b, .eq, .int c, .gt, .int d] =
      .ok (.node .and_ [.node .lt [lf (.int a), lf (.int b)],
        .node .and_ [.node .eq [lf (.int b), lf (.int c)], .node .gt [lf (.int c), lf (.int d)]]]) [] := by
  constructor <;> rfl

/-- `NOT a = b` is `NOT (a = b)`. -/
theorem not_looser_than_comparison (a b : Nat) :
    parseAll 400 [.kw .not_, .int a, .eq, .int b] = .ok (.node .not_ [.node .eq [lf (.int a), lf (.int b)]]) [] := by
  rfl

/-- `a + b IS NULL` is `(a + b) IS NULL`, and `a = b IS NULL` is `a = (b IS NULL)`
(`oC_StringListNullPredicateExpression` sits between comparison and `+`). -/
theorem is_null_between_cmp_and_add (a b : Nat) :
    parseAll 400 [.int a, .plus, .int b, .kw .is_, .kw .null] =
      .ok (.node .isNull [lf (.bool false), .node .add [lf (.int a), lf (.int b)]]) [] ∧
    parseAll 400 [.int a, .eq, .int b, .kw .is_, .kw .null] =
      .ok (.node .eq [lf (.int a), .node .isNull [lf (.bool false), lf (.int b)]]) [] := by
  constructor <;> rfl

/-- `a + b STARTS WITH c` is `(a + b) STARTS WITH c` (FalkorDB C gets this wrong: `'a'+'b' STARTS WITH 'ab'` is `'afalse'` there). -/
theorem starts_with_looser_than_add (a b c : Nat) :
    parseAll 400 [.str a, .plus, .str b, .kw .starts, .kw .with_, .str c] =
      .ok (.node .startsWith [.node .add [lf (.str a), lf (.str b)], lf (.str c)]) [] := by
  rfl

/-- Property access and indexing bind tightest and apply to any expression:
`-x.p` is `-(x.p)`, `(x).p[i]` is `((x).p)[i]`, `x[i..j]` is a slice. -/
theorem postfix_tightest (x p i j : Nat) :
    parseAll 400 [.dash, .ident x, .dot, .ident p] = .ok (.node .neg [.node (.prop p) [lf (.var x)]]) [] ∧
    parseAll 400 [.lparen, .ident x, .rparen, .dot, .ident p, .lbrack, .int i, .rbrack] =
      .ok (.node .getElem [.node (.prop p) [.node .paren [lf (.var x)]], lf (.int i)]) [] ∧
    parseAll 400 [.ident x, .lbrack, .int i, .dotdot, .int j, .rbrack] =
      .ok (.node .getElems [lf (.var x), lf (.int i), lf (.int j)]) [] := by
  refine ⟨rfl, rfl, rfl⟩

/-- **`9223372036854775808` is accepted only directly under a unary minus** (cypher.rs, levels 9
and 10; the lexer hands the digits over as `Token::Integer(i64::MIN)`, `Tok.intMin`): `-9223372036854775808`
is the constant `i64::MIN`; the bare literal, the literal under a postfix operator
(`.x`, `[0]`, `{..}`, `:L`) and the literal in parentheses are `Integer overflow` errors, also when the
parenthesised literal is then negated. -/
theorem min_literal_needs_minus (p : Nat) :
    parseAll 400 [.dash, .intMin] = .ok (lf (.int (-(2 ^ 63 : Int)))) [] ∧
    (∃ e, parseAll 400 [.intMin] = .err e) ∧
    (∃ e, parseAll 400 [.intMin, .dot, .ident p] = .err e) ∧
    (∃ e, parseAll 400 [.intMin, .lbrack, .int 0, .rbrack] = .err e) ∧
    (∃ e, parseAll 400 [.intMin, .lbrace, .rbrace] = .err e) ∧
    (∃ e, parseAll 400 [.intMin, .colon, .ident p] = .err e) ∧
    (∃ e, parseAll 400 [.lparen, .intMin, .rparen] = .err e) ∧
    (∃ e, parseAll 400 [.dash, .lparen, .intMin, .rparen] = .err e) := by
  refine ⟨rfl, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩⟩

/-- **A keyword keeps its spelling as a name, and is still the keyword**: Rust matches keywords
case-insensitively but keeps the identifier text, so `where` and `WHERE` used as variables are two
different variables, while `1 OR 2` is the `OR` operator whichever way `or` is spelled (`Tok.kwAs k v`
is keyword `k` spelled with the text `v`). -/
theorem keyword_spelling (v : Nat) (hv : v ≠ kwCode .where_) :
    parseAll 400 [.kw .where_] = .ok (lf (.var (kwCode .where_))) [] ∧
    parseAll 400 [.kwAs .where_ v] = .ok (lf (.var v)) [] ∧
    lf (.var (kwCode .where_)) ≠ lf (.var v) ∧
    parseAll 400 [.int 1, .kwAs .or_ v, .int 2] = .ok (.node .or_ [lf (.int 1), lf (.int 2)]) [] := by
  refine ⟨rfl, rfl, ?_, rfl⟩
  intro h
  simp only [lf, RT.node.injEq, Op.var.injEq, and_true] at h
  exact hv h.symm

/-- `OR` < `XOR` < `AND`. -/
theorem boolean_levels (a b c : Nat) :
    parseAll 400 [.ident a, .kw .or_, .ident b, .kw .xor, .ident c, .kw .and_, .ident a] =
      .ok (.node .or_ [lf (.var a), .node .xor [lf (.var b), .node .and_ [lf (.var c), lf (.var a)]]]) [] := by
  rfl

/-! ## Machine-checked disagreements with the grammar

Each is reproduced against the Rust in `graph/tests/lean_parser_grammar.rs`. -/

/-- **`NOT NOT x` keeps both `NOT`s** (#3060, `fe619ac5f`, cypher.rs), as the
grammar does — `NOT` type-checks its operand, so `RETURN NOT NOT 1` is a type error (C
too). Historical (2c874022a, `not_not_dropped`): the parity fold returned `x`. -/
theorem not_not_kept :
    parseAll 400 [.kw .not_, .kw .not_, .int 1] = .ok (.node .not_ [.node .not_ [lf (.int 1)]]) [] ∧
    G.all 200 [.kw .not_, .kw .not_, .int 1] = .ok (.node .not_ [.node .not_ [lf (.int 1)]]) [] := by
  decide

/-- A longer run still folds, by parity, to one or two `NOT`s (`NOT NOT NOT x` → `NOT x`,
four → two) — equal in value to the grammar's tree, since `NOT` type-checks at every
level; it is the one remaining (documented) `NOT` difference from the grammar. -/
theorem not_run_folds :
    parseAll 400 [.kw .not_, .kw .not_, .kw .not_, .int 1] = .ok (.node .not_ [lf (.int 1)]) [] ∧
    parseAll 400 [.kw .not_, .kw .not_, .kw .not_, .kw .not_, .int 1] =
      .ok (.node .not_ [.node .not_ [lf (.int 1)]]) [] := by
  decide

/-- **A predicate after `IS NULL` is accepted** with the grammar's tree (#3060,
cypher.rs comes back to level 5). Historical (2c874022a,
`is_null_then_predicate_rejected`): it returned to the parent level and was rejected. -/
theorem is_null_then_predicate :
    parseAll 400 [.int 1, .kw .is_, .kw .null, .kw .in_, .ident 3] =
      .ok (.node .in_ [.node .isNull [lf (.bool false), lf (.int 1)], lf (.var 3)]) [] ∧
    G.all 200 [.int 1, .kw .is_, .kw .null, .kw .in_, .ident 3] =
      .ok (.node .in_ [.node .isNull [lf (.bool false), lf (.int 1)], lf (.var 3)]) [] := by
  decide

/-- **A slice bound that fails to parse is an error** (#3041, `2023af648`, closes
#3036; cypher.rs), as in the grammar and C: `x[1 + ..2]`, `x[abs()..2]`,
`x[(..2]`, `x[1..2 +]` and `x[1..(]` are refused. -/
theorem slice_bound_error_reported :
    (∃ e, parseAll 400 [.ident 3, .lbrack, .int 1, .plus, .dotdot, .int 2, .rbrack] = .err e) ∧
    (∃ e, parseAll 400 [.ident 3, .lbrack, .ident 7, .lparen, .rparen, .dotdot, .int 2, .rbrack] = .err e) ∧
    (∃ e, parseAll 400 [.ident 3, .lbrack, .lparen, .dotdot, .int 2, .rbrack] = .err e) ∧
    (∃ e, parseAll 400 [.ident 3, .lbrack, .int 1, .dotdot, .int 2, .plus, .rbrack] = .err e) ∧
    (∃ e, parseAll 400 [.ident 3, .lbrack, .int 1, .dotdot, .lparen, .rbrack] = .err e) ∧
    (∃ e, G.all 200 [.ident 3, .lbrack, .int 1, .plus, .dotdot, .int 2, .rbrack] = .err e) ∧
    (∃ e, G.all 200 [.ident 3, .lbrack, .ident 7, .lparen, .rparen, .dotdot, .int 2, .rbrack] = .err e) ∧
    (∃ e, G.all 200 [.ident 3, .lbrack, .lparen, .dotdot, .int 2, .rbrack] = .err e) := by
  refine ⟨⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩⟩

/-- Left-out bounds still default to `0` / `i64::MAX`, as in the grammar:
`x[..2]`, `x[1..]`, `x[..]`, `x[1..2]`. -/
theorem slice_bounds_omitted :
    parseAll 400 [.ident 3, .lbrack, .dotdot, .int 2, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 0), lf (.int 2)]) [] ∧
    parseAll 400 [.ident 3, .lbrack, .int 1, .dotdot, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 1), lf (.int 9223372036854775807)]) [] ∧
    parseAll 400 [.ident 3, .lbrack, .dotdot, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 0), lf (.int 9223372036854775807)]) [] ∧
    parseAll 400 [.ident 3, .lbrack, .int 1, .dotdot, .int 2, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 1), lf (.int 2)]) [] ∧
    G.all 200 [.ident 3, .lbrack, .dotdot, .int 2, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 0), lf (.int 2)]) [] ∧
    G.all 200 [.ident 3, .lbrack, .int 1, .dotdot, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 1), lf (.int 9223372036854775807)]) [] ∧
    G.all 200 [.ident 3, .lbrack, .dotdot, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 0), lf (.int 9223372036854775807)]) [] ∧
    G.all 200 [.ident 3, .lbrack, .int 1, .dotdot, .int 2, .rbrack] =
      .ok (.node .getElems [lf (.var 3), lf (.int 1), lf (.int 2)]) [] := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- **`listOp` never swallows a bound's error**: whenever the bound parser fails
where the `from` bound starts (not on `..`; a `]` there is handed to the bound parser, which
fails on it), `parse_list_operator_expression` fails at the same place. -/
theorem listOp_from_err (pe : List Tok → Out) (lhs : RT) (ts e : List Tok)
    (hd : ∀ r, ts ≠ .dotdot :: r) (h : pe ts = .err e) : listOp pe lhs ts = .err e := by
  unfold listOp; split
  · exact absurd rfl (hd _)
  · simp [h]

theorem listOp_to_err (pe : List Tok → Out) (lhs : RT) (ts e : List Tok)
    (hd : ∀ r, ts ≠ .dotdot :: r) (f : RT) (r : List Tok) (hf : pe ts = .ok f (.dotdot :: r))
    (hr : ∀ r', r ≠ .rbrack :: r') (h : pe r = .err e) : listOp pe lhs ts = .err e := by
  unfold listOp; split
  · exact absurd rfl (hd _)
  · simp only [hf]; unfold listOpTo; split
    · exact absurd rfl (hr _)
    · simp [h]

/-- **A trailing comma in a call is refused** (#3060, cypher.rs), as in the
grammar and C; `f()` and `f(1)` still parse. Historical (2c874022a, `call_trailing_comma`):
`abs(1,)` was accepted as `abs(1)`. -/
theorem call_trailing_comma_refused :
    (∃ e, parseAll 400 [.ident 7, .lparen, .int 1, .comma, .rparen] = .err e) ∧
    (∃ e, G.all 200 [.ident 7, .lparen, .int 1, .comma, .rparen] = .err e) ∧
    parseAll 400 [.ident 9, .lparen, .rparen] = .ok (lf (.func [9])) [] ∧
    parseAll 400 [.ident 7, .lparen, .int 1, .rparen] = .ok (.node (.func [7]) [lf (.int 1)]) [] := by
  refine ⟨⟨_, rfl⟩, ⟨_, rfl⟩, rfl, rfl⟩

/-- An empty-argument call cannot end on a comma either: `f(,)` is refused. -/
theorem exprList_comma_first (pe : List Tok → Out) (n : Nat) (r : List Tok)
    (h : ∀ ts, pe (.comma :: ts) = .err (.comma :: ts)) :
    exprList pe (n + 1) [] (.comma :: r) = .err (.comma :: r) := by
  simp [exprList, cur, exprItems, h]

/-- Fixed by #3525 (`56d00c3d8`, closes #2309): a run of signs parses, folded by the parity of its
`-` as `NOT` runs are: `+-x` and `- -x` and `-+x` all parse (cypher.rs). `- -x` is
`Negate(Negate x)` (`Negate` type-checks its operand, so it is not `x`), `---x` folds to one
`Negate`. On a literal each `Negate` folds into the constant (#3437): `- -1` is `1`, `---1` is
`-1`. The grammar (`Cypher.g4:345`) allows exactly one sign, so the model and the grammar
now differ on every run of two or more signs (`known` in `BoundedDefs`). -/
theorem sign_runs :
    parseAll 400 [.plus, .dash, .ident 3] = .ok (.node .neg [lf (.var 3)]) [] ∧
    parseAll 400 [.dash, .dash, .ident 3] = .ok (.node .neg [.node .neg [lf (.var 3)]]) [] ∧
    parseAll 400 [.dash, .plus, .ident 3] = .ok (.node .neg [lf (.var 3)]) [] ∧
    parseAll 400 [.dash, .dash, .dash, .ident 3] = .ok (.node .neg [lf (.var 3)]) [] ∧
    parseAll 400 [.plus, .dash, .int 1] = .ok (lf (.int (-1))) [] ∧
    parseAll 400 [.dash, .dash, .int 1] = .ok (lf (.int 1)) [] ∧
    parseAll 400 [.dash, .plus, .int 1] = .ok (lf (.int (-1))) [] ∧
    parseAll 400 [.dash, .dash, .dash, .int 1] = .ok (lf (.int (-1))) [] ∧
    parseAll 400 [.plus, .plus, .int 1] = .ok (lf (.int 1)) [] ∧
    (∃ e, G.all 200 [.dash, .dash, .int 1] = .err e) ∧
    (∃ e, G.all 200 [.plus, .dash, .int 1] = .err e) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ⟨_, rfl⟩, ⟨_, rfl⟩⟩

/-- A run of signs, however long, pushes at most two frames (so, with the `Reach.opener` height 1
each, costs the stack and the tree nothing: `-----…5` folds). -/
theorem signFrames_length (n : Nat) (K : List Frame) : (signFrames n K).length ≤ K.length + 2 := by
  unfold signFrames; split
  · simp
  · split <;> simp

/-- The sign run is consumed whole: after it the next token is not a sign. -/
theorem countSigns_rest : ∀ ts : List Tok,
    (countSigns ts).2.head? ≠ some .dash ∧ (countSigns ts).2.head? ≠ some .plus
  | [] => by simp [countSigns]
  | t :: r => by
    by_cases hd : t = .dash
    · subst hd; simpa [countSigns] using countSigns_rest r
    · by_cases hp : t = .plus
      · subst hp; simpa [countSigns] using countSigns_rest r
      · have : countSigns (t :: r) = (0, t :: r) := by
          unfold countSigns; split <;> simp_all
        rw [this]; simp [hd, hp]

/-- The parse is deterministic: `parse_expr` is a function of its input
(no hidden state survives a `restore_state`; the model has none to begin
with, `anon_counter` is saved and restored by `save_state`/`restore_state`,
cypher.rs). -/
theorem parse_deterministic (n : Nat) (ts : List Tok) (r r' : Out)
    (h : parseAll n ts = r) (h' : parseAll n ts = r') : r = r' := h ▸ h'

end FalkorParserGrammar
