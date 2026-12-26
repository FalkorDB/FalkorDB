/-
# Patterns: `parse_labels`, `parse_node_pattern`, `parse_relationship_pattern`,
# `add_pattern_node`, `parse_pattern` (cypher.rs)
-/
import FalkorParserGrammar.C.Graph

namespace FalkorParserGrammar.C

def fuelP {α} : P α := fun _ => .fuel
@[simp] theorem run_fuelP {α} (s : PS) : (fuelP : P α) s = .fuel := rfl

-- RUST graph/src/parser/cypher.rs `Parser::next_unnamed` [PROVEN] C.Pattern anonFresh (Alias.anon counter, counter+1); C.PatternG GOptVar.anon; C.ClausesNP np_anonFresh; C.ListGate cn_anonFresh
/-- `Parser::next_unnamed` (cypher.rs, #3303): `Alias::Anon(anon_counter)`, then
`anon_counter += 1`. The `u32` increment cannot overflow on any query Redis accepts (4·10⁹
anonymous entities). -/
def anonFresh : P Alias := fun s => .ok (.anon s.2) (s.1, s.2 + 1)

/-- `i as u32` for an `i64` hop bound: truncation mod 2³². -/
def asU32 (i : Int) : Nat := (i % 4294967296).toNat

/-- `OrderSet::insert` / `HashSet::insert`: append if absent. -/
def sins (l : Nat) (acc : List Nat) : List Nat := if l ∈ acc then acc else acc ++ [l]

/-- `parse_labels` (cypher.rs). -/
def labelsP : Nat → List Nat → P (List Nat)
  | 0, _ => fuelP
  | n + 1, acc => do
    let c ← peek
    if c = .colon then do
      next
      let l ← ident
      labelsP n (sins l acc)
    else pure acc

/-- The property part of a node / relationship pattern (cypher.rs): `$param`, an inline map (`parse_inline_properties`, i.e.
`parse_map` with pattern comprehensions forbidden, which only adds
errors), or the empty map. -/
def propsP (o : Oracle) : P ET := do
  let c ← peek
  match c with
  | .param p => do next; pure (leaf (.param p))
  | .lbrace => o.pmap
  | _ => pure (leaf .map)

-- RUST graph/src/parser/cypher.rs `Parser::parse_alias_or_unnamed` [PROVEN] C.Pattern aliasOr; C.PatternG optVar_sound (GOptVar); C.ClausesNP np_aliasOr; C.ListGate cn_aliasOr
/-- `Parser::parse_alias_or_unnamed` (cypher.rs, #3303):
`try_parse_ident().map_or_else(|| next_unnamed(), Alias::Named)`. -/
def aliasOr : Option Nat → P Alias
  | some v => pure (.named v)
  | none => anonFresh

/-- `parse_node_pattern` (cypher.rs). -/
def nodeP (o : Oracle) (F : Nat) : P (QNode Alias) := do
  tok .lparen
  let a ← tryIdent
  let alias ← aliasOr a
  let ls ← labelsP F []
  let attrs ← propsP o
  tok .rparen
  pure ⟨alias, ls, attrs⟩

-- RUST graph/src/parser/cypher.rs `Parser::parse_relationship_types` [PROVEN] C.Pattern typesP / C.ExprC2 spTypes (`:` alone no longer continues, #3300): C.PatternG typesP_sound, typesP_colon_refused, C.ExprC5 spTypes_sound, np_typesP, cn_typesP; PatternBugs type_colon_refused
/-- The relationship-type list (`parse_relationship_types`, cypher.rs, #3300): a name, then
while there is a `|` an optional `:` (the legacy `A|:B`) and another name. A bare `:` between
two names (`A:B`) is not a separator: it is left for the caller (`detailP`), which accepts
only `*`, a property map or `$param`, or `]` there, so `[:A:B]` is a syntax error. -/
def typesP : Nat → List Nat → P (List Nat)
  | 0, _ => fuelP
  | n + 1, acc => do
    let t ← ident
    let p ← opt .pipe
    if p then do
      let _ ← opt .colon
      typesP n (sins t acc)
    else pure (sins t acc)

/-- An optional integer hop bound (cypher.rs). -/
def hopP : P (Option Int) := do
  let c ← peek
  match c with
  | .int i => do next; pure (some i)
  | _ => pure none

/-- The `*`-range (cypher.rs). -/
def varLenP : P (Option (Nat × Option Nat)) := do
  let st ← opt .star
  if st then do
    let start ← hopP
    let dd ← opt .dotdot
    if dd then do
      let e ← hopP
      pure (some (asU32 (start.getD 1), e.map asU32))
    else match start with
      | some x => pure (some (asU32 x, some (asU32 x)))
      | none => pure (some (1, none))
  else pure none

/-- `[*1..1]` / `[*1]` collapse to a single hop (cypher.rs). -/
def normVL (vl : Option (Nat × Option Nat)) : Option (Nat × Option Nat) :=
  if vl = some (1, some 1) then none else vl

def badRange : Option (Nat × Option Nat) → Bool
  | some (mn, some mx) => decide (mn > mx)
  | _ => false

/-- The bracketed detail `[ ... ]` after `-[` (cypher.rs). -/
def detailP (o : Oracle) (F : Nat) (clause : CK) : P (Alias × List Nat × ET × Option (Nat × Option Nat)) := do
  let a ← tryIdent
  let alias ← aliasOr a
  let col ← opt .colon
  let types ← (if col then typesP F [] else pure [])
  let vl0 ← varLenP
  if badRange vl0 then fail else do
  if (normVL vl0).isSome && (clause == .create || clause == .merge) then fail else do
  let attrs ← propsP o
  tok .rbrack
  pure (alias, types, attrs, normVL vl0)

/-- `parse_relationship_pattern` (cypher.rs). Rust collects the
types through a `HashSet`, so their order is unspecified; the model keeps
first-occurrence order (only membership is observable downstream). -/
def relP (o : Oracle) (F : Nat) (clause : CK) (src : QNode Alias) : P (QRel Alias × QNode Alias) := do
  let inc ← opt .lt
  tok .dash
  let det ← opt .lbrack
  let d ← (if det then detailP o F clause else do
    let a ← anonFresh
    pure (a, [], leaf .map, none))
  tok .dash
  let out ← opt .gt
  let dst ← nodeP o F
  let mn := d.2.2.2.map (·.1)
  let mx := d.2.2.2.bind (·.2)
  if inc == out then
    if clause = .create then fail
    else pure (QRel.new d.1 d.2.1 d.2.2.1 src dst true mn mx, dst)
  else if inc then pure (QRel.new d.1 d.2.1 d.2.2.1 dst src false mn mx, dst)
  else pure (QRel.new d.1 d.2.1 d.2.2.1 src dst false mn mx, dst)

/-- `add_pattern_node` (cypher.rs). -/
def addPatNode (clause : CK) (gs : QG Alias × List Alias) (n : QNode Alias) : QG Alias × List Alias :=
  if n.alias ∈ gs.2 then (if clause = .match_ then gs.1.mergeNode n else gs.1, gs.2)
  else ((gs.1.addNode n).2, gs.2 ++ [n.alias])

/-- The anonymous-path chain (cypher.rs). Every relationship goes through
`add_pattern_relationship` (cypher.rs), which rejects an alias the pattern already holds
whatever the clause (#3289); before it only MATCH and CREATE did. -/
def chainA (o : Oracle) (F : Nat) (clause : CK) : Nat → QNode Alias → QG Alias × List Alias →
    P (QG Alias × List Alias)
  | 0, _, _ => fuelP
  | n + 1, left, gs => do
    let c ← peek
    if c = .dash ∨ c = .lt then do
      let rr ← relP o F clause left
      let ag := gs.1.addRel rr.1
      if !ag.1 then fail
      else chainA o F clause n rr.2 (addPatNode clause (ag.2, gs.2) rr.2)
    else pure gs

/-- The named-path chain (cypher.rs). A repeated relationship variable is an error in
every clause (#3289; it was MATCH only). -/
def chainN (o : Oracle) (F : Nat) (clause : CK) (p : Nat) : Nat → QNode Alias → List Alias →
    QG Alias × List Alias → P (QG Alias × List Alias)
  | 0, _, _, _ => fuelP
  | n + 1, left, vars, gs => do
    let c ← peek
    if c = .dash ∨ c = .lt then do
      let rr ← relP o F clause left
      let ag := gs.1.addRel rr.1
      if !ag.1 then fail
      else
        let gs' := addPatNode clause (ag.2, gs.2) rr.2
        chainN o F clause p n rr.2 (vars ++ [rr.1.alias, rr.2.alias]) gs'
    else pure (((gs.1.addPath ⟨.named p, vars⟩).2), gs.2)

/-- Identifier ids of `shortestPath` / `allShortestPaths` (compared
case-insensitively at cypher.rs; case folding is lexical). -/
def nmShortest : Nat := 4000001
def nmAllShortest : Nat := 4000002

/-- The rebuilt allShortestPaths relationship (cypher.rs). `inc` is whether the
relationship began with `<` (`is_incoming`, cypher.rs, #3112): once from/to are
swapped a same-alias `(a)<-[*]-(a)` has `src.alias = la`, so the arrow is what marks it
reversed. -/
def aspRel (r : QRel Alias) (la : Alias) (inc : Bool) : QRel Alias :=
  { QRel.new r.alias r.types r.attrs r.src r.dst r.bidir (some 1) r.maxH with
    asp := if !r.bidir && (r.src.alias != la || inc) then .rev else .fwd }

/-- **Fixed by #3112**: a same-alias `(a)<-[*]-(a)` (directed, `src.alias = la` after the
swap) is marked `Reversed` because of its `<`; the outgoing `(a)-[*]->(a)` stays `Forward`. -/
theorem aspRel_same_alias (r : QRel Alias) (la : Alias) (hd : r.bidir = false)
    (hs : r.src.alias = la) :
    (aspRel r la true).asp = .rev ∧ (aspRel r la false).asp = .fwd := by
  simp [aspRel, hd, hs]

/-- `if let Some(min) = relationship.min_hops && min > 1` (cypher.rs). -/
def minTooBig (r : QRel Alias) : Bool := match r.minH with | some m => decide (m > 1) | none => false

/-- The allShortestPaths relationship loop (cypher.rs). -/
def aspLoop (o : Oracle) (F : Nat) (clause : CK) (leftAlias : Alias) : Nat → QNode Alias → Bool →
    List Alias → QG Alias × List Alias → P (Bool × List Alias × (QG Alias × List Alias))
  | 0, _, _, _, _ => fuelP
  | n + 1, prev, found, vars, gs => do
    let c ← peek
    if c = .dash ∨ c = .lt then do
      let rr ← relP o F clause prev
      let r := rr.1
      if r.minH.isSome || r.maxH.isSome then
        if found then fail
        else if minTooBig r then fail
        else
          let r' := aspRel r leftAlias (decide (c = .lt))
          let ag := gs.1.addRel r'
          if !ag.1 then fail
          else
            let gs' := addPatNode clause (ag.2, gs.2) rr.2
            aspLoop o F clause leftAlias n rr.2 true (vars ++ [r'.alias, rr.2.alias]) gs'
      else
        let ag := gs.1.addRel r
        if !ag.1 then fail
        else
          let gs' := addPatNode clause (ag.2, gs.2) rr.2
          aspLoop o F clause leftAlias n rr.2 found (vars ++ [r.alias, rr.2.alias]) gs'
    else pure (found, vars, gs)

/-- How one pattern part ends: `break` out of the loop, `continue` straight
to the next part (allShortestPaths after its `,`), or fall through to the
separator check. -/
inductive PEnd | stop | cont | sep
  deriving DecidableEq

/-- `p = allShortestPaths(...)` (cypher.rs), after `p =`. -/
def aspPart (o : Oracle) (F : Nat) (clause : CK) (p : Nat) (gs : QG Alias × List Alias) :
    P (PEnd × (QG Alias × List Alias)) := do
  next
  tok .lparen
  let left ← nodeP o F
  let gs := addPatNode clause gs left
  let c ← peek
  if !(c = .dash ∨ c = .lt) then fail else do
  let res ← aspLoop o F clause left.alias F left false [left.alias] gs
  if !res.1 then fail else do
  tok .rparen
  let gs := (((res.2.2.1.addPath ⟨.named p, res.2.1⟩).2), res.2.2.2)
  let c ← peek
  if c = .comma then do next; pure (.cont, gs) else pure (.stop, gs)

/-- One pattern part (cypher.rs). -/
def partP (o : Oracle) (F : Nat) (clause : CK) (gs : QG Alias × List Alias) :
    P (PEnd × (QG Alias × List Alias)) := do
  let a ← tryIdent
  match a with
  | some p => do
    tok .eq
    let c ← peek
    if identOf c = some nmShortest then fail
    else if identOf c = some nmAllShortest then aspPart o F clause p gs
    else do
      let left ← nodeP o F
      let gs' ← chainN o F clause p F left [left.alias] (addPatNode clause gs left)
      pure (.sep, gs')
  | none => do
    let left ← nodeP o F
    let gs' ← chainA o F clause F left (addPatNode clause gs left)
    pure (.sep, gs')

/-- The part separator (cypher.rs): MERGE takes one part; `,`
continues; anything else ends the pattern. Since #2981 the clause's own
keyword ends it too (`MATCH a MATCH b` is two clauses, no longer folded). -/
def sepP (clause : CK) : P Bool := do
  if clause = .merge then pure false else do
  let c ← peek
  match c with
  | .comma => do next; pure true
  | _ => pure false

/-- `parse_pattern` (cypher.rs). -/
def patternLoop (o : Oracle) (F : Nat) (clause : CK) : Nat → QG Alias × List Alias → P (QG Alias)
  | 0, _ => fuelP
  | n + 1, gs => do
    let r ← partP o F clause gs
    match r.1 with
    | .stop => pure r.2.1
    | .cont => patternLoop o F clause n r.2
    | .sep => do
      let more ← sepP clause
      if more then patternLoop o F clause n r.2 else pure r.2.1

def patternP (o : Oracle) (F : Nat) (clause : CK) : P (QG Alias) :=
  patternLoop o F clause F (QG.empty, [])

/-- **A keyword used as a variable name keeps its spelling**: `(all)` and `(ALL)` name two
different variables (`MATCH (all:A), (ALL:A)` is a cross product), although both tokens are the
keyword `ALL` to the grammar. The first node's alias is the canonical spelling `all` and the
second's is the text `v` of the token, for any `v` other than that. -/
theorem keyword_spelling_is_the_name (o : Oracle) (v n : Nat) (hv : v ≠ kwId .all) :
    (match nodeP o 3 ([.lparen, .kw .all, .rparen], n) with
      | .ok a _ => some a.alias | _ => none) = some (.named (kwId .all)) ∧
    (match nodeP o 3 ([.lparen, .kwAs .all v, .rparen], n) with
      | .ok a _ => some a.alias | _ => none) = some (.named v) ∧
    Alias.named (kwId .all) ≠ Alias.named v := by
  refine ⟨?_, ?_, fun h => hv (Alias.named.inj h).symm⟩ <;> rfl

end FalkorParserGrammar.C
