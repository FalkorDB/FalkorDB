/-
# The clause parsers of `graph/src/parser/cypher.rs`

One model function per Rust function. All recursion (loops and the
`CALL {}` / `FOREACH` re-entries) runs on one budget `n`: every call made by
a function entered with `n + 1` gets `n`.
-/
import FalkorParserGrammar.C.Pattern
import FalkorParserGrammar.C.IR

namespace FalkorParserGrammar.C

/-- `optional_match_token!(lexer => K)`. -/
abbrev optK (k : CK) : P Bool := opt (.kw k)
/-- `match_token!(lexer => K)`. -/
abbrev tokK (k : CK) : P Unit := tok (.kw k)

/-- `parse_where` (cypher.rs). -/
def whereP (o : Oracle) : P (Option ET) := do
  let c ← peek
  if c = .kw .where_ then do
    next
    let e ← o.pe true
    if (aggName e).isSome then fail else pure (some e)
  else pure none

/-- `parse_orderby` after `ORDER` (cypher.rs). -/
def orderItems (o : Oracle) : Nat → List (ET × Bool) → P (List (ET × Bool))
  | 0, _ => fuelP
  | n + 1, acc => do
    let e ← o.pe false
    let a1 ← optK .asc
    let asc ← (if a1 then pure true else optK .ascending)
    let desc ← (if asc then pure false else do
      let d1 ← optK .desc
      if d1 then pure true else optK .descending)
    let more ← opt .comma
    if more then orderItems o n (acc ++ [(e, desc)]) else pure (acc ++ [(e, desc)])

def orderbyP (o : Oracle) (n : Nat) : P (List (ET × Bool)) := do
  tokK .by
  orderItems o n []

/-- The SKIP / LIMIT value check (cypher.rs): a
non-negative integer literal or a parameter. -/
def countOk (e : ET) : Bool :=
  match e.root with
  | .int i => decide (0 ≤ i)
  | .param _ => true
  | _ => false

def countP (o : Oracle) (k : CK) : P (Option ET) := do
  let b ← optK k
  if b then do
    let e ← o.pe false
    if countOk e then pure (some e) else fail
  else pure none

/-- `parse_orderby_skip_limit` (cypher.rs). -/
def oslP (o : Oracle) (n : Nat) : P (List (ET × Bool) × Option ET × Option ET) := do
  let b ← optK .order
  let ob ← (if b then orderbyP o n else pure [])
  let sk ← countP o .skip
  let li ← countP o .limit
  pure (ob, sk, li)

/-- `parse_named_exprs` (cypher.rs). An unaliased non-variable
projection is named by its source text, `o.txt` of the span. -/
def namedExprs (o : Oracle) (mustAlias : Bool) : Nat → List (Nat × ET) → P (List (Nat × ET))
  | 0, _ => fuelP
  | n + 1, acc => do
    let s0 ← getS
    let e ← o.pe true
    let c ← peek
    let item ← (if c = .kw .as_ then do
        next
        let v ← ident
        pure (v, e)
      else match e.root with
        | .var v => pure (v, e)
        | _ => if mustAlias then fail else do
          let s1 ← getS
          pure (o.txt s0 s1, e))
    let c2 ← peek
    if c2 = .comma then do
      next
      namedExprs o mustAlias n (acc ++ [item])
    else pure (acc ++ [item])

/-- The projection body shared by WITH and RETURN (cypher.rs). -/
def projP (o : Oracle) (mustAlias : Bool) (n : Nat) : P Proj := do
  let d ← optK .distinct
  let st ← opt .star
  let ae ← (if st then do
      let cm ← opt .comma
      if cm then do let es ← namedExprs o mustAlias n []; pure (true, es) else pure (true, [])
    else do let es ← namedExprs o mustAlias n []; pure (false, es))
  let osl ← oslP o n
  pure ⟨d, ae.1, ae.2, osl.1, osl.2.1, osl.2.2⟩

/-- `parse_with_clause` (cypher.rs). -/
def withP (o : Oracle) (write : Bool) (n : Nat) : P IR := do
  let p ← projP o true n
  let f ← whereP o
  pure (.with_ p f write)

/-- `parse_return_clause` (cypher.rs). -/
def returnP (o : Oracle) (write : Bool) (n : Nat) : P IR := do
  let p ← projP o false n
  pure (.return_ p write)

/-- `parse_unwind_clause` (cypher.rs). -/
def unwindP (o : Oracle) : P IR := do
  let e ← o.pe false
  tokK .as_
  let v ← ident
  pure (.unwind e v)

/-- `parse_match_clause` (cypher.rs). -/
def matchP (o : Oracle) (F : Nat) (optional : Bool) : P IR := do
  let p ← patternP o F .match_
  let f ← whereP o
  pure (.match_ p f optional)

/-- `parse_create_clause` (cypher.rs). -/
def createP (o : Oracle) (F : Nat) : P IR := do
  let p ← patternP o F .create
  pure (.create p)

/-- `parse_expression_list(OneOrMore)` (cypher.rs): at least one
expression, comma separated, no closing token. -/
def exprList1 (o : Oracle) : Nat → List ET → P (List ET)
  | 0, _ => fuelP
  | n + 1, acc => do
    let e ← o.pe false
    let c ← peek
    if c = .comma then do next; exprList1 o n (acc ++ [e]) else pure (acc ++ [e])

/-- The `loop` of `parse_expression_list` and its closing `)` (cypher.rs). -/
def exprItemsR (o : Oracle) : Nat → List ET → P (List ET)
  | 0, _ => fuelP
  | n + 1, acc => do
    let e ← o.pe false
    let c2 ← peek
    if c2 = .comma then do next; exprItemsR o n (acc ++ [e])
    else do tok .rparen; pure (acc ++ [e])

/-- `parse_expression_list(ZeroOrMoreClosedBy(RParen))` (cypher.rs). #3060: only an
empty list ends at once; after `,` an expression must follow (`f(1,)` is an error). -/
def exprListR (o : Oracle) (n : Nat) (acc : List ET) : P (List ET) := do
  let c ← peek
  if c = .rparen then do next; pure acc
  else exprItemsR o n acc

/-- `parse_delete_clause` (cypher.rs): consecutive DELETEs are
folded into one clause, `detach` if any of them is. -/
def deleteMore (o : Oracle) : Nat → List ET → Bool → P IR
  | 0, _, _ => fuelP
  | n + 1, es, det => do
    let c ← peek
    if c = .kw .delete ∨ c = .kw .detach then do
      let d ← optK .detach
      tokK .delete
      let more ← exprList1 o n []
      deleteMore o n (es ++ more) (det || d)
    else pure (.delete es det)

def deleteP (o : Oracle) (n : Nat) (isDetach : Bool) : P IR := do
  let es ← exprList1 o n []
  deleteMore o n es isDetach

/-- The `.prop.prop...` chain of a SET / REMOVE target (cypher.rs `parse_update_target`). -/
def dotChain : Nat → ET → P ET
  | 0, _ => fuelP
  | n + 1, e => do
    let c ← peek
    if c = .dot then do
      next
      let p ← ident
      dotChain n (.node (.prop p) [e])
    else pure e

/-- `reject_unparenthesized_target` (cypher.rs, #3060 / `fe619ac5f`): a target
that opened a nested expression must have opened it with `(` — the tree is a `Paren`. -/
def rejectUnparenP (t : ET) : P Unit := if t.root = .paren then pure () else fail

-- RUST graph/src/parser/cypher.rs `Parser::expect_property_after_paren` [PROVEN] C.Clauses expectDotP (inside targetP): C.ClausesG2 targetP_sound (GTarget.paren needs `.` after the `)`), Clauses.set_paren_needs_dot, ClauseBugs set_paren_target_refused (#3300)
/-- `expect_property_after_paren` (cypher.rs, #3300): a parenthesised target is only
the subject of a property lookup, `(n).x`, so the `)` must be followed by `.`. -/
def expectDotP : P Unit := do
  let c ← peek
  if c = .dot then pure () else fail

/-- The target of a SET / REMOVE item (cypher.rs). -/
def targetP (o : Oracle) : P ET := do
  let r ← o.pp
  if r.2 then do
    rejectUnparenP r.1
    let e ← o.pe false
    tok .rparen
    expectDotP
    pure e
  else pure r.1

-- RUST graph/src/parser/cypher.rs `Parser::parse_update_target` [PROVEN] C.Clauses updateTargetP (target + `.prop` chain, `(expr, has_properties)`), C.ClausesG2 updateTargetP_sound (GUpdate), C.ClausesNP np_updateTargetP; the depth charges only add failures: proofs/lexer updateTarget_bounded (new in #2900)
/-- `parse_update_target` (cypher.rs, new in #2900): what a `SET` / `REMOVE` item
updates, an expression with an optional `.prop.prop...` chain, and whether a chain was present.
The depth charges (`check_depth` on the target and after each lookup) only add failures, so
they are in `proofs/lexer` (`updateTarget_bounded`) and not here. -/
def updateTargetP (o : Oracle) (F : Nat) : P (ET × Bool) := do
  let t ← targetP o
  let c ← peek
  if c = .dot then do
    let e ← dotChain F t
    pure (e, true)
  else pure (t, false)

/-- `parse_set_items` (cypher.rs). -/
def setItems (o : Oracle) (F : Nat) : Nat → List SetItem → P (List SetItem)
  | 0, _ => fuelP
  | n + 1, acc => do
    let r ← updateTargetP o F
    let item ← (if r.2 then do
        tok .eq
        let v ← o.pe false
        pure (SetItem.attr r.1 v false)
      else do
        let c ← peek
        if c = .colon then
          match r.1.root with
          | .var v => do let ls ← labelsP F []; pure (SetItem.label v ls)
          | _ => fail
        else do
          let eq ← opt .eq
          if eq then do
            let v ← o.pe false
            pure (SetItem.attr r.1 v true)
          else do
            tok .plusEq
            let v ← o.pe false
            pure (SetItem.attr r.1 v false))
    let more ← opt .comma
    if more then setItems o F n (acc ++ [item]) else pure (acc ++ [item])

/-- `parse_set_clause` (cypher.rs): consecutive SETs fold. -/
def setMore (o : Oracle) (F : Nat) : Nat → List SetItem → P IR
  | 0, _ => fuelP
  | n + 1, acc => do
    let b ← optK .set
    if b then do let is ← setItems o F F acc; setMore o F n is else pure (.set acc)

def setP (o : Oracle) (F : Nat) : P IR := do
  let is ← setItems o F F []
  setMore o F F is

/-- The `hasLabels` function id (cypher.rs). -/
def fnHasLabels : Nat := 5000001

/-- `parse_remove_items` (cypher.rs). -/
def removeItems (o : Oracle) (F : Nat) : Nat → List ET → P (List ET)
  | 0, _ => fuelP
  | n + 1, acc => do
    let r ← updateTargetP o F
    let item ← (if r.2 then pure r.1
      else do
        let c ← peek
        if c = .colon then do
          let ls ← labelsP F []
          pure (ET.node (.func fnHasLabels false) [r.1, .node .list (ls.map (fun l => leaf (.str l)))])
        else fail)
    let more ← opt .comma
    if more then removeItems o F n (acc ++ [item]) else pure (acc ++ [item])

/-- `parse_remove_clause` (cypher.rs). -/
def removeMore (o : Oracle) (F : Nat) : Nat → List ET → P IR
  | 0, _ => fuelP
  | n + 1, acc => do
    let b ← optK .remove
    if b then do let is ← removeItems o F F acc; removeMore o F n is else pure (.remove acc)

def removeP (o : Oracle) (F : Nat) : P IR := do
  let is ← removeItems o F F []
  removeMore o F F is

/-- `parse_merge_clause` (cypher.rs). -/
def mergeActions (o : Oracle) (F : Nat) : Nat → List SetItem → List SetItem → P (List SetItem × List SetItem)
  | 0, _, _ => fuelP
  | n + 1, oc, om => do
    let on ← optK .on
    if on then do
      let m ← optK .match_
      if m then do
        tokK .set
        let om' ← setItems o F F om
        mergeActions o F n oc om'
      else do
        let c ← optK .create
        if c then do
          tokK .set
          let oc' ← setItems o F F oc
          mergeActions o F n oc' om
        else fail
    else pure (oc, om)

def mergeP (o : Oracle) (F : Nat) : P IR := do
  let p ← patternP o F .merge
  let a ← mergeActions o F F [] []
  pure (.merge p a.1 a.2)

/-- `ExprIR::Constant(Value::String(","))` (cypher.rs). -/
def strComma : Nat := 5000002

/-- The LOAD CSV arm of `parse_reading_clasue` (cypher.rs), after LOAD. -/
def loadCsvP (o : Oracle) : P IR := do
  tokK .csv
  let w ← optK .with_
  -- #3060: `WITH` must be followed by `HEADERS` (cypher.rs)
  let hd ← (if w then do tokK .headers; pure true else pure false)
  tokK .from
  let path ← o.pe false
  tokK .as_
  let v ← ident
  let ft ← optK .fieldterminator
  let dl ← (if ft then o.pe false else pure (leaf (.str strComma)))
  pure (.loadCsv path hd dl v)

/-- `parse_reading_clasue` (cypher.rs). -/
def readingP (o : Oracle) (F : Nat) : P IR := do
  let op ← optK .optional
  if op then do tokK .match_; matchP o F true
  else do
    let c ← peek
    match c with
    | .kw .match_ => do next; matchP o F false        -- #3060: no second `MATCH` (936-941)
    | .kw .unwind => do next; unwindP o
    | .kw .load => do next; loadCsvP o
    | _ => oops                                   -- `unreachable!()` (979)

/-- Reading-clause and updating-clause keywords (cypher.rs). -/
def isReadKw : CT → Bool
  | .kw .optional | .kw .match_ | .kw .unwind | .kw .call | .kw .load => true
  | _ => false
def isWriteKw : CT → Bool
  | .kw .create | .kw .merge | .kw .delete | .kw .detach | .kw .set | .kw .remove
  | .kw .foreach => true
  | _ => false

/-- `parse_dotted_ident` (cypher.rs). -/
def dottedP : Nat → List Nat → P (List Nat)
  | 0, _ => fuelP
  | n + 1, acc => do
    let c ← peek
    if c = .dot then do next; let v ← ident; dottedP n (acc ++ [v]) else pure acc

/-- YIELD items (cypher.rs): `name [AS alias]`, comma separated. -/
def yieldItems : Nat → List Nat → List (Option Nat) → P (List Nat × List (Option Nat))
  | 0, _, _ => fuelP
  | n + 1, outs, als => do
    let v ← ident
    let a ← optK .as_
    let p ← (if a then do let al ← ident; pure (al, some v) else pure (v, none))
    let more ← opt .comma
    if more then yieldItems n (outs ++ [p.1]) (als ++ [p.2]) else pure (outs ++ [p.1], als ++ [p.2])

/-- `CALL procedure` (cypher.rs), after CALL, not `{`. -/
def callProcP (o : Oracle) (F : Nat) : P IR := do
  let v ← ident
  let name ← dottedP F [v]
  match o.proc name with
  | none => fail
  | some fi => do
    let lp ← opt .lparen
    let args ← (if lp then exprListR o F [] else pure [])
    if !(fi.lo ≤ args.length ∧ args.length ≤ fi.hi) then fail else do
    let y ← optK .yield_
    if y then do
      let ya ← yieldItems F [] []
      let f ← whereP o
      pure (.call name args ya.1 ya.2 f true)
    else if fi.isProc then pure (.call name args fi.outputs (fi.outputs.map (fun _ => none)) none false)
    else pure (.call name args [] [] none false)

-- `body_has_return` is `bodyHasReturn` (IR.lean).

mutual
/-- `parse_query` (cypher.rs). -/
def queryP (o : Oracle) (F : Nat) : Nat → P IR
  | 0 => fuelP
  | n + 1 => do
    let first ← singleP o F n
    let u ← optK .union
    if u then do
      let all ← optK .all
      let second ← singleP o F n
      unionMore o F n all [first, second]
    else pure first
/-- The `while UNION` loop (cypher.rs). -/
def unionMore (o : Oracle) (F : Nat) : Nat → Bool → List IR → P IR
  | 0, _, _ => fuelP
  | n + 1, all, bs => do
    let u ← optK .union
    if u then do
      let a ← optK .all
      if a != all then fail else do
      let b ← singleP o F n
      unionMore o F n all (bs ++ [b])
    else pure (.union bs all)
/-- `parse_single_query` (cypher.rs). -/
def singleP (o : Oracle) (F : Nat) : Nat → P IR
  | 0 => fuelP
  | n + 1 => do
    let r ← segments o F n [] false
    let cl := r.1
    let write := r.2
    let ret ← optK .return_
    let res ← (if ret then do
        let rc ← returnP o write n
        let c ← peek
        if c = .eof ∨ c = .kw .union ∨ c = .semi ∨ c = .rbrace then pure (cl ++ [rc], false)
        else fail
      else pure (cl, write))
    let c ← peek
    if c = .kw .union ∨ c = .semi ∨ c = .rbrace then pure (.query res.1 res.2)
    else do tok .eof; pure (.query res.1 res.2)
/-- The `loop { reading* updating* (WITH | break) }` (cypher.rs). -/
def segments (o : Oracle) (F : Nat) : Nat → List IR → Bool → P (List IR × Bool)
  | 0, _, _ => fuelP
  | n + 1, cl, _ => do
    let cl1 ← readings o F n cl
    let w ← writings o F n cl1 false
    let wi ← optK .with_
    if wi then do
      let wc ← withP o w.2 n
      segments o F n (w.1 ++ [wc]) false
    else
      if w.2 then do
        let c ← peek
        if isReadKw c then fail else pure w
      else pure w
/-- `while let MATCH|OPTIONAL|UNWIND|CALL|LOAD` (cypher.rs). -/
def readings (o : Oracle) (F : Nat) : Nat → List IR → P (List IR)
  | 0, _ => fuelP
  | n + 1, cl => do
    let c ← peek
    if isReadKw c then
      if c = .kw .call then do
        next
        let cs ← callP o F n
        readings o F n (cl ++ cs)
      else do
        let r ← readingP o F
        readings o F n (cl ++ [r])
    else pure cl
/-- `while let CREATE|MERGE|DELETE|DETACH|SET|REMOVE|FOREACH` (cypher.rs). -/
def writings (o : Oracle) (F : Nat) : Nat → List IR → Bool → P (List IR × Bool)
  | 0, _, _ => fuelP
  | n + 1, cl, w => do
    let c ← peek
    if isWriteKw c then do
      let r ← writingP o F n
      writings o F n (cl ++ [r]) true
    else pure (cl, w)
/-- `parse_writing_clause` (cypher.rs). -/
def writingP (o : Oracle) (F : Nat) : Nat → P IR
  | 0 => fuelP
  | n + 1 => do
    let c ← peek
    match c with
    | .kw .create => do next; createP o F
    | .kw .merge => do next; mergeP o F
    | .kw .detach | .kw .delete => do
      let d ← optK .detach
      tokK .delete
      deleteP o n d
    | .kw .set => do next; setP o F
    | .kw .remove => do next; removeP o F
    | .kw .foreach => do next; foreachP o F n
    | _ => oops                                   -- `unreachable!()` (1028)
/-- `parse_call_clause` (cypher.rs), after CALL. -/
def callP (o : Oracle) (F : Nat) : Nat → P (List IR)
  | 0 => fuelP
  | n + 1 => do
    let c ← peek
    if c = .lbrace then do
      next
      let body ← queryP o F n
      tok .rbrace
      pure [.callSub body (bodyHasReturn body)]
    else do
      let r ← callProcP o F
      pure [r]
/-- `parse_foreach_clause` (cypher.rs), after FOREACH. -/
def foreachP (o : Oracle) (F : Nat) : Nat → P IR
  | 0 => fuelP
  | n + 1 => do
    tok .lparen
    let v ← ident
    tokK .in_
    let l ← o.pe false
    if (aggName l).isSome then fail else do
    tok .pipe
    let body ← foreachBody o F n []
    tok .rparen
    if body = [] then fail else pure (.forEach l v body)
/-- The FOREACH body loop (cypher.rs). -/
def foreachBody (o : Oracle) (F : Nat) : Nat → List IR → P (List IR)
  | 0, _ => fuelP
  | n + 1, body => do
    let c ← peek
    match c with
    | .kw .create => do next; let r ← createP o F; foreachBody o F n (body ++ [r])
    | .kw .merge => do next; let r ← mergeP o F; foreachBody o F n (body ++ [r])
    | .kw .detach | .kw .delete => do
      let d ← optK .detach
      tokK .delete
      let r ← deleteP o n d
      foreachBody o F n (body ++ [r])
    | .kw .set => do next; let r ← setP o F; foreachBody o F n (body ++ [r])
    | .kw .remove => do next; let r ← removeP o F; foreachBody o F n (body ++ [r])
    | .kw .foreach => do next; let r ← foreachP o F n; foreachBody o F n (body ++ [r])
    | _ => pure body
end

/-- `expect_end_of_input` (cypher.rs). -/
def endP : Nat → P Unit
  | 0 => fuelP
  | n + 1 => do
    let c ← peek
    if c = .semi then do next; endP n
    else if c = .eof then pure () else fail

end FalkorParserGrammar.C
