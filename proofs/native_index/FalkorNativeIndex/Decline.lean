import FalkorNativeIndex.Query
set_option linter.unusedSimpArgs false

/-!
# `IndexQuery` with every variant (`graph/src/index/mod.rs`)

`Pred` is the full `IndexQuery` (the other projects' `IndexQuery` folds `And`/`Point`/`ArrayContains`
into `other`, which is all the numeric column needs); `Pred.toQuery` is that fold. A predicate the
native index declines falls back to a checked label scan on main (`scanOpH_declined`, `ScanNew.lean`).
-/

namespace NI

/-- `IndexQuery<Value>` (`index/mod.rs`) with every variant. -/
inductive Pred where
  | equal (key : String) (value : Value)
  | range (key : String) (min max : Option Value) (incMin incMax : Bool)
  | or (children : List Pred)
  | and (children : List Pred)
  | inList (key : String) (list : Option (List Value))
  | point (key : String) (centre radius : Value)
  | arrayContains (key : String) (value : Value)

mutual
/-- The column's view of a predicate (`IndexQuery`). -/
def Pred.toQuery : Pred → IndexQuery
  | .equal k v => .equal k v
  | .range k mn mx a b => .range k mn mx a b
  | .or cs => .or (Pred.toQueries cs)
  | .and cs => .and (Pred.toQueries cs)
  | .inList k l => .inList k l
  | .point k c r => .point k c r
  | .arrayContains k v => .arrayContains k v
def Pred.toQueries : List Pred → List IndexQuery
  | [] => []
  | c :: cs => c.toQuery :: Pred.toQueries cs
end

end NI
