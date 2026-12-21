/-
# The `Display` impls of `graph/src/parser/ast.rs` and small parser glue

Names are ids, printed with `toString`. Each theorem states exactly what the
impl writes for the shape at hand.
-/
import FalkorParserGrammar.C.IR
import FalkorParserGrammar.C.Pattern
import FalkorParserGrammar.C.Clauses

namespace FalkorParserGrammar.C

def joinSep (sep : String) : List String → String
  | [] => ""
  | [a] => a
  | a :: as => a ++ sep ++ joinSep sep as

/-- `impl Display for ExprIR` (ast.rs), one arm per operator. -/
def fmtOp : EOp → String
  | .var v => toString v
  | .param p => "@" ++ toString p
  | .int i => toString i
  | .str s => toString s
  | .null => "null"
  | .bool b => toString b
  | .prop p => "property(" ++ toString p ++ ")"
  | .func f _ => toString f ++ "()"
  | .list => "[]"
  | .map => "{}"
  | .paren => "()"
  | .distinct => "distinct"
  | .case_ _ => "CASE"
  | .quant q v => (match q with | 0 => "all" | 1 => "any" | 2 => "none" | _ => "single") ++ " " ++ toString v
  | .listComp v => "list comp(" ++ toString v ++ ")"
  | .reduce a i => "reduce(" ++ toString a ++ ", " ++ toString i ++ ")"
  | .patComp => "pattern comp"
  | .shortest .. => "shortestPath()"
  | .pattern => "<pattern>"
  | .other _ => "?"

theorem fmtOp_var (v : Nat) : fmtOp (.var v) = toString v := rfl
theorem fmtOp_param (p : Nat) : fmtOp (.param p) = "@" ++ toString p := rfl
theorem fmtOp_prop (p : Nat) : fmtOp (.prop p) = "property(" ++ toString p ++ ")" := rfl

/-- `impl Display for QuantifierType` (ast.rs). -/
def fmtQuant : Nat → String
  | 0 => "all" | 1 => "any" | 2 => "none" | _ => "single"
theorem fmtQuant_spec : fmtQuant 0 = "all" ∧ fmtQuant 1 = "any" ∧ fmtQuant 2 = "none" ∧
    fmtQuant 3 = "single" := ⟨rfl, rfl, rfl, rfl⟩

/-- `impl Display for QueryNode` (ast.rs). -/
def fmtNode (n : QNode Alias) : String :=
  if n.labels.isEmpty then "(" ++ toString n.alias ++ ")"
  else "(" ++ toString n.alias ++ ":" ++ joinSep ":" (n.labels.map toString) ++ ")"
theorem fmtNode_nolabel (n : QNode Alias) (h : n.labels = []) : fmtNode n = "(" ++ toString n.alias ++ ")" := by
  simp [fmtNode, h]

/-- `impl Display for QueryRelationship` (ast.rs). -/
def fmtRel (r : QRel Alias) : String :=
  let dir := if r.bidir then "" else ">"
  if r.types.isEmpty then
    "(" ++ toString r.src.alias ++ ")-[" ++ toString r.alias ++ "]-" ++ dir ++ "(" ++ toString r.dst.alias ++ ")"
  else
    "(" ++ toString r.src.alias ++ ")-[" ++ toString r.alias ++ ":" ++ joinSep "|" (r.types.map toString) ++
      "]-" ++ dir ++ "(" ++ toString r.dst.alias ++ ")"
-- RUST graph/src/parser/ast.rs `<QueryRelationship<T, L, TVar> as Display>::fmt` [PROVEN] C.Fmt fmtRel_untyped_undirected
theorem fmtRel_untyped_undirected (r : QRel Alias) (ht : r.types = []) (hb : r.bidir = true) :
    fmtRel r = "(" ++ toString r.src.alias ++ ")-[" ++ toString r.alias ++ "]-(" ++ toString r.dst.alias ++ ")" := by
  simp [fmtRel, ht, hb, String.append_assoc]

/-- `impl Display for QueryGraph` (ast.rs): every node, relationship
and path variable followed by `", "`. -/
def fmtGraph (g : QG Alias) : String :=
  String.join (g.nodes.map (fun n => fmtNode n ++ ", ")) ++
  String.join (g.rels.map (fun r => fmtRel r ++ ", ")) ++
  String.join (g.paths.map (fun p => toString p.var ++ ", "))
theorem fmtGraph_empty : fmtGraph QG.empty = "" := rfl

/-- `impl Display for SetItem` (ast.rs). -/
def fmtSetItem (fe : ET → String) : SetItem → String
  | .attr t v r => fe t ++ " " ++ (if r then "=" else "+=") ++ " " ++ fe v
  | .label v ls => toString v ++ ":" ++ joinSep ":" (ls.map toString)
theorem fmtSetItem_attr (fe : ET → String) (t v : ET) (r : Bool) :
    fmtSetItem fe (.attr t v r) = fe t ++ " " ++ (if r then "=" else "+=") ++ " " ++ fe v := rfl

/-- `impl Display for QueryIR` (ast.rs), for the clause headers. -/
def fmtIR (fe : ET → String) : IR → String
  | .match_ p _ _ => "MATCH " ++ fmtGraph p ++ "\n"
  | .merge p _ _ => "MERGE " ++ fmtGraph p ++ "\n"
  | .create p => "CREATE " ++ fmtGraph p
  | .unwind e v => "UNWIND " ++ toString v ++ ":\n" ++ fe e
  | .delete es _ => "DELETE:\n" ++ String.join (es.map fe)
  | .set is => "SET:\n" ++ String.join (is.map (fmtSetItem fe))
  | .remove is => "REMOVE:\n" ++ String.join (is.map fe)
  | .with_ p _ _ => "WITH:\n" ++ String.join (p.exprs.map (fun e => toString e.1))
  | .return_ p _ => "RETURN:\n" ++ String.join (p.exprs.map (fun e => toString e.1))
  | _ => "…"
theorem fmtIR_return (fe : ET → String) (p : Proj) (w : Bool) :
    fmtIR fe (.return_ p w) = "RETURN:\n" ++ String.join (p.exprs.map (fun e => toString e.1)) := rfl

/-! ## Parser glue -/

-- RUST graph/src/parser/cypher.rs `Parser::add_pattern_node` [PROVEN] C.Fmt addPatNode_spec; PatternBugs fixed3303_anon_name_distinct (W4-parse-1 fixed by #3303: aliases are `Alias`, an unnamed one never equals a written name)
/-- `add_pattern_node` (cypher.rs): a new alias is added; a
repeated one is merged into the existing node in MATCH and ignored in
CREATE / MERGE. -/
theorem addPatNode_spec (cl : CK) (g : QG Alias) (seen : List Alias) (n : QNode Alias) :
    (n.alias ∉ seen → addPatNode cl (g, seen) n = ((g.addNode n).2, seen ++ [n.alias])) ∧
    (n.alias ∈ seen → cl = .match_ → addPatNode cl (g, seen) n = (g.mergeNode n, seen)) ∧
    (n.alias ∈ seen → cl ≠ .match_ → addPatNode cl (g, seen) n = (g, seen)) := by
  refine ⟨fun h => ?_, fun h hc => ?_, fun h hc => ?_⟩ <;> simp [addPatNode, *]

-- RUST graph/src/parser/cypher.rs `Parser::match_dot_property_separator` [PROVEN] C.Fmt dotSep_spec; C.Index idxMore_sound
/-- `match_dot_property_separator` (cypher.rs): consumes a `.`, fails otherwise. -/
theorem dotSep_spec (s : PS) : (s.cur = .dot → tok .dot s = .ok () s.adv) ∧
    (s.cur ≠ .dot → tok .dot s = .err) := by
  constructor <;> intro h <;> simp [tok, h]

-- RUST graph/src/parser/cypher.rs `Parser::parse_property_name` [PROVEN] C.Fmt propName_spec (= parse_ident)
/-- `parse_property_name` (cypher.rs) reads exactly like `parse_ident`. -/
theorem propName_spec : propName = ident := rfl

end FalkorParserGrammar.C
