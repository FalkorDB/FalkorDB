/-
# Glue in `matrix.rs` / `vector.rs`: operator and type selection, descriptor
# table, accessors, `encode` round trip, `Vector::Iter::new`

| here | there |
| --- | --- |
| `addOp`/`applyOp` | `EWiseAdd::add_op` (matrix.rs, the `bool` and `u64` impls) |
| `newMatrix`       | `MatrixType::new_matrix` (:298, impls :305, :314) |
| `Desc`/`descOf`   | `enum Descriptor` (:232) / `From<Descriptor> for GrB_Descriptor` (:323) |
| `encodeM`/`scrub` | `Encode<19> for Matrix` (:528), header pointers nulled (:554-565) |
| `MatH.inner`/`isSynced` | `inner` (:762) / `is_synced` (:874) |
| `sparsityName`    | `sparsity_status` (:1183) |
| `posB`/`posU`     | `IterExtract::pos` (:1826, impls :1843 bool, :1863 u64) |
| `vecFrom`/`ptr`   | `From<GrB_Vector>` (vector.rs) / `ptr` |
| `vIterNew`        | `vector::Iter::new` (vector.rs) |

The GraphBLAS constants are named by their C meaning (`GrB_DESC_RC` =
replace + complemented mask, …); that naming is the C API spec, here a
definition (`descFlags`).
-/
namespace GBWGlue

/-! ## `add_op` -/

inductive ElemTy | bool | u64 deriving DecidableEq
inductive BinOp | anyBool | secondU64 deriving DecidableEq

-- RUST graph/src/graph/graphblas/matrix.rs `EWiseAdd::add_op` [PROVEN] GBWGlue.addOp: addOp_u64_second, addOp_bool_true
-- RUST graph/src/graph/graphblas/matrix.rs `<bool as EWiseAdd>::add_op` [PROVEN] GBWGlue.addOp .bool: addOp_bool_true
-- RUST graph/src/graph/graphblas/matrix.rs `<u64 as EWiseAdd>::add_op` [PROVEN] GBWGlue.addOp .u64: addOp_u64_second
def addOp : ElemTy → BinOp
  | .bool => .anyBool
  | .u64 => .secondU64

/-- `GxB_ANY_BOOL(a,b)` may return either; `GrB_SECOND_UINT64(a,b) = b`. -/
def applyOp (op : BinOp) (a b : Nat) : Nat → Prop
  | r => match op with
    | .anyBool => r = a ∨ r = b
    | .secondU64 => r = b

/-- On a `u64` layer the delta (second operand) wins: the shadowing rule `flush` needs. -/
theorem addOp_u64_second (a b : Nat) : applyOp (addOp .u64) a b b ∧ ∀ r, applyOp (addOp .u64) a b r → r = b :=
  ⟨rfl, fun _ h => h⟩
/-- On a `bool` layer any of the two `true`s is fine: the result is `true`. -/
theorem addOp_bool_true (r : Nat) (h : applyOp (addOp .bool) 1 1 r) : r = 1 := by
  rcases h with h | h <;> exact h

/-! ## `new_matrix` -/

structure Mat where
  ty : ElemTy
  ents : List (Nat × Nat)
  nrows : Nat
  ncols : Nat

-- RUST graph/src/graph/graphblas/matrix.rs `MatrixType::new_matrix` [PROVEN] GBWGlue.newMatrix: newMatrix_spec
-- RUST graph/src/graph/graphblas/matrix.rs `<bool as MatrixType>::new_matrix` [PROVEN] GBWGlue.newMatrix .bool: newMatrix_spec
-- RUST graph/src/graph/graphblas/matrix.rs `<u64 as MatrixType>::new_matrix` [PROVEN] GBWGlue.newMatrix .u64: newMatrix_spec
def newMatrix (ty : ElemTy) (r c : Nat) : Mat := ⟨ty, [], r, c⟩
theorem newMatrix_spec (ty : ElemTy) (r c : Nat) :
    (newMatrix ty r c).ents = [] ∧ (newMatrix ty r c).nrows = r ∧ (newMatrix ty r c).ncols = c ∧
    (newMatrix ty r c).ty = ty := ⟨rfl, rfl, rfl, rfl⟩

/-! ## `Descriptor` → `GrB_Descriptor` -/

inductive Desc
  | T0 | T1 | T0T1 | C | CT0 | CT1 | CT0T1 | S | ST0 | ST1 | ST0T1 | SC | SCT0 | SCT1 | SCT0T1
  | R | RT0 | RT1 | RT0T1 | RC | RCT0 | RCT1 | RCT0T1 | RS | RST0 | RST1 | RST0T1 | RSC | RSCT0
  | RSCT1 | RSCT0T1
  deriving DecidableEq, Repr

/-- The predefined `GrB_DESC_*` object: (replace, structural, complement, T0, T1). -/
structure Flags where
  r : Bool
  s : Bool
  c : Bool
  t0 : Bool
  t1 : Bool
  deriving DecidableEq, Repr

-- RUST graph/src/graph/graphblas/matrix.rs `<GrB_Descriptor as From<Descriptor>>::from` [PROVEN] GBWGlue.descOf: descOf_injective, descOf_nondefault, descOf_RC, allDesc_complete
/-- `From<Descriptor>` (:323): each variant to the `GrB_DESC_` constant of the same name. -/
def descOf : Desc → Flags
  | .T0 => ⟨false, false, false, true, false⟩ | .T1 => ⟨false, false, false, false, true⟩
  | .T0T1 => ⟨false, false, false, true, true⟩ | .C => ⟨false, false, true, false, false⟩
  | .CT0 => ⟨false, false, true, true, false⟩ | .CT1 => ⟨false, false, true, false, true⟩
  | .CT0T1 => ⟨false, false, true, true, true⟩ | .S => ⟨false, true, false, false, false⟩
  | .ST0 => ⟨false, true, false, true, false⟩ | .ST1 => ⟨false, true, false, false, true⟩
  | .ST0T1 => ⟨false, true, false, true, true⟩ | .SC => ⟨false, true, true, false, false⟩
  | .SCT0 => ⟨false, true, true, true, false⟩ | .SCT1 => ⟨false, true, true, false, true⟩
  | .SCT0T1 => ⟨false, true, true, true, true⟩ | .R => ⟨true, false, false, false, false⟩
  | .RT0 => ⟨true, false, false, true, false⟩ | .RT1 => ⟨true, false, false, false, true⟩
  | .RT0T1 => ⟨true, false, false, true, true⟩ | .RC => ⟨true, false, true, false, false⟩
  | .RCT0 => ⟨true, false, true, true, false⟩ | .RCT1 => ⟨true, false, true, false, true⟩
  | .RCT0T1 => ⟨true, false, true, true, true⟩ | .RS => ⟨true, true, false, false, false⟩
  | .RST0 => ⟨true, true, false, true, false⟩ | .RST1 => ⟨true, true, false, false, true⟩
  | .RST0T1 => ⟨true, true, false, true, true⟩ | .RSC => ⟨true, true, true, false, false⟩
  | .RSCT0 => ⟨true, true, true, true, false⟩ | .RSCT1 => ⟨true, true, true, false, true⟩
  | .RSCT0T1 => ⟨true, true, true, true, true⟩

def allDesc : List Desc :=
  [.T0, .T1, .T0T1, .C, .CT0, .CT1, .CT0T1, .S, .ST0, .ST1, .ST0T1, .SC, .SCT0, .SCT1, .SCT0T1,
   .R, .RT0, .RT1, .RT0T1, .RC, .RCT0, .RCT1, .RCT0T1, .RS, .RST0, .RST1, .RST0T1, .RSC, .RSCT0,
   .RSCT1, .RSCT0T1]

theorem allDesc_complete (d : Desc) : d ∈ allDesc := by cases d <;> decide

/-- The table is a bijection onto the 31 non-default flag sets. -/
theorem descOf_injective (a b : Desc) (h : descOf a = descOf b) : a = b := by
  cases a <;> cases b <;> first | rfl | (simp [descOf] at h)

theorem descOf_nondefault (d : Desc) : descOf d ≠ ⟨false, false, false, false, false⟩ := by
  cases d <;> decide

/-- The one the folds use: `RC` = replace + complemented mask (`<!dm, replace>`). -/
theorem descOf_RC : descOf .RC = ⟨true, false, true, false, false⟩ := rfl

/-! ## Handle accessors, `is_synced`, `sparsity_status` -/

structure MatH where
  handle : Nat
  hasPending : Bool

-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::inner` [PROVEN] GBWGlue.MatH.inner: inner_eq (#3090: reads Arc<Handle>.0, no ownership transfer)
-- RUST graph/src/graph/graphblas/matrix.rs `Iter::matrix` [PROVEN] Iter::matrix (#3090): private accessor returning self.m.0 (same read as Matrix::inner, GBWGlue.MatH.inner_eq); no free, no ownership transfer
def MatH.inner (m : MatH) : Nat := m.handle
-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::is_synced` [PROVEN] GBWGlue.MatH.isSynced: isSynced_iff
def MatH.isSynced (m : MatH) : Bool := !m.hasPending
theorem inner_eq (m : MatH) : m.inner = m.handle := rfl
theorem isSynced_iff (m : MatH) : m.isSynced = true ↔ m.hasPending = false := by
  simp [MatH.isSynced]

-- RUST graph/src/graph/graphblas/matrix.rs `Matrix::sparsity_status` [PROVEN] GBWGlue.sparsityName: sparsityName_known, sparsityName_other
/-- `GxB_HYPERSPARSE = 1`, `GxB_SPARSE = 2`, `GxB_BITMAP = 4`, `GxB_FULL = 8` (GraphBLAS.h). -/
def sparsityName (code : Nat) : String :=
  if code = 1 then "hypersparse" else if code = 2 then "sparse"
  else if code = 4 then "bitmap" else if code = 8 then "full" else "unknown"

theorem sparsityName_known : sparsityName 1 = "hypersparse" ∧ sparsityName 2 = "sparse" ∧
    sparsityName 4 = "bitmap" ∧ sparsityName 8 = "full" := ⟨rfl, rfl, rfl, rfl⟩
theorem sparsityName_other (c : Nat) (h : c ≠ 1 ∧ c ≠ 2 ∧ c ≠ 4 ∧ c ≠ 8) : sparsityName c = "unknown" := by
  simp [sparsityName, h.1, h.2.1, h.2.2.1, h.2.2.2]

/-! ## `IterExtract::pos` -/

-- RUST graph/src/graph/graphblas/matrix.rs `IterExtract::pos` [PROVEN] GBWGlue.posB/posU: posB_eq, posU_eq
-- RUST graph/src/graph/graphblas/matrix.rs `<BoolExtract as IterExtract>::pos` [PROVEN] GBWGlue.posB: posB_eq
def posB (it : Nat × Nat) : Nat × Nat := it
-- RUST graph/src/graph/graphblas/matrix.rs `<Uint64Extract as IterExtract>::pos` [PROVEN] GBWGlue.posU: posU_eq, posU_agrees
def posU (it : Nat × Nat × Nat) : Nat × Nat := (it.1, it.2.1)
theorem posB_eq (r c : Nat) : posB (r, c) = (r, c) := rfl
/-- The value never takes part in merge order. -/
theorem posU_eq (r c v : Nat) : posU (r, c, v) = (r, c) := rfl
theorem posU_agrees (r c v : Nat) : posU (r, c, v) = posB (r, c) := rfl

/-! ## `Matrix::encode` (:528)

`encode` unloads the matrix into a fresh `GxB_Container`, writes the container
struct bytes then the five component vectors `x, h, p, i, b`, and loads the
container back. The C spec relied on (`GxB_unload`/`GxB_load` are inverse, and
leave/restore the matrix contents) is the hypothesis `UnloadLoad`.

The header (matrix.rs) is written from a copy whose
pointer fields (`p, h, b, i, x, vector_future[11], Y, matrix_future[15],
void_future[16]`) are nulled, so a DUMP / GRAPH.COPY / RDB payload carries no
heap address of this process. A header is a list of fields, each a pointer or
a scalar; `scrub` nulls the pointers. -/

/-- One container header field: `ptr = true` for a pointer field. -/
structure HField where
  ptr : Bool
  val : Nat
deriving DecidableEq

/-- matrix.rs: copy the header, null every pointer field. -/
def scrub (hd : List HField) : List HField :=
  hd.map fun f => if f.ptr then ⟨true, 0⟩ else f

structure Container (α : Type) where
  hdr : List HField
  x : α
  h : α
  p : α
  i : α
  b : α

inductive Tok (α : Type) | bytes (l : List HField) | vec (v : α)

/-- `Encode<19> for Matrix` on main (1d15bf713). -/
def encodeM {M α : Type} (unload : M → Container α) (load : Container α → M) (m : M) :
    List (Tok α) × M :=
  let c := unload m
  ([.bytes (scrub c.hdr), .vec c.x, .vec c.h, .vec c.p, .vec c.i, .vec c.b], load c)

def UnloadLoad {M α : Type} (unload : M → Container α) (load : Container α → M) : Prop :=
  ∀ m, load (unload m) = m

/-- C-side contract the decode relies on (data, not an axiom):
`Matrix::decode` (matrix.rs) re-populates `x,h,p,i,b` from the payload
and nulls `Y`, and `GxB_load_Matrix_from_Container` reads no other pointer
field (the `*_future` arrays are reserved), so the loaded matrix does not
depend on the pointer fields of the header. -/
def PtrBlind {M α : Type} (load : Container α → M) : Prop :=
  ∀ c : Container α, load { c with hdr := scrub c.hdr } = load c

theorem encodeM_spec {M α : Type} (unload : M → Container α) (load : Container α → M)
    (h : UnloadLoad unload load) (m : M) :
    (encodeM unload load m).2 = m ∧ (encodeM unload load m).1.length = 6 := ⟨h m, rfl⟩

theorem scrub_ptr (hd : List HField) : ∀ f ∈ scrub hd, f.ptr = true → f.val = 0 := by
  intro f hf hp
  simp only [scrub, List.mem_map] at hf
  obtain ⟨g, _, rfl⟩ := hf
  by_cases hg : g.ptr = true
  · simp [hg]
  · simp [hg] at hp

/-- Scalar fields (dims, sparsity, flags, ...) are written unchanged. -/
theorem scrub_scalars (hd : List HField) :
    (scrub hd).filter (fun f => !f.ptr) = hd.filter (fun f => !f.ptr) := by
  induction hd with
  | nil => rfl
  | cons f t ih =>
    by_cases hf : f.ptr = true
    · simp [scrub, hf] at ih ⊢; exact ih
    · simp [scrub, hf] at ih ⊢; exact ih

theorem scrub_length (hd : List HField) : (scrub hd).length = hd.length := by simp [scrub]

/-- **#3097.** Whatever the matrix, every pointer field of the header written
into the payload is null: no heap address leaves the process. -/
theorem encodeM_no_heap_addresses {M α : Type} (unload : M → Container α)
    (load : Container α → M) (m : M) :
    ∀ hd, Tok.bytes hd ∈ (encodeM unload load m).1 → ∀ f ∈ hd, f.ptr = true → f.val = 0 := by
  intro hd hmem
  simp only [encodeM, List.mem_cons, Tok.bytes.injEq, reduceCtorEq, List.mem_nil_iff,
    or_false] at hmem
  subst hmem; exact scrub_ptr _

/-- A decoder that reads the six tokens back in order recovers the container. -/
def decodeC {α : Type} : List (Tok α) → Option (Container α)
  | [.bytes hd, .vec x, .vec h, .vec p, .vec i, .vec b] => some ⟨hd, x, h, p, i, b⟩
  | _ => none

/-- The round trip still holds with the scrubbed header, given `PtrBlind`. -/
theorem decodeC_encodeM {M α : Type} (unload : M → Container α) (load : Container α → M)
    (h : UnloadLoad unload load) (hb : PtrBlind load) (m : M) :
    (decodeC (encodeM unload load m).1).map load = some m := by
  have := hb (unload m)
  simp only [encodeM, decodeC, Option.map_some]
  rw [this, h m]

/-! ## `Vector` handle and `Iter::new` -/

structure VecH where
  v : Nat

-- RUST graph/src/graph/graphblas/vector.rs `<Vector<bool> as From<GrB_Vector>>::from` [PROVEN] GBWGlue.vecFrom: ptr_vecFrom
-- RUST graph/src/graph/graphblas/vector.rs `<Vector<u64> as From<GrB_Vector>>::from` [PROVEN] GBWGlue.vecFrom: ptr_vecFrom
def vecFrom (h : Nat) : VecH := ⟨h⟩
-- RUST graph/src/graph/graphblas/vector.rs `Vector<bool>::ptr` [PROVEN] GBWGlue.VecH.ptr: ptr_vecFrom
def VecH.ptr (x : VecH) : Nat := x.v
theorem ptr_vecFrom (h : Nat) : (vecFrom h).ptr = h := rfl

-- RUST graph/src/graph/graphblas/vector.rs `Iter::new` [PROVEN] GBWGlue.vIterNew: vIterNew_depleted; UAF bug_vector_iter_outlives_vector
/-- `Iter::new` (vector.rs): attach, `GxB_Vector_Iterator_seek(0)`;
`depleted` iff the seek reported `GxB_EXHAUSTED`, which per the GraphBLAS
spec happens iff the vector has no entry at position ≥ 0, i.e. is empty. -/
def vIterNew (entries : List Nat) (seekExhausted : Bool) : List Nat × Bool := (entries, seekExhausted)

theorem vIterNew_depleted (entries : List Nat) (seekExhausted : Bool)
    (spec : seekExhausted = true ↔ entries = []) :
    (vIterNew entries seekExhausted).2 = true ↔ entries = [] := spec

end GBWGlue
