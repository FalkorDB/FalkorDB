import VectorIndex.Statements

/-!
# The attribute store's batch read of vectors (#4376)

`AttributeStore::get_vector_attrs_by_idx_batch_into` (`graph/src/graph/attribute_store.rs`)
reads one vecf32 attribute for a batch of ids at one version. What it returns is modelled here
over `look`, the value an id holds out of line for that attribute at that version
(`self.data.get(id)?.heap_value(attr_idx)`). `SpanRef::heap_value` is proved against the store's
model in `proofs/pending_commit` (`Content.spanHeap_eq`). That the read borrows the version's own
allocation, with no copy and no count change (#4030's Constraint 1), is about memory, outside the
model: the Rust tests check it.

`prefetch_lines` (`graph/src/graph/prefetch.rs`) asks for the cache lines a byte range touches:
which lines it asks for is modelled here. A hint changes nothing a program observes.

| here | there |
| --- | --- |
| `Held` | what `heap_value` gives for one id: `Value::VecF32` with its floats, or another out-of-line value |
| `look id` | `self.data.get(id)?.heap_value(attr_idx)` |
| `readOne` | the read's match on one id: the vector if its length is `dimension` |
| `batchRead` | `get_vector_attrs_by_idx_batch_into`, which appends to `out` |
| `prefetchedRead` | `get_vector_attrs_prefetched_into`: the same answers (`prefetchedRead_eq_batchRead`) |
| `linesFrom`, `prefetchLines` | `prefetch_lines`' loop, over addresses that do not wrap |
-/

namespace VectorIndex.AttributeBatchRead

open VectorIndex4030 (Options Val valid)

/-- What `SpanRef::heap_value` gives for one id: a vecf32 with its floats, or another
    out-of-line value (a string, a list, a map...). -/
inductive Held where
  | vecf32 (xs : Array Float)
  | other

/-- The value the statements' `prop` sees for what an id holds. -/
def Held.toVal : Held → Val
  | .vecf32 xs => .vecf32 xs
  | .other => .other

/-- The read's answer for one id: its vector, if it holds a vecf32 of `dimension` floats. -/
def readOne (dimension : Nat) : Option Held → Option (Array Float)
  | some (.vecf32 xs) => if xs.size = dimension then some xs else none
  | _ => none

-- RUST graph/src/graph/attribute_store.rs `AttributeStore::get_vector_attrs_by_idx_batch_into` [PROVEN] AttributeBatchRead.batchRead over look = data.get(id)?.heap_value(attr_idx) (SpanRef::heap_value: pending_commit Content.spanHeap_eq): batchRead_length, batchRead_getElem (one answer per id, in order, after out), readOne_sound (only a vecf32 of the dimension asked), readOne_valid (every valid vector of #4030's Statements is read); borrowing (Constraint 1) tested by a_vector_batch_read_borrows_the_versions_own_allocation
/-- `get_vector_attrs_by_idx_batch_into`: one answer per id, in order, appended to `out`. -/
def batchRead (look : Nat → Option Held) (dimension : Nat) (ids : List Nat)
    (out : List (Option (Array Float))) : List (Option (Array Float)) :=
  out ++ ids.map fun id => readOne dimension (look id)

theorem batchRead_length (look : Nat → Option Held) (dimension : Nat) (ids : List Nat)
    (out : List (Option (Array Float))) :
    (batchRead look dimension ids out).length = out.length + ids.length := by
  simp [batchRead]

/-- The answer for the `i`-th id is `readOne` of what that id holds, after `out`. -/
theorem batchRead_getElem (look : Nat → Option Held) (dimension : Nat) (ids : List Nat)
    (out : List (Option (Array Float))) (i : Nat) (h : i < ids.length) :
    (batchRead look dimension ids out)[out.length + i]? = some (readOne dimension (look ids[i])) := by
  simp [batchRead, h]

/-- Sound: an answer is the vecf32 the id holds, and it has the length asked for. -/
theorem readOne_sound (dimension : Nat) (e : Option Held) (xs : Array Float)
    (h : readOne dimension e = some xs) : e = some (.vecf32 xs) ∧ xs.size = dimension := by
  match e, h with
  | some (.vecf32 ys), h =>
    simp only [readOne] at h
    split at h
    · cases h; exact ⟨rfl, by assumption⟩
    · cases h
  | some .other, h => simp [readOne] at h
  | none, h => simp [readOne] at h

/-- Complete for the index: an id whose value is a valid vector for an index with options `o`
    (#4030's `valid`) is read, with that vector, at the index's dimension. -/
theorem readOne_valid (o : Options) (e : Option Held) (xs : Array Float)
    (h : valid o (e.map Held.toVal) = some xs) : readOne o.dim e = some xs := by
  match e, h with
  | some (.vecf32 ys), h =>
    simp only [Option.map, Held.toVal, valid] at h
    split at h
    · rename_i hv; cases h; simp [readOne, hv.2.1]
    · cases h
  | some .other, h => simp [Option.map, Held.toVal, valid] at h
  | none, h => simp [Option.map, valid] at h

/-! ## The prefetching read

`get_vector_attrs_prefetched_into` reads the same values in batches of `PREFETCH_BATCH` (32) ids,
stage by stage for hints, appends each id's vecf32 whatever its length, and checks the lengths
last, over the answers it appended. Its hints are outside the model; its answers are
`batchRead`'s. -/

/-- The ids in batches of 32: `ids.chunks(PREFETCH_BATCH)`. -/
def batches : List Nat → List (List Nat)
  | [] => []
  | x :: xs => (x :: xs).take 32 :: batches ((x :: xs).drop 32)
termination_by l => l.length
decreasing_by simp; omega

theorem batches_flatten (ids : List Nat) : (batches ids).flatten = ids := by
  induction ids using batches.induct with
  | case1 => simp [batches]
  | case2 x xs ih => rw [batches, List.flatten_cons, ih, List.take_append_drop]

/-- What a batch appends for one id, before the length check: `Some(Value::VecF32(vector))`. -/
def stagedOne : Option Held → Option (Array Float)
  | some (.vecf32 xs) => some xs
  | _ => none

/-- The check run last over each appended answer: `answer.filter(|v| v.len() == dimension)`. -/
def keepLength (dimension : Nat) (a : Option (Array Float)) : Option (Array Float) :=
  a.filter fun xs => xs.size == dimension

-- RUST graph/src/graph/attribute_store.rs `AttributeStore::get_vector_attrs_prefetched_into` [CONDITIONAL] AttributeBatchRead.prefetchedRead, given that prefetch_blocks_and_slots and the entries stage find what data.get(id)?.heap_value(attr_idx) finds (not proved; tested by a_prefetched_read_agrees_with_the_unprefetched_one): prefetchedRead_eq_batchRead (the same answers as get_vector_attrs_by_idx_batch_into, so batchRead_length, batchRead_getElem, readOne_sound, readOne_valid hold for it); the hints and borrowing tested by a_prefetched_read_agrees_with_the_unprefetched_one and a_prefetched_read_asks_for_its_lines_in_stages
/-- `get_vector_attrs_prefetched_into`: each batch's values appended to `out`, then the length check
    over the answers past `first_answer`. -/
def prefetchedRead (look : Nat → Option Held) (dimension : Nat) (ids : List Nat)
    (out : List (Option (Array Float))) : List (Option (Array Float)) :=
  let firstAnswer := out.length
  let staged := (batches ids).foldl (fun acc batch => acc ++ batch.map fun id => stagedOne (look id)) out
  staged.take firstAnswer ++ (staged.drop firstAnswer).map (keepLength dimension)

theorem keepLength_stagedOne (dimension : Nat) (e : Option Held) :
    keepLength dimension (stagedOne e) = readOne dimension e := by
  match e with
  | some (.vecf32 xs) =>
    by_cases h : xs.size = dimension <;> simp [keepLength, stagedOne, readOne, Option.filter, h]
  | some .other => rfl
  | none => rfl

theorem foldl_append_map (f : Nat → Option (Array Float)) (bs : List (List Nat))
    (acc : List (Option (Array Float))) :
    bs.foldl (fun acc batch => acc ++ batch.map f) acc = acc ++ bs.flatten.map f := by
  induction bs generalizing acc with
  | nil => simp
  | cons b bs ih => simp [ih, List.append_assoc]

/-- The prefetching read answers exactly as `get_vector_attrs_by_idx_batch_into` does. -/
theorem prefetchedRead_eq_batchRead (look : Nat → Option Held) (dimension : Nat) (ids : List Nat)
    (out : List (Option (Array Float))) :
    prefetchedRead look dimension ids out = batchRead look dimension ids out := by
  simp only [prefetchedRead, batchRead, foldl_append_map, batches_flatten, List.take_left',
    List.drop_left', List.map_map]
  congr 1
  apply List.map_congr_left
  intro id _
  exact keepLength_stagedOne dimension (look id)

/-! ## Which lines `prefetch_lines` asks for -/

/-- `prefetch_lines`' loop: a hint at `line`, then the next line, while below `stop`. -/
def linesFrom (line stop : Nat) : List Nat :=
  if line < stop then line :: linesFrom (line + 64) stop else []
termination_by stop - line

-- RUST graph/src/graph/prefetch.rs `prefetch_lines` [CONDITIONAL] AttributeBatchRead.prefetchLines: prefetchLines_covers (every byte of the range is in a line asked for), prefetchLines_touch (every line asked for holds a byte of it), prefetchLines_sorted (each line once, ascending), prefetchLines_empty; hypothesis on its callers (attribute_store.rs): start + bytes does not wrap the address space, as each passes a struct, a slice, or at most 64 KiB of floats from a heap pointer (the Rust loop compares wrapped pointers)
/-- `prefetch_lines(start, bytes, _)`: nothing for 0 bytes, else the loop from the line that
    holds `start` to the end of the range. -/
def prefetchLines (start bytes : Nat) : List Nat :=
  if bytes = 0 then [] else linesFrom (start - start % 64) (start + bytes)

theorem mem_linesFrom (line stop l : Nat) :
    l ∈ linesFrom line stop ↔ line ≤ l ∧ l < stop ∧ (l - line) % 64 = 0 := by
  induction line using linesFrom.induct (stop := stop) with
  | case1 line h ih =>
    rw [linesFrom]; simp only [h, ↓reduceIte, List.mem_cons, ih]
    constructor
    · intro hl
      rcases hl with rfl | ⟨h1, h2, h3⟩
      · omega
      · omega
    · intro ⟨h1, h2, h3⟩
      by_cases e : l = line
      · exact Or.inl e
      · exact Or.inr (by omega)
  | case2 line h =>
    rw [linesFrom]; simp only [h, ↓reduceIte, List.not_mem_nil, false_iff]
    omega

theorem linesFrom_sorted (line stop : Nat) : (linesFrom line stop).Pairwise (· < ·) := by
  induction line using linesFrom.induct (stop := stop) with
  | case1 line h ih =>
    rw [linesFrom]; simp only [h, ↓reduceIte, List.pairwise_cons]
    refine ⟨fun l hl => ?_, ih⟩
    have := (mem_linesFrom _ _ _).1 hl
    omega
  | case2 line h =>
    rw [linesFrom]; simp only [h, ↓reduceIte, List.Pairwise.nil]

theorem prefetchLines_empty (start : Nat) : prefetchLines start 0 = [] := by
  simp [prefetchLines]

/-- Every byte of the range lies in a line asked for. -/
theorem prefetchLines_covers (start bytes b : Nat) (hb : 0 < bytes) (h1 : start ≤ b)
    (h2 : b < start + bytes) : ∃ l ∈ prefetchLines start bytes, l ≤ b ∧ b < l + 64 := by
  refine ⟨b - b % 64, ?_, by omega, by omega⟩
  rw [prefetchLines]; simp only [show bytes ≠ 0 by omega, ↓reduceIte, mem_linesFrom]
  omega

/-- Every line asked for starts on a line and holds a byte of the range. -/
theorem prefetchLines_touch (start bytes l : Nat) (h : l ∈ prefetchLines start bytes) :
    l % 64 = 0 ∧ l < start + bytes ∧ start < l + 64 := by
  unfold prefetchLines at h
  split at h
  · simp at h
  · have := (mem_linesFrom _ _ _).1 h
    omega

/-- Each line is asked for once, in ascending order. -/
theorem prefetchLines_sorted (start bytes : Nat) :
    (prefetchLines start bytes).Pairwise (· < ·) := by
  unfold prefetchLines
  split
  · exact List.Pairwise.nil
  · exact linesFrom_sorted _ _

/-! ## Hints: no Lean of their own

A hint changes nothing a program observes but timing, so these have no result to model. The Rust
tests check that they change nothing and ask for the lines the batch read reads. -/

-- RUST graph/src/graph/prefetch.rs `prefetch_line` [NOT COVERED] one prefetch instruction (prfm, prefetcht0/1), a hint with no result; tested through prefetch_lines_asks_for_every_line_its_range_touches
-- RUST graph/src/graph/attribute_store.rs `AttributeStore::prefetch_blocks_and_slots` [NOT COVERED] hints only; its result is each id's block and slot, read as DataBlock::get reads them (prefetchedRead models the read over that); tested through get_vector_attrs_prefetched_into by a_prefetched_read_asks_for_its_lines_in_stages

end VectorIndex.AttributeBatchRead
