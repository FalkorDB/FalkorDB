import FalkorValueOrder.SortCmp
/-!
# `list.dedup` (#4236): `hash_dedup_value` and `dedup_list` (functions/list.rs)

`dedup_list` keeps the first of every run of `Value::eq`-equal elements. Up to
`DEDUP_LINEAR_LIMIT` (16) elements it scans the kept ones; an all-`Int` list goes
through a `HashSet<i64>`; anything else is bucketed by a `RandomState` hash of
`hash_dedup_value` and only the bucket is scanned with `==`.

| here | there (graph/src/runtime/functions/list.rs) |
| --- | --- |
| `dwords`, `fzWord` | `hash_dedup_value`: the words written into the hasher |
| `dedupList`, `linLoop`, `intLoop`, `bucketLoop` | `dedup_list`'s three paths |

The hasher is any function `hf` of the written words (`RandomState::build_hasher`
+ `finish`, one `RandomState` per call). Word widths (`u8`/`u64`/`usize`) are
erased; that can only merge words, never split equal ones. Strings are `Nat`s and
map keys arrive sorted (Model.lean); Path/Rel/temporal arms are not modelled.
-/
namespace ValueOrder.Dedup
open FalkorCore ValueOrder ValueOrder.SC

/-- `(if x == 0.0 { 0 } else x.to_bits())`: both zeros write `0`. -/
def fzWord (bits : F → Nat) (f : F) : Nat :=
  if fpcmp f (.num 0) = some .eq then 0 else bits f

def b64 (f : F) : Nat := (bits64 f).toNat

mutual
-- RUST graph/src/runtime/functions/list.rs `hash_dedup_value` [PROVEN] Dedup.dwords/fzWord: Dedup.dwords_consistent (Value::eq => equal hashed words, every modelled value: Int as f64, signed zeros, nested lists, maps by keys only), Dedup.dedup_pr_cases; Path/Rel/temporal arms not modelled (as Hash::hash)
/-- `hash_dedup_value`: `Int(n)` hashes as `Float(n as f64)`; maps write only their
length and sorted keys; every other variant writes `4` then `Hash for Value`. -/
def dwords : V → List Nat
  | .int i => [0, fzWord b64 (.num (roundF i))]
  | .flt f => [0, fzWord b64 f]
  | .vecf32 xs => [5, xs.length] ++ xs.map (fzWord bits32)
  | .point lat lon => [6, fzWord bits32 lat, fzWord bits32 lon]
  | .list xs => [1, xs.length] ++ dwordsL xs
  | .map ks _ => [3, ks.length] ++ ks
  | .null => 4 :: (hwords .null).map UInt64.toNat
  | .bool b => 4 :: (hwords (.bool b)).map UInt64.toNat
  | .str s => 4 :: (hwords (.str s)).map UInt64.toNat
  | .node n => 4 :: (hwords (.node n)).map UInt64.toNat

def dwordsL : List V → List Nat
  | [] => []
  | x :: xs => dwords x ++ dwordsL xs
end

/-! ## `Value::eq` ⇒ equal `hash_dedup_value` words -/

theorem nkey_inj {a b : F} (h : a.nkey = b.nkey) (hs : a.nkey.isSome) :
    a = b ∨ (fpcmp a (.num 0) = some .eq ∧ fpcmp b (.num 0) = some .eq) := by
  cases a <;> cases b <;> simp [F.nkey] at h hs ⊢
  all_goals first | (subst_vars; simp; done) | (left; omega) | (subst_vars; decide)

/-- `fpcmp`-equal floats (IEEE `==`) write the same word. -/
theorem fzWord_of_eq (bits : F → Nat) {a b : F} (h : fpcmp a b = some .eq) :
    fzWord bits a = fzWord bits b := by
  unfold fpcmp at h
  split at h
  · rename_i x y hx hy
    have hxy : x = y := (Laws.cmp3_eq_iff x y).1 (by simpa using h)
    subst hxy
    rcases nkey_inj (hx.trans hy.symm) (by simp [hx]) with rfl | ⟨h1, h2⟩
    · rfl
    · simp [fzWord, h1, h2]
  · simp at h

theorem fne_false {x y : F} (h : fne x y = false) : fpcmp x y = some .eq := by
  simpa [fne] using h

theorem vec_words {xs ys : List F} (h : cmpVec xs ys = .eq) :
    xs.length = ys.length ∧ ∀ bits, xs.map (fzWord bits) = ys.map (fzWord bits) := by
  unfold cmpVec at h
  have hl : xs.length = ys.length := by
    cases hc : cmpI xs.length ys.length <;> simp only [hc] at h <;> try contradiction
    exact_mod_cast (Laws.cmpI_eq_iff _ _).1 hc
  refine ⟨hl, fun bits => ?_⟩
  have hfd : firstDifference xs ys = .eq := by
    have : cmpI xs.length ys.length = .eq := by simp [cmpI, hl]
    simpa [this] using h
  clear h
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all
  | cons x xs ih =>
    cases ys with
    | nil => simp at hl
    | cons y ys =>
      simp only [firstDifference] at hfd
      by_cases hn : fne x y = true
      · simp only [hn, ite_true] at hfd; split at hfd <;> simp at hfd
      · simp only [Bool.not_eq_true] at hn
        simp only [hn] at hfd
        simp only [List.map_cons, List.cons.injEq]
        exact ⟨fzWord_of_eq bits (fne_false hn), ih (by simpa using hl) hfd⟩

theorem lex_eq_len {c : V → V → Ordering} :
    ∀ {xs ys : List V}, lex c xs ys = .eq → xs.length = ys.length
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [lex] at h
  | _ :: _, [], h => by simp [lex] at h
  | x :: xs, y :: ys, h => by
    simp only [lex] at h
    split at h
    · simp [lex_eq_len h]
    · exact absurd h (by assumption)

theorem lex_words {xs ys : List V}
    (ih : ∀ x ∈ xs, ∀ y ∈ ys, sortCmp x y = .eq → dwords x = dwords y)
    (h : lex sortCmp xs ys = .eq) : dwordsL xs = dwordsL ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [lex, dwordsL]
  | cons x xs ihx =>
    cases ys with
    | nil => simp [lex] at h
    | cons y ys =>
      simp only [lex] at h
      split at h
      · rename_i hxy
        simp only [dwordsL]
        rw [ih x (by simp) y (by simp) hxy,
          ihx (fun a ha b hb => ih a (by simp [ha]) b (by simp [hb])) h]
      · exact absurd h (by assumption)

theorem keysCmp_eq : ∀ {ka kb : List Nat}, ka.length = kb.length → keysCmp ka kb = .eq → ka = kb
  | [], [], _, _ => rfl
  | [], _ :: _, hl, _ => by simp at hl
  | _ :: _, [], hl, _ => by simp at hl
  | a :: as, b :: bs, hl, h => by
    simp only [keysCmp] at h
    by_cases hab : a = b
    · subst hab; simp at h hl; simp [keysCmp_eq hl h]
    · simp only [ne_eq, hab, not_false_eq_true, ite_true] at h
      exact absurd ((Laws.cmpN_eq_iff a b).1 h) hab

theorem orderTag_inj {a b : Tag} (h : orderTag a = orderTag b) : a = b :=
  order_injective a (allTags_complete a) b (allTags_complete b) h

theorem cmpN_eq {a b : Nat} (h : cmpN a b = .eq) : a = b := (Laws.cmpN_eq_iff a b).1 h

/-- **`Value::eq` ⇒ equal `hash_dedup_value` words**, for every value of the modelled
variants (no well-formedness needed): `Int`/`Float` rounding, signed zeros, nested
lists, maps that compare `Equal` at a null or disjoint member. So `dedup_list`'s
bucket of an element holds every kept element `==` to it. -/
theorem dwords_consistent : ∀ (n : Nat) (a b : V), vsize a ≤ n → vsize b ≤ n →
    eqV a b = true → dwords a = dwords b
  | 0, a, _, ha, _, _ => by have := vsize_pos a; omega
  | n + 1, a, b, ha, hb, h => by
    simp only [eqV, decide_eq_true_eq] at h
    cases a <;> cases b
    all_goals first
      | (simp_all [cmpV, cmpN, cmpI, order, V.tag, orderTag, isNull, dwords]; done)
      | skip
    case bool.bool a b =>
      have := (Laws.cmpN_eq_iff _ _).1 (by simpa [cmpV, cmpB] using h)
      cases a <;> cases b <;> simp_all
    case int.int a b =>
      have := (Laws.cmpI_eq_iff _ _).1 (by simpa [cmpV] using h)
      subst this; rfl
    case int.flt i f =>
      simp only [cmpV, cmpF] at h
      split at h <;> simp at h
      rename_i o ho; subst h
      simp only [dwords, fzWord_of_eq b64 ho]
    case flt.int f i =>
      simp only [cmpV, cmpF] at h
      split at h <;> simp at h
      rename_i o ho; subst h
      simp only [dwords, fzWord_of_eq b64 ho]
    case flt.flt f g =>
      simp only [cmpV, cmpF] at h
      split at h <;> simp at h
      rename_i o ho; subst h
      simp only [dwords, fzWord_of_eq b64 ho]
    case str.str a b =>
      have := (Laws.cmpN_eq_iff _ _).1 (by simpa [cmpV] using h)
      subst this; rfl
    case node.node a b =>
      have := (Laws.cmpN_eq_iff _ _).1 (by simpa [cmpV] using h)
      subst this; rfl
    case list.list xs ys =>
      have hl : lex sortCmp xs ys = .eq := by rw [← list_fst_eq_lex]; exact h
      simp only [vsize] at ha hb
      simp only [dwords, lex_eq_len hl]
      rw [lex_words (fun x hx y hy hxy => dwords_consistent n x y
        (by have := vsizeL_mem hx; omega) (by have := vsizeL_mem hy; omega)
        (by simpa [eqV, sortCmp] using hxy)) hl]
    case map.map ka va kb vb =>
      rw [cmpV] at h
      by_cases h1 : ka.length ≠ kb.length
      · rw [ite_eq_left h1] at h
        exact absurd ((Laws.cmpN_eq_iff _ _).1 h) h1
      · rw [ite_eq_right h1] at h
        by_cases h2 : keysCmp ka kb ≠ .eq
        · rw [ite_eq_left h2] at h; exact absurd h h2
        · simp only [ne_eq, Decidable.not_not] at h1 h2
          simp [dwords, keysCmp_eq h1 h2]
    case vecf32.vecf32 xs ys =>
      obtain ⟨hl, hw⟩ := vec_words (by simpa [cmpV] using h)
      simp [dwords, hl, hw]
    case point.point alat alon blat blon =>
      simp only [cmpV, cmpPoint] at h
      split at h
      · rename_i hlon
        split at h
        · rename_i o hlat
          simp at h; subst h
          simp [dwords, fzWord_of_eq bits32 hlat, fzWord_of_eq bits32 hlon]
        · simp at h
      · rename_i o hlon _
        simp at h; subst h; contradiction
      · simp at h

/-! ## `dedup_list` -/

/-- `DEDUP_LINEAR_LIMIT`. -/
def LINEAR_LIMIT : Nat := 16

/-- The `len <= DEDUP_LINEAR_LIMIT` path (`result.contains(value)`, i.e. `kept == value`
for some kept element), which is also the whole of `list.dedup` before #4236. -/
def linLoop : List V → List V → List V
  | [], out => out
  | v :: vs, out => linLoop vs (if out.any (fun s => eqV s v) then out else out ++ [v])

def isIntV : V → Bool
  | .int _ => true
  | _ => false

/-- The all-`Int` path: `seen.insert(n)` on a `HashSet<i64>` (`seen` = kept integers;
the non-`Int` arm is `unreachable!()`, never taken under the `all` guard). -/
def intLoop : List V → List Int → List V → List V
  | [], _, out => out
  | .int n :: vs, seen, out =>
      if n ∈ seen then intLoop vs seen out else intLoop vs (seen ++ [n]) (out ++ [.int n])
  | _ :: vs, seen, out => intLoop vs seen out

/-- The hashed path. The bucket `seen[h]` holds the kept values whose hash is `h`, in
order, so `bucket.contains(&value)` is "some kept `s` with `hf s = hf value` and
`s == value`". `hf` is the `RandomState` hasher fed `hash_dedup_value`'s words. -/
def bucketLoop (hf : List Nat → UInt64) : List V → List V → List V
  | [], out => out
  | v :: vs, out =>
      bucketLoop hf vs
        (if out.any (fun s => hf (dwords s) == hf (dwords v) && eqV s v) then out else out ++ [v])

-- RUST graph/src/runtime/functions/list.rs `dedup_list` [PROVEN] Dedup.dedupList (linLoop/intLoop/bucketLoop, any hasher): Dedup.dedupList_eq_linLoop (= pre-#4236 list.dedup loop), Dedup.dedupList_spec (sublist + pairwise not =)
/-- `dedup_list` (list.rs). -/
def dedupList (hf : List Nat → UInt64) (vs : List V) : List V :=
  if vs.length ≤ LINEAR_LIMIT then linLoop vs []
  else if vs.all isIntV then intLoop vs [] []
  else bucketLoop hf vs []

theorem any_bucket (hf : List Nat → UInt64) (out : List V) (v : V) :
    out.any (fun s => hf (dwords s) == hf (dwords v) && eqV s v) = out.any (fun s => eqV s v) := by
  induction out with
  | nil => rfl
  | cons s out ih =>
    simp only [List.any_cons, ih]
    cases he : eqV s v
    · simp
    · simp [dwords_consistent (vsize s + vsize v) s v (by omega) (by omega) he]

theorem bucketLoop_eq (hf : List Nat → UInt64) :
    ∀ (vs out : List V), bucketLoop hf vs out = linLoop vs out
  | [], _ => rfl
  | v :: vs, out => by
    simp only [bucketLoop, linLoop, any_bucket]
    exact bucketLoop_eq hf vs _

theorem eqV_int (a b : Int) : eqV (.int a) (.int b) = decide (a = b) := by
  simp [eqV, cmpV, Laws.cmpI_eq_iff]

theorem any_int (seen : List Int) (n : Int) :
    (seen.map V.int).any (fun s => eqV s (.int n)) = decide (n ∈ seen) := by
  induction seen with
  | nil => rfl
  | cons m seen ih =>
    simp only [List.map_cons, List.any_cons, ih, eqV_int, List.mem_cons]
    by_cases h : m = n
    · simp [h]
    · have : n ≠ m := fun e => h e.symm
      simp [h, this]

theorem intLoop_eq : ∀ (vs : List V) (seen : List Int), vs.all isIntV = true →
    intLoop vs seen (seen.map V.int) = linLoop vs (seen.map V.int)
  | [], _, _ => rfl
  | .int n :: vs, seen, h => by
    simp only [List.all_cons, isIntV, Bool.true_and] at h
    simp only [intLoop, linLoop, any_int]
    by_cases hn : n ∈ seen
    · simp only [hn, ite_true, decide_true]; exact intLoop_eq vs seen h
    · simp only [hn, ite_false, decide_false]
      have := intLoop_eq vs (seen ++ [n]) h
      simpa using this
  | .null :: _, _, h | .bool _ :: _, _, h | .flt _ :: _, _, h | .str _ :: _, _, h
  | .list _ :: _, _, h | .map _ _ :: _, _, h | .node _ :: _, _, h | .vecf32 _ :: _, _, h
  | .point _ _ :: _, _, h => by simp [isIntV] at h

/-- **`dedup_list` returns exactly what the linear `list.dedup` loop before #4236
returned**, on every path and for every hasher. -/
theorem dedupList_eq_linLoop (hf : List Nat → UInt64) (vs : List V) :
    dedupList hf vs = linLoop vs [] := by
  unfold dedupList
  split
  · rfl
  · split
    · rename_i h; exact intLoop_eq vs [] h
    · exact bucketLoop_eq hf vs []

theorem linLoop_sublist : ∀ (vs out : List V), ∃ ks, linLoop vs out = out ++ ks ∧ ks.Sublist vs
  | [], out => ⟨[], by simp [linLoop], List.Sublist.slnil⟩
  | v :: vs, out => by
    simp only [linLoop]
    split
    · obtain ⟨ks, h1, h2⟩ := linLoop_sublist vs out; exact ⟨ks, h1, h2.cons v⟩
    · obtain ⟨ks, h1, h2⟩ := linLoop_sublist vs (out ++ [v])
      exact ⟨v :: ks, by simp [h1], h2.cons_cons v⟩

theorem linLoop_pairwise : ∀ (vs out : List V), out.Pairwise (fun a b => eqV a b = false) →
    (linLoop vs out).Pairwise (fun a b => eqV a b = false)
  | [], _, h => by simpa [linLoop] using h
  | v :: vs, out, h => by
    simp only [linLoop]
    split
    · exact linLoop_pairwise vs out h
    · rename_i hn
      apply linLoop_pairwise
      rw [List.pairwise_append]
      refine ⟨h, by simp, ?_⟩
      intro a ha b hb
      simp at hb; subst hb
      simp only [List.any_eq_true, not_exists, not_and] at hn
      simpa using hn a ha

/-- **`list.dedup` spec on the new code**: the result is a subsequence of the input in
which no earlier element is `==` to a later one, whatever the hasher. -/
theorem dedupList_spec (hf : List Nat → UInt64) (vs : List V) :
    (dedupList hf vs).Sublist vs ∧ (dedupList hf vs).Pairwise (fun a b => eqV a b = false) := by
  rw [dedupList_eq_linLoop]
  obtain ⟨ks, h1, h2⟩ := linLoop_sublist vs []
  exact ⟨by simpa [h1] using h2, linLoop_pairwise vs [] (by simp)⟩

/-- The PR's own test inputs: `2^53` and `2^53.0` are `==` (one bucket, the second is
dropped) while `2^53+1` is kept; maps `{a:null,b:1}`, `{a:0,b:2}` are `==`; `-0.0` and
`0` share a word; the two NaNs are never `==`. -/
theorem dedup_pr_cases :
    eqV (.int P53) (.flt (.num P53)) = true ∧ eqV (.int P53) (.int (P53 + 1)) = false ∧
    eqV (.map [0, 1] [.null, .int 1]) (.map [0, 1] [.int 0, .int 2]) = true ∧
    dwords (.flt .negZero) = dwords (.int 0) ∧
    eqV (.flt F.qnan) (.flt F.qnan) = false := by decide

end ValueOrder.Dedup
