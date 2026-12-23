import SearchConcurrency.Pool
import SearchConcurrency.Tickets
import SearchConcurrency.Search
import SearchConcurrency.Exec
import SearchConcurrency.Locks
/-!
# What mutation testing found unpinned

Each theorem here states behaviour of the Rust that the other theorems of the project leave open.
-/
namespace SC.Pinned

/-! ## Queue admission -/

/-- Below the limit, a compare-and-swap that sees the expected value admits the query. -/
theorem acquire_admits (max n : Nat) (rest : List Nat) (h : n < max) :
    Pool.acquireLoop max n (n :: rest) = .ok (n + 1) := by
  simp [Pool.acquireLoop, h]

/-- A compare-and-swap that sees another value retries from that value. -/
theorem acquire_retries (max n c : Nat) (rest : List Nat) (h : n < max) (hc : c ≠ n) :
    Pool.acquireLoop max n (c :: rest) = Pool.acquireLoop max c rest := by
  conv => lhs; unfold Pool.acquireLoop
  simp [h, hc]

/-! ## Index population workers -/
section
open SC.Tickets

/-- A worker that finds its ticket stale, or superseded, releases it and stops. -/
theorem batch_retires (nb : Nat) (s : PState) (i : Nat) (w : Worker) (hw : s.workers[i]? = some w)
    (ha : w.alive = true) (h : w.gen ≠ s.slots.gen ∨ pendingFor s.slots w.gen > 1) :
    (batch nb s i).workers[i]? = some { w with alive := false } ∧
    (batch nb s i).slots = dec s.slots w.gen ∧ (batch nb s i).docs = s.docs := by
  have hi : i < s.workers.length := (List.getElem?_eq_some_iff.mp hw).1
  unfold batch
  rw [hw]
  by_cases hg : w.gen ≠ s.slots.gen
  · simp [ha, hg, hi]
  · have hp : pendingFor s.slots w.gen > 1 := h.resolve_left hg
    simp [ha, hg, hp, hi]

/-- The worker that writes the last batch releases its ticket and stops. -/
theorem batch_last_retires (nb : Nat) (s : PState) (i : Nat) (w : Worker)
    (hw : s.workers[i]? = some w) (ha : w.alive = true) (hg : w.gen = s.slots.gen)
    (hp : ¬ pendingFor s.slots w.gen > 1) (hl : w.cursor + 1 ≥ nb) :
    (batch nb s i).workers[i]? = some { w with alive := false } ∧
    (batch nb s i).slots = dec s.slots w.gen := by
  have hi : i < s.workers.length := (List.getElem?_eq_some_iff.mp hw).1
  unfold batch
  rw [hw]
  rw [hg] at hp
  simp [ha, hg, hp, hl, hi]

end

/-! ## Vector `k` and the `phonetic` option -/
section
open SC.Search

/-- A `k` is accepted exactly when it is a positive integer, and is used as given. -/
theorem evalK_ok_iff (v : OptVal) (k : Nat) :
    evalK v = .ok k ↔ ∃ n : Int, v = .int n ∧ 0 < n ∧ n.toNat = k := by
  cases v <;> simp [evalK]
  split <;> simp_all <;> omega

/-- `phonetic` accepts `dm:en` in any letter case and refuses every other algorithm. -/
theorem phonetic_strings (s : String) :
    (s.toLower = "dm:en" → parsePhonetic (some (.str s)) = .ok (some "dm:en")) ∧
    (s.toLower ≠ "dm:en" → parsePhonetic (some (.str s)) = .error "Unsupported phonetic algorithm") := by
  constructor <;> intro h <;> simp [parsePhonetic, h]

end

/-! ## Profile output -/

/-- A profile line shows the records produced first, then the time. -/
theorem profileLine_counts :
    Exec.profileLine (fun t => toString t) (fun _ => some (7, 3)) ⟨0, 1, "Scan"⟩
      = "    Scan | Records produced: 7, Execution time: 3 ms" := by decide

/-! ## Write-loop hand-off -/

/-- With two producers, at most one thread is ever inside the drain loop: the `write_loop` flag
keeps the other out. -/
theorem at_most_one_drainer :
    (Locks.explore 20 [Locks.drainInit 2]).all (fun s =>
      decide ((s.pcs.filter (fun p => decide (p = .loop) || decide (p = .empty))).length ≤ 1))
      = true := by decide +kernel

end SC.Pinned
