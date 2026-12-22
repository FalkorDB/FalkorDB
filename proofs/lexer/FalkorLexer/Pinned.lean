import FalkorLexer
import FalkorLexerExtra
/-!
# What mutation testing found unpinned

Where a string literal ends, which characters are digits, and the depth limit of an update
target.
-/
namespace FalkorLexer.Pinned
open FalkorLexer

/-- A body with no quote and no backslash ends at the first closing quote, and its length is
the body's byte length. -/
theorem strScan_plain (q : Char) (t : List Char) : ∀ body : List Char,
    (∀ c ∈ body, c ≠ q ∧ c ≠ '\\') → q ≠ '\\' → strScan q (body ++ q :: t) = some (bytes body)
  | [], _, hq => by rw [List.nil_append, strScan.eq_def]; simp [hq, bytes]
  | c :: body, h, hq => by
    have hc := h c (by simp)
    have ih := strScan_plain q t body (fun d hd => h d (by simp [hd])) hq
    rw [List.cons_append, strScan.eq_def]
    simp [hc.1, hc.2, ih, bytes]

/-- An escaped quote does not end the literal: `a\"b"` has a four-byte body. -/
theorem strScan_escaped_quote : strScan '"' ['a', '\\', '"', 'b', '"'] = some 4 := by decide

/-- `0` followed by `)` is the one-character integer, not a float or an exponent. -/
theorem lone_zero_is_int (alnum : Char → Bool) :
    (lexNum alnum ['0', ')'] '0' 1 1).map (fun s => (s.len, s.isFloat, s.isE))
      = some (1, false, false) := by
  have h : numPrefix ['0', ')'] '0' 1 1 = none := by rfl
  simp [lexNum, h]

/-- Every ASCII digit of each radix is a digit, `0` and the last one included. -/
theorem digits_of_each_radix :
    "0123456789".toList.all isDigit = true ∧
    "0123456789abcdefABCDEF".toList.all (isDigitR 16) = true ∧
    "01234567".toList.all (isDigitR 8) = true ∧ isDigitR 8 '8' = false := by decide +kernel

/-- An update target whose estimate is exactly the limit of 256 is accepted, one over is not. -/
theorem updateTarget_at_limit (t : T) :
    (updateTarget t 256 0).toBool = true ∧ (updateTarget t 257 0).toBool = false := by
  constructor <;> simp [updateTarget, MAX_TREE_DEPTH, lookups, Except.toBool]

end FalkorLexer.Pinned
