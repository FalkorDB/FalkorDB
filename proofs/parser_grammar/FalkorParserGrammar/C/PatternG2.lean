/-
# `oC_Pattern` (Cypher.g4:214-231) and soundness of `parse_pattern`
-/
import FalkorParserGrammar.C.PatternG

namespace FalkorParserGrammar.C

/-- Extensions specific to the pattern *graph* (as opposed to its syntax). -/
structure GExt where
  /-- A repeated relationship variable inside one pattern is silently dropped instead of
  rejected. It was the case for MERGE, and for CREATE in a named path, until #3289
  (`add_pattern_relationship`, cypher.rs, rejects it in every clause): no extension is left,
  so `GExt.rust = GExt.g4`. -/
  dupDrop : Bool

def GExt.g4 : GExt := ⟨false⟩
def GExt.rust : GExt := ⟨false⟩

/-- Adding a relationship: fresh, or (with `dupDrop`) silently skipped. -/
def RelOk (y : GExt) (g : QG Alias) (r : QRel Alias) : Prop := (g.addRel r).1 = true ∨ y.dupDrop = true

/-- `( SP? oC_PatternElementChain )*` of an anonymous path. -/
inductive GChainA (o : Oracle) (x : Ext) (y : GExt) (cl : CK) :
    QNode Alias → QG Alias × List Alias → PS → QG Alias × List Alias → PS → Prop
  | nil {left gs s} : GChainA o x y cl left gs s gs s
  | cons {left gs s rr s1 out s'} : GRel o x left s rr s1 → RelOk y gs.1 rr.1 →
      GChainA o x y cl rr.2 (addPatNode cl ((gs.1.addRel rr.1).2, gs.2) rr.2) s1 out s' →
      GChainA o x y cl left gs s out s'

/-- The same for a named path `p = ...`: the path's variables are collected
and the path is added at the end. -/
inductive GChainN (o : Oracle) (x : Ext) (y : GExt) (cl : CK) (p : Nat) :
    QNode Alias → List Alias → QG Alias × List Alias → PS → QG Alias × List Alias → PS → Prop
  | nil {left vars gs s} : GChainN o x y cl p left vars gs s ((gs.1.addPath ⟨.named p, vars⟩).2, gs.2) s
  | cons {left vars gs s rr s1 out s'} : GRel o x left s rr s1 → RelOk y gs.1 rr.1 →
      GChainN o x y cl p rr.2 (vars ++ [rr.1.alias, rr.2.alias])
        (addPatNode cl ((gs.1.addRel rr.1).2, gs.2) rr.2) s1 out s' →
      GChainN o x y cl p left vars gs s out s'

-- RUST graph/src/parser/cypher.rs `Parser::add_pattern_relationship` [PROVEN] C.PatternG2 relOk_of (chainA_sound/chainN_sound/aspLoop_sound: a repeated alias fails, so every accepted relationship is fresh, in every clause; #3289), PatternBugs create_named_path_dup_rel_rejected, merge_dup_rel_rejected; C.ExprC2 pcChain (the pattern-comprehension caller keeps the first repeat as the `repeated` flag) with PatComp GPcChain, ClauseBugs pattern_comprehension_repeated_rel_refused
theorem relOk_of {y : GExt} {g : QG Alias} {r : QRel Alias}
    (h : ¬((!(g.addRel r).1) = true)) : RelOk y g r := by
  unfold RelOk
  cases e : (g.addRel r).1
  · simp [e] at h
  · exact .inl rfl

theorem chainA_sound (o : Oracle) (F : Nat) (cl : CK) : ∀ (n : Nat) left gs (s : PS) out s',
    chainA o F cl n left gs s = .ok out s' → GChainA o Ext.rust GExt.rust cl left gs s out s'
  | 0, _, _, _, _, _, h => by simp [chainA] at h
  | n + 1, left, gs, s, out, s', h => by
    unfold chainA at h
    peel h => c s1 h1
    obtain ⟨hc0, hs⟩ := peek_ok h1; subst hc0; subst s1
    split at h
    · peel h => rr s2 h2
      split at h
      · simp at h
      · rename_i hd
        exact .cons (relP_sound o F cl left _ _ _ h2) (relOk_of hd)
          (chainA_sound o F cl n _ _ _ _ _ h)
    · obtain ⟨rfl, rfl⟩ := pure_ok h; exact .nil

theorem chainN_sound (o : Oracle) (F : Nat) (cl : CK) (p : Nat) :
    ∀ (n : Nat) left vars gs (s : PS) out s',
    chainN o F cl p n left vars gs s = .ok out s' → GChainN o Ext.rust GExt.rust cl p left vars gs s out s'
  | 0, _, _, _, _, _, _, h => by simp [chainN] at h
  | n + 1, left, vars, gs, s, out, s', h => by
    unfold chainN at h
    peel h => c s1 h1
    obtain ⟨hc0, hs⟩ := peek_ok h1; subst hc0; subst s1
    split at h
    · peel h => rr s2 h2
      split at h
      · simp at h
      · rename_i hd
        exact .cons (relP_sound o F cl left _ _ _ h2) (relOk_of hd)
          (chainN_sound o F cl p n _ _ _ _ _ _ h)
    · obtain ⟨rfl, rfl⟩ := pure_ok h; exact .nil

/-- The allShortestPaths relationship loop (extension `asp`). -/
inductive GAsp (o : Oracle) (x : Ext) (y : GExt) (cl : CK) (la : Alias) :
    QNode Alias → Bool → List Alias → QG Alias × List Alias → PS →
      Bool × List Alias × (QG Alias × List Alias) → PS → Prop
  | nil {prev found vars gs s} : GAsp o x y cl la prev found vars gs s (found, vars, gs) s
  | varLen {prev found vars gs s rr s1 out s'} : GRel o x prev s rr s1 →
      (rr.1.minH.isSome || rr.1.maxH.isSome) = true → found = false →
      minTooBig rr.1 = false →
      RelOk y gs.1 (aspRel rr.1 la (decide (s.cur = .lt))) →
      GAsp o x y cl la rr.2 true (vars ++ [(aspRel rr.1 la (decide (s.cur = .lt))).alias, rr.2.alias])
        (addPatNode cl ((gs.1.addRel (aspRel rr.1 la (decide (s.cur = .lt)))).2, gs.2) rr.2) s1 out s' →
      GAsp o x y cl la prev found vars gs s out s'
  | fixed {prev found vars gs s rr s1 out s'} : GRel o x prev s rr s1 →
      (rr.1.minH.isSome || rr.1.maxH.isSome) = false → RelOk y gs.1 rr.1 →
      GAsp o x y cl la rr.2 found (vars ++ [rr.1.alias, rr.2.alias])
        (addPatNode cl ((gs.1.addRel rr.1).2, gs.2) rr.2) s1 out s' →
      GAsp o x y cl la prev found vars gs s out s'

theorem aspLoop_sound (o : Oracle) (F : Nat) (cl : CK) (la : Alias) :
    ∀ (n : Nat) prev found vars gs (s : PS) out s',
    aspLoop o F cl la n prev found vars gs s = .ok out s' →
      GAsp o Ext.rust GExt.rust cl la prev found vars gs s out s'
  | 0, _, _, _, _, _, _, _, h => by simp [aspLoop] at h
  | n + 1, prev, found, vars, gs, s, out, s', h => by
    unfold aspLoop at h
    peel h => c s1 h1
    obtain ⟨hc0, hs⟩ := peek_ok h1; subst hc0; subst s1
    split at h
    · peel h => rr s2 h2
      have gr := relP_sound o F cl prev _ _ _ h2
      split at h
      · rename_i hv
        split at h
        · simp at h
        · rename_i hf
          split at h
          · simp at h
          · rename_i hm
            split at h
            · simp at h
            · exact .varLen gr hv (by simpa using hf) (by simpa using hm) (relOk_of ‹_›)
                (aspLoop_sound o F cl la n _ _ _ _ _ _ _ h)
      · rename_i hv
        split at h
        · simp at h
        · exact .fixed gr (by simpa using hv) (relOk_of ‹_›) (aspLoop_sound o F cl la n _ _ _ _ _ _ _ h)
    · obtain ⟨rfl, rfl⟩ := pure_ok h; exact .nil

/-- One `oC_PatternPart` (Cypher.g4:217-228), with how the Rust loop goes on. -/
inductive GPart (o : Oracle) (x : Ext) (y : GExt) (cl : CK) :
    QG Alias × List Alias → PS → PEnd × (QG Alias × List Alias) → PS → Prop
  | anon {gs s left s1 out s'} : GNode o s left s1 →
      GChainA o x y cl left (addPatNode cl gs left) s1 out s' → GPart o x y cl gs s (.sep, out) s'
  | named {gs s p left s1 out s'} : identAt s = some p → s.adv.cur = .eq →
      GNode o s.adv.adv left s1 →
      GChainN o x y cl p left [left.alias] (addPatNode cl gs left) s1 out s' →
      GPart o x y cl gs s (.sep, out) s'
  | asp {gs s p left s1 res s2 e} : x.asp = true → identAt s = some p → s.adv.cur = .eq →
      identOf s.adv.adv.cur = some nmAllShortest → s.adv.adv.adv.cur = .lparen →
      GNode o s.adv.adv.adv.adv left s1 → (s1.cur = .dash ∨ s1.cur = .lt) →
      GAsp o x y cl left.alias left false [left.alias] (addPatNode cl gs left) s1 res s2 →
      res.1 = true → s2.cur = .rparen →
      (e = PEnd.cont ∧ s2.adv.cur = .comma ∨ e = .stop) →
      GPart o x y cl gs s (e, ((res.2.2.1.addPath ⟨.named p, res.2.1⟩).2, res.2.2.2))
        (if e = .cont then s2.adv.adv else s2.adv)

theorem partP_sound (o : Oracle) (F : Nat) (cl : CK) (gs : QG Alias × List Alias) (s : PS) r s'
    (h : partP o F cl gs s = .ok r s') : GPart o Ext.rust GExt.rust cl gs s r s' := by
  unfold partP at h
  peel h => a s1 h1
  rcases tryIdent_ok h1 with ⟨p, rfl, hp, rfl⟩ | ⟨rfl, hp, rfl⟩
  · dsimp only at h
    peel h => u s2 h2
    obtain ⟨he, rfl⟩ := tok_ok h2
    peel h => c s3 h3
    obtain ⟨hc0, hs⟩ := peek_ok h3; subst hc0; subst s3
    split at h
    · simp at h
    · split at h
      · rename_i _ hasp
        unfold aspPart at h
        peel h => u s4 h4
        have := next_ok h4; subst this
        peel h => u s5 h5
        obtain ⟨hl, rfl⟩ := tok_ok h5
        peel h => left s6 h6
        peel h => c s7 h7
        obtain ⟨hc0, hs⟩ := peek_ok h7; subst hc0; subst s7
        split at h
        · simp at h
        · rename_i hdash
          peel h => res s8 h8
          split at h
          · simp at h
          · rename_i hres
            peel h => u s9 h9
            obtain ⟨hr, rfl⟩ := tok_ok h9
            peel h => c s10 h10
            obtain ⟨hc0, hs⟩ := peek_ok h10; subst hc0; subst s10
            have ga := aspLoop_sound o F cl left.alias F left false [left.alias] _ _ _ _ h8
            have gn := nodeP_sound o F _ _ _ h6
            have hd : s6.cur = .dash ∨ s6.cur = .lt := by revert hdash; cases s6.cur <;> simp
            have hres' : res.1 = true := by simpa using hres
            split at h
            · rename_i hcm
              peel h => u s11 h11
              have := next_ok h11; subst this
              obtain ⟨rfl, rfl⟩ := pure_ok h
              exact .asp rfl hp he hasp hl gn hd ga hres' hr (.inl ⟨rfl, hcm⟩)
            · obtain ⟨rfl, rfl⟩ := pure_ok h
              exact .asp rfl hp he hasp hl gn hd ga hres' hr (.inr rfl)
      · peel h => left s4 h4
        peel h => out s5 h5
        obtain ⟨rfl, rfl⟩ := pure_ok h
        exact .named hp he (nodeP_sound o F _ _ _ h4) (chainN_sound o F cl p F _ _ _ _ _ _ h5)
  · dsimp only at h
    peel h => left s2 h2
    peel h => out s3 h3
    obtain ⟨rfl, rfl⟩ := pure_ok h
    exact .anon (nodeP_sound o F _ _ _ h2) (chainA_sound o F cl F _ _ _ _ _ h3)

/-- `oC_Pattern` (Cypher.g4:214-215): parts separated by `,`; MERGE takes
one part (`oC_Merge` has an `oC_PatternPart`); with `fold`, the clause's
own keyword also separates parts. -/
inductive GPat (o : Oracle) (x : Ext) (y : GExt) (cl : CK) :
    QG Alias × List Alias → PS → QG Alias → PS → Prop
  | last {gs s e gs1 s1} : GPart o x y cl gs s (e, gs1) s1 → e ≠ .cont → GPat o x y cl gs s gs1.1 s1
  | comma {gs s gs1 s1 out s'} : GPart o x y cl gs s (.sep, gs1) s1 → cl ≠ .merge →
      s1.cur = .comma → GPat o x y cl gs1 s1.adv out s' → GPat o x y cl gs s out s'
  | kw {gs s gs1 s1 out s'} : x.fold = true → GPart o x y cl gs s (.sep, gs1) s1 → cl ≠ .merge →
      s1.cur = .kw cl → GPat o x y cl gs1 s1.adv out s' → GPat o x y cl gs s out s'
  | cont {gs s gs1 s1 out s'} : GPart o x y cl gs s (.cont, gs1) s1 →
      GPat o x y cl gs1 s1 out s' → GPat o x y cl gs s out s'

theorem patternLoop_sound (o : Oracle) (F : Nat) (cl : CK) : ∀ (n : Nat) gs (s : PS) out s',
    patternLoop o F cl n gs s = .ok out s' → GPat o Ext.rust GExt.rust cl gs s out s'
  | 0, _, _, _, _, h => by simp [patternLoop] at h
  | n + 1, gs, s, out, s', h => by
    unfold patternLoop at h
    peel h => r s1 h1
    have gp := partP_sound o F cl gs s r s1 h1
    obtain ⟨e, gs1⟩ := r
    cases e <;> dsimp only at h
    · obtain ⟨rfl, rfl⟩ := pure_ok h; exact .last gp (by simp)
    · exact .cont gp (patternLoop_sound o F cl n _ _ _ _ h)
    · peel h => more s2 h2
      unfold sepP at h2
      split at h2
      · obtain ⟨rfl, rfl⟩ := pure_ok h2
        simp only [Bool.false_eq_true, ite_false] at h
        obtain ⟨rfl, rfl⟩ := pure_ok h; exact .last gp (by simp)
      · rename_i hm
        peel h2 => c s3 h3
        obtain ⟨hc0, hs⟩ := peek_ok h3; subst hc0; subst s3
        generalize hc : s1.cur = c at h2
        cases c <;> dsimp only at h2
        case comma =>
          peel h2 => u s4 h4
          have := next_ok h4; subst this
          obtain ⟨rfl, rfl⟩ := pure_ok h2
          simp only [ite_true] at h
          exact .comma gp hm hc (patternLoop_sound o F cl n _ _ _ _ h)
        all_goals (obtain ⟨rfl, rfl⟩ := pure_ok h2
                   simp only [Bool.false_eq_true, ite_false] at h
                   obtain ⟨rfl, rfl⟩ := pure_ok h; exact .last gp (by simp))

-- RUST graph/src/parser/cypher.rs `Parser::parse_pattern` [PROVEN] C.PatternG2 patternP_sound (GPat/GPart/GChainA/GChainN/GAsp), np_patternP; C.Pattern aspRel_same_alias (#3112 is_incoming); C.PatternG2 relOk_of / GExt.rust = GExt.g4 (#3289: a repeated relationship alias fails in every clause); PatternBugs create_named_path_dup_rel_rejected, merge_dup_rel_rejected, create_anon_path_dup_rel_rejected (W4-parse-2/3 fixed by #3289), fixed3303_anon_name_distinct (W4-parse-1 fixed by #3303); #2981 sepP continues only on ',' (MATCH a MATCH b no longer folded, GExt.rust = ⟨false, true⟩): PredicateBugs.fixed2502_pred_stops_at_match, fixed2502_where_match_split
/-- **parse_pattern is sound**: an accepted MATCH / CREATE / MERGE pattern
is an `oC_Pattern` (one `oC_PatternPart` for MERGE) under the extension
`allShortestPaths` (keyword folding is off in `Ext.rust` since #2981); `[:A:B]` and a silently
dropped duplicate relationship variable are not extensions any more (#3300, #3289: a repeated
relationship variable is rejected), and the query graph is the one the rules build. -/
theorem patternP_sound (o : Oracle) (F : Nat) (cl : CK) (s : PS) g s'
    (h : patternP o F cl s = .ok g s') : GPat o Ext.rust GExt.rust cl (QG.empty, []) s g s' :=
  patternLoop_sound o F cl F _ _ _ _ h

end FalkorParserGrammar.C
