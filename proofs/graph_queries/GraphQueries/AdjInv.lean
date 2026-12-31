import GraphQueries.FirstRel
/-
# `AdjExact` holds for every graph the mutators build

`firstNodeWithRels_spec` (FirstRel.lean) rests on `AdjExact`: the adjacency matrix is exactly the
set of `(src, dst)` pairs some tensor holds, and every edge's endpoints are rows of it. This file
proves the mutators of `graph.rs` that touch the adjacency matrix or the tensors keep it, and that
an empty graph has it, so every graph built by queries (and by a replica's effects buffer) has it.

The invariant `GInv` is `AdjExact` plus the two facts the deletes need to keep it:

* `dim`: the adjacency matrix is `node_cap × node_cap` (`remove_mask` is a no-op on a dimension
  mismatch in the release build, `Mat.removeMask`);
* `ep`: every tensor edge is in the endpoint index with its own endpoints and its type
  (`delete_relationships` finds an edge's pair and tensor through the index).

| mutator (graph.rs) | here |
| --- | --- |
| `Graph::new` | `GInv_newG` |
| `resize`, `grow_for_nodes`, `create_nodes` | `GInv_resize`, `GInv_growForNodes`, `GInv_createNodes` |
| `register_relationship_type`, `get_relationship_matrix_mut` | `GInv_getRelMatMut` |
| `create_relationships_bulk` | `GInv_createRelsBulk` |
| `delete_relationships` | `GInv_deleteRels` |
| `delete_implicit_edges` then `delete_relationships` (`Pending::commit`) | `GInv_commitDeletes` |
| `rebuild_derived_matrices` (`restore`) | `GInv_rebuildNodeMs` |

`delete_nodes`, the label writes and the attribute writes touch neither the adjacency matrix nor a
tensor. Not covered: a graph decoded from an RDB (`Graph::restore` takes the adjacency matrix as
decoded); `GInv_rebuildNodeMs` shows the rebuild keeps `GInv` *if the decoded graph has it*.
-/
namespace GQ
variable {V : Type}

/-- The graph-level invariant behind `first_node_with_relationships`. -/
structure GInv (g : G V) : Prop where
  adj : AdjExact g
  dim : g.adj.nr = g.nodeCap ∧ g.adj.nc = g.nodeCap
  ep : ∀ t tn, g.relMs[t]? = some tn → ∀ x ∈ tn,
    g.endpoints x.2.2 = some (x.1, x.2.1) ∧ g.relTypes x.2.2 = some t

/-- **Under `GInv` (and `AdjT`, the adjacency transpose it reads for the incoming side),
`first_node_with_relationships` returns the lowest node with a relationship.** -/
theorem firstNodeWithRels_spec_inv (g : G V) (hg : GInv g) (hT : AdjT g) (B : BulkOps g)
    (nodes : List Nat) (hs : nodes.Pairwise (· < ·)) :
    firstNodeWithRels g B nodes = nodes.find? (hasRel g) :=
  firstNodeWithRels_spec g hg.adj hT B nodes hs

/-- An empty graph has it. -/
theorem GInv_newG (n e v : Nat) (name : String) : GInv (newG n e v name : G V) := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> simp [newG, Mat.empty]

/-! ## Fields that do not matter -/

theorem GInv_same (g g' : G V) (h : GInv g) (hA : g'.adj = g.adj) (hn : g'.nodeCap = g.nodeCap)
    (hr : g'.relMs = g.relMs) (he : g'.endpoints = g.endpoints) (ht : g'.relTypes = g.relTypes) :
    GInv g' := by
  obtain ⟨⟨h1, h2⟩, h3, h4⟩ := h
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · rw [hA, hr]; exact h1
  · rw [hr, hA]; exact h2
  · rw [hA, hn]; exact h3
  · rw [hr, he, ht]; exact h4

/-- Growing the node capacity and resizing the adjacency matrix with it keeps `GInv`. -/
theorem GInv_regrow (g g' : G V) (h : GInv g) (hr : g'.relMs = g.relMs)
    (he : g'.endpoints = g.endpoints) (ht : g'.relTypes = g.relTypes)
    (hc : g.nodeCap ≤ g'.nodeCap) (ha : g'.adj = g.adj.resize g'.nodeCap g'.nodeCap) : GInv g' := by
  obtain ⟨⟨h1, h2⟩, h3, h4⟩ := h
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · intro s d
    rw [ha, hr]
    simp only [Mat.resize, List.mem_filter, decide_eq_true_eq]
    rw [h1 s d]
    constructor
    · exact fun hh => hh.1
    · intro hh
      refine ⟨hh, ?_⟩
      obtain ⟨t, ht, e, he, rfl, rfl⟩ := hh
      have := h2 t ht e he
      omega
  · intro t ht e he
    rw [hr] at ht
    rw [ha]
    simp only [Mat.resize]
    have := h2 t ht e he
    omega
  · rw [ha]; simp [Mat.resize]
  · rw [hr, he, ht]; exact h4

theorem GInv_resizeNodeMs (g : G V) (c : Nat) (h : GInv g) (hc : g.nodeCap ≤ c) :
    GInv (resizeNodeMs { g with nodeCap := c }) :=
  GInv_regrow g _ h rfl rfl rfl hc rfl

theorem GInv_resize (chunk : Nat) (hc : 0 < chunk) (g : G V) (h : GInv g) :
    GInv (resize chunk hc g) := by
  have key := GInv_resizeNodeMs g (growCap chunk g.nodeCap g.nodeCount hc) h
    (growCap_ge_cap chunk g.nodeCap g.nodeCount hc)
  simp only [resize]
  (repeat' split) <;>
  first
  | exact GInv_same _ _ key rfl rfl rfl rfl rfl
  | exact GInv_same _ _ h rfl rfl rfl rfl rfl

theorem GInv_mnl2 (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat) (h : GInv g) :
    GInv (mnl2 chunk hc g nodes) := by
  unfold mnl2
  split
  · split
    · exact GInv_resizeNodeMs g _ h (growCap_ge_cap _ _ _ hc)
    · exact h
  · exact h

theorem GInv_growForNodes (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat) (h : GInv g) :
    GInv (growForNodes chunk hc g nodes) :=
  GInv_resize chunk hc _ (GInv_mnl2 chunk hc g nodes h)

theorem GInv_createNodes (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g r : G V)
    (nodes : List Nat) (h : GInv g) (hok : createNodes O chunk hc g nodes = .ok r) : GInv r := by
  unfold createNodes at hok
  split at hok
  · cases hok
  · cases hok
    exact GInv_growForNodes chunk hc _ nodes (GInv_same g _ h rfl rfl rfl rfl rfl)

/-! ## Registering a type -/

theorem GInv_register (g : G V) (s : String) (h : GInv g) (hT : TInv g) :
    GInv ({ g with types := g.types ++ [s],
                   relMs := vecInsert g.relMs (g.types ++ [s]).length.pred [] } : G V) := by
  have hl : (g.types ++ [s]).length.pred = g.relMs.length := by
    simp only [TInv] at hT; simp [hT]
  simp only [hl, vecInsert_end]
  obtain ⟨⟨h1, h2⟩, h3, h4⟩ := h
  refine ⟨⟨?_, ?_⟩, h3, ?_⟩
  · intro s' d
    rw [h1 s' d]
    constructor
    · rintro ⟨t, ht, e⟩; exact ⟨t, List.mem_append_left _ ht, e⟩
    · rintro ⟨t, ht, e, he, hh⟩
      rcases List.mem_append.1 ht with ht | ht
      · exact ⟨t, ht, e, he, hh⟩
      · simp at ht; subst ht; cases he
  · intro t ht e he
    rcases List.mem_append.1 ht with ht | ht
    · exact h2 t ht e he
    · simp at ht; subst ht; cases he
  · intro t tn htn x hx
    rcases Nat.lt_or_ge t g.relMs.length with hlt | hge
    · rw [List.getElem?_append_left hlt] at htn
      exact h4 t tn htn x hx
    · rw [List.getElem?_append_right hge] at htn
      have : tn = [] := by
        by_cases h0 : t - g.relMs.length = 0
        · simp [h0] at htn; exact htn
        · simp [h0] at htn
      subst this; cases hx

theorem GInv_getRelMatMut (chunk : Nat) (hc : 0 < chunk) (g : G V) (s : String) (h : GInv g)
    (hT : TInv g) : GInv (getRelMatMut chunk hc g s).1 := by
  by_cases hm : s ∈ g.types
  · simp only [getRelMatMut, hm, ite_true]; exact h
  · simp only [getRelMatMut, hm, ite_false]
    exact GInv_resize chunk hc _ (GInv_register g s h hT)

/-! ## `create_relationships_bulk` -/

/-- `Mat.set` only ever adds the pair it is given. -/
theorem foldl_set_mem_iff (es : List (Nat × Nat × Nat)) :
    ∀ (m : Mat) (p : Nat × Nat), p ∈ (es.foldl (fun m y => m.set y.1 y.2.1) m).ents →
      p ∈ m.ents ∨ ∃ y ∈ es, (y.1, y.2.1) = p := by
  induction es with
  | nil => intro m p h; exact Or.inl h
  | cons z es ih =>
    intro m p h
    simp only [List.foldl_cons] at h
    rcases ih _ _ h with h1 | ⟨y, hy, hyp⟩
    · unfold Mat.set at h1; split at h1
      · simp only [List.mem_append, List.mem_singleton] at h1
        rcases h1 with h1 | h1
        · exact Or.inl h1
        · exact Or.inr ⟨z, List.mem_cons_self, h1.symm⟩
      · exact Or.inl h1
    · exact Or.inr ⟨y, List.mem_cons_of_mem _ hy, hyp⟩

theorem getRelMatMut_relMs (chunk : Nat) (hc : 0 < chunk) (g : G V) (s : String) (hT : TInv g) :
    (getRelMatMut chunk hc g s).1.relMs = g.relMs ∨
    (getRelMatMut chunk hc g s).1.relMs = g.relMs ++ [[]] := by
  by_cases hm : s ∈ g.types
  · simp [getRelMatMut, hm]
  · right
    simp only [getRelMatMut, hm, ite_false]
    rw [(resize_keeps chunk hc _).2.2.2.2]
    have hl : (g.types ++ [s]).length.pred = g.relMs.length := by
      simp only [TInv] at hT; simp [hT]
    simp only [hl, vecInsert_end]

theorem getRelMatMut_nodeCap (chunk : Nat) (hc : 0 < chunk) (g : G V) (s : String) :
    g.nodeCap ≤ (getRelMatMut chunk hc g s).1.nodeCap := by
  by_cases hm : s ∈ g.types
  · simp [getRelMatMut, hm]
  · simp only [getRelMatMut, hm, ite_false]
    have h := resize_nodeCap_ge chunk hc ({ g with types := g.types ++ [s], relMs := vecInsert g.relMs (g.types ++ [s]).length.pred [] } : G V)
    exact h.1

theorem getRelMatMut_fields (chunk : Nat) (hc : 0 < chunk) (g : G V) (s : String) :
    (getRelMatMut chunk hc g s).1.endpoints = g.endpoints ∧
    (getRelMatMut chunk hc g s).1.relTypes = g.relTypes := by
  by_cases hm : s ∈ g.types
  · simp [getRelMatMut, hm]
  · simp only [getRelMatMut, hm, ite_false]
    exact ⟨(resize_keeps_relTypes chunk hc _).2, (resize_keeps_relTypes chunk hc _).1⟩

/-- `es`' ids are `ids`, so (ids being distinct) an id names one element of `es`. -/
theorem zip_ids_unique (srcs dsts ids : List Nat) (hl : srcs.length = ids.length ∧ dsts.length = ids.length)
    (hnd : ids.Nodup) (x y : Nat × Nat × Nat) (hx : x ∈ srcs.zip (dsts.zip ids))
    (hy : y ∈ srcs.zip (dsts.zip ids)) (he : x.2.2 = y.2.2) : x = y := by
  have hm : (srcs.zip (dsts.zip ids)).map (·.2.2) = ids := by
    have h1 : (srcs.zip (dsts.zip ids)).map (·.2.2) = ((srcs.zip (dsts.zip ids)).map Prod.snd).map Prod.snd := by
      simp [List.map_map]
    rw [h1, List.map_snd_zip (by simp; omega), List.map_snd_zip (by omega)]
  have hnd' : ((srcs.zip (dsts.zip ids)).map (·.2.2)).Nodup := by rw [hm]; exact hnd
  generalize srcs.zip (dsts.zip ids) = es at hx hy hnd'
  induction es with
  | nil => cases hx
  | cons z es ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd'
    rcases List.mem_cons.1 hx with rfl | hx' <;> rcases List.mem_cons.1 hy with rfl | hy'
    · rfl
    · exact absurd (he ▸ List.mem_map_of_mem hy') hnd'.1
    · exact absurd (he.symm ▸ List.mem_map_of_mem hx') hnd'.1
    · exact ih hx' hy' hnd'.2

/-- The tail of `create_relationships_bulk`: append the batch to the type's tensor, write the
endpoint index (endpoints and type), set the adjacency pairs. -/
theorem GInv_createCore (g4 : G V) (es : List (Nat × Nat × Nat)) (ids : List Nat) (slot t : Nat) (ht : t = slot)
    (hG4 : GInv g4) (hT4 : TInv g4) (hslotLt : slot < g4.relMs.length)
    (hbE : ∀ y ∈ es, y.1 < g4.nodeCap ∧ y.2.1 < g4.nodeCap)
    (hidsE : ∀ y ∈ es, y.2.2 ∈ ids)
    (hunique : ∀ x ∈ es, ∀ y ∈ es, x.2.2 = y.2.2 → x = y)
    (hfresh4 : ∀ t ∈ g4.relMs, ∀ x ∈ t, x.2.2 ∉ ids) :
    GInv ({ g4 with
      relMs := g4.relMs.modify t (· ++ es)
      endpoints := fun x => match es.find? (·.2.2 == x) with
        | some y => some (y.1, y.2.1) | none => g4.endpoints x
      adj := es.foldl (fun m y => m.set y.1 y.2.1) g4.adj
      adjT := es.foldl (fun m y => m.set y.2.1 y.1) g4.adjT
      relTypes := fun x => if x ∈ ids then some slot else g4.relTypes x } : G V) ∧
    TInv ({ g4 with
      relMs := g4.relMs.modify t (· ++ es)
      endpoints := fun x => match es.find? (·.2.2 == x) with
        | some y => some (y.1, y.2.1) | none => g4.endpoints x
      adj := es.foldl (fun m y => m.set y.1 y.2.1) g4.adj
      adjT := es.foldl (fun m y => m.set y.2.1 y.1) g4.adjT
      relTypes := fun x => if x ∈ ids then some slot else g4.relTypes x } : G V) := by
  have ht' := ht.symm
  subst ht'
  obtain ⟨⟨hex, hrows⟩, ⟨hd1, hd2⟩, hep⟩ := hG4
  have hmod : ∀ t' tn, (g4.relMs.modify slot (· ++ es))[t']? = some tn →
      ∃ tn0, g4.relMs[t']? = some tn0 ∧ ((slot ≠ t' ∧ tn = tn0) ∨ (slot = t' ∧ tn = tn0 ++ es)) := by
    intro t' tn h
    rw [List.getElem?_modify] at h
    cases h0 : g4.relMs[t']? with
    | none => simp [h0] at h
    | some tn0 =>
      rw [h0] at h
      change some (if slot = t' then tn0 ++ es else tn0) = some tn at h
      have h := Option.some.inj h
      by_cases heq : slot = t'
      · rw [if_pos heq] at h; exact ⟨tn0, rfl, Or.inr ⟨heq, h.symm⟩⟩
      · rw [if_neg heq] at h; exact ⟨tn0, rfl, Or.inl ⟨heq, h.symm⟩⟩
  have hup : ∀ t ∈ g4.relMs, ∃ t' ∈ g4.relMs.modify slot (· ++ es), ∀ e ∈ t, e ∈ t' := by
    intro t ht
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 ht
    have : (g4.relMs.modify slot (· ++ es))[i]? = some (if slot = i then t ++ es else t) := by
      rw [List.getElem?_modify, hi]; by_cases heq : slot = i <;> simp [heq]
    refine ⟨_, List.mem_of_getElem? this, fun e he => ?_⟩
    by_cases heq : slot = i <;> simp [heq, he]
  have hnew : ∃ t' ∈ g4.relMs.modify slot (· ++ es), ∀ e ∈ es, e ∈ t' := by
    have h0 : g4.relMs[slot]? = some g4.relMs[slot] := List.getElem?_eq_getElem hslotLt
    have : (g4.relMs.modify slot (· ++ es))[slot]? = some (g4.relMs[slot] ++ es) := by
      rw [List.getElem?_modify, h0]; simp
    exact ⟨_, List.mem_of_getElem? this, fun e he => List.mem_append_right _ he⟩
  have hdim := foldl_set_dims g4.adj es (fun y => (y.1, y.2.1))
  refine ⟨⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩, ?_⟩
  · intro s d
    show (s, d) ∈ (es.foldl (fun m y => m.set y.1 y.2.1) g4.adj).ents ↔
      ∃ t ∈ g4.relMs.modify slot (· ++ es), ∃ e ∈ t, e.1 = s ∧ e.2.1 = d
    constructor
    · intro hp
      rcases foldl_set_mem_iff es g4.adj (s, d) hp with h1 | ⟨y, hy, hyp⟩
      · obtain ⟨t, ht, e, he, h2⟩ := (hex s d).1 h1
        obtain ⟨t', ht', hsub⟩ := hup t ht
        exact ⟨t', ht', e, hsub e he, h2⟩
      · obtain ⟨t', ht', hsub⟩ := hnew
        have := Prod.mk.inj hyp
        exact ⟨t', ht', y, hsub y hy, this.1, this.2⟩
    · rintro ⟨t', ht', e, he, rfl, rfl⟩
      obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 ht'
      obtain ⟨tn0, h0, (⟨-, htn⟩ | ⟨-, htn⟩)⟩ := hmod i t' hi
      all_goals rw [htn] at he
      · exact foldl_set_mem g4.adj es (fun y => (y.1, y.2.1)) _
          ((hex _ _).2 ⟨tn0, List.mem_of_getElem? h0, e, he, rfl, rfl⟩)
      · rcases List.mem_append.1 he with he | he
        · exact foldl_set_mem g4.adj es (fun y => (y.1, y.2.1)) _
            ((hex _ _).2 ⟨tn0, List.mem_of_getElem? h0, e, he, rfl, rfl⟩)
        · exact foldl_set_has g4.adj es (fun y => (y.1, y.2.1)) e he
            (by have := hbE e he; omega) (by have := hbE e he; omega)
  · intro t' ht' e he
    show e.1 < (es.foldl (fun m y => m.set y.1 y.2.1) g4.adj).nr ∧
      e.2.1 < (es.foldl (fun m y => m.set y.1 y.2.1) g4.adj).nr
    rw [hdim.1]
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 ht'
    obtain ⟨tn0, h0, (⟨-, htn⟩ | ⟨-, htn⟩)⟩ := hmod i t' hi
    all_goals rw [htn] at he
    · exact hrows _ (List.mem_of_getElem? h0) e he
    · rcases List.mem_append.1 he with he | he
      · exact hrows _ (List.mem_of_getElem? h0) e he
      · have := hbE e he; omega
  · show (es.foldl (fun m y => m.set y.1 y.2.1) g4.adj).nr = g4.nodeCap
    rw [hdim.1]; exact hd1
  · show (es.foldl (fun m y => m.set y.1 y.2.1) g4.adj).nc = g4.nodeCap
    rw [hdim.2]; exact hd2
  · intro t' tn htn x hx
    obtain ⟨tn0, h0, (⟨-, hq⟩ | ⟨hsl, hq⟩)⟩ := hmod t' tn htn
    all_goals rw [hq] at hx
    · -- an old edge of another tensor
      have hxo := hep t' _ h0 x hx
      have hn := hfresh4 _ (List.mem_of_getElem? h0) x hx
      have hf : es.find? (·.2.2 == x.2.2) = none := by
        apply List.find?_eq_none.2
        intro y hy hyx
        exact hn (by have := beq_iff_eq.1 hyx; rw [← this]; exact hidsE y hy)
      refine ⟨?_, ?_⟩
      · show (match es.find? (·.2.2 == x.2.2) with
          | some y => some (y.1, y.2.1) | none => g4.endpoints x.2.2) = _
        rw [hf]; exact hxo.1
      · show (if x.2.2 ∈ ids then some slot else g4.relTypes x.2.2) = _
        rw [if_neg hn]; exact hxo.2
    · rcases List.mem_append.1 hx with hx | hx
      · have hxo := hep t' _ h0 x hx
        have hn := hfresh4 _ (List.mem_of_getElem? h0) x hx
        have hf : es.find? (·.2.2 == x.2.2) = none := by
          apply List.find?_eq_none.2
          intro y hy hyx
          exact hn (by have := beq_iff_eq.1 hyx; rw [← this]; exact hidsE y hy)
        refine ⟨?_, ?_⟩
        · show (match es.find? (·.2.2 == x.2.2) with
            | some y => some (y.1, y.2.1) | none => g4.endpoints x.2.2) = _
          rw [hf]; exact hxo.1
        · show (if x.2.2 ∈ ids then some slot else g4.relTypes x.2.2) = _
          rw [if_neg hn]; exact hxo.2
      · refine ⟨?_, ?_⟩
        · show (match es.find? (·.2.2 == x.2.2) with
            | some y => some (y.1, y.2.1) | none => g4.endpoints x.2.2) = _
          cases hf : es.find? (·.2.2 == x.2.2) with
          | none => exact absurd (List.find?_eq_none.1 hf x hx) (by simp)
          | some y =>
            have hy := List.mem_of_find?_eq_some hf
            have hb := List.find?_some hf
            have hyx : y.2.2 = x.2.2 := by simpa using hb
            rw [hunique y hy x hx hyx]
        · show (if x.2.2 ∈ ids then some slot else g4.relTypes x.2.2) = _
          rw [if_pos (hidsE x hx), hsl]
  · simp only [TInv, List.length_modify]; exact hT4

/-- **`create_relationships_bulk` keeps `GInv`.** Two premises about its *callers*, both
enforced elsewhere: every endpoint is a node row (`< node_cap`; `Pending::commit`'s `validate`
refuses a buffer whose created edge ends at a node that is not live, `verifyCreatedRels_spec`,
and a live node id is below the cap, `markNodesLive_spec`), and no created id is already an edge
of a tensor (`IdSpace::create` refuses a live id, `create_refuses_live`). -/
theorem GInv_createRelsBulk (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g r : G V) (ty : String)
    (srcs dsts ids : List Nat) (hg : GInv g) (hT : TInv g)
    (hb : ∀ y ∈ srcs.zip (dsts.zip ids), y.1 < g.nodeCap ∧ y.2.1 < g.nodeCap)
    (hfresh : ∀ t ∈ g.relMs, ∀ x ∈ t, x.2.2 ∉ ids)
    (h : createRelsBulk O chunk hc g ty srcs dsts ids = .ok r) : GInv r ∧ TInv r := by
  unfold createRelsBulk at h
  split at h
  · cases h
  rename_i hlen0
  have hlen : srcs.length = ids.length ∧ dsts.length = ids.length := by
    simp only [not_or, ne_eq, Classical.not_not] at hlen0; exact hlen0
  split at h
  · cases h
  rename_i hnd0
  have hnd : ids.Nodup := Classical.not_not.1 hnd0
  split at h
  · cases h
  rename_i slot hslot
  split at h
  · cases h
  rename_i sp hsp
  cases h
  generalize hg2 : (match ids.max? with
      | some m => if m + 1 > (setRelIds g sp).relCap then
          { setRelIds g sp with relCap := growCap chunk (setRelIds g sp).relCap (m + 1) hc } else setRelIds g sp
      | none => setRelIds g sp) = g2
  have hG2 : GInv g2 ∧ TInv g2 ∧ g2.types = g.types ∧ g2.nodeCap = g.nodeCap ∧ g2.relMs = g.relMs := by
    rw [← hg2]
    split
    · split <;> exact ⟨GInv_same g _ hg rfl rfl rfl rfl rfl, by simpa [TInv, setRelIds] using hT, rfl, rfl, rfl⟩
    · exact ⟨GInv_same g _ hg rfl rfl rfl rfl rfl, by simpa [TInv, setRelIds] using hT, rfl, rfl, rfl⟩
  have hG2' : g2.endpoints = g.endpoints ∧ g2.relTypes = g.relTypes ∧ g2.adj = g.adj := by
    rw [← hg2]; split
    · split <;> exact ⟨rfl, rfl, rfl⟩
    · exact ⟨rfl, rfl, rfl⟩
  obtain ⟨hGi2, hT2, hty2, hnc2, hrm2⟩ := hG2
  have hslot2 : relTypeSlot g2 ty = some slot := by
    unfold relTypeSlot getTypeId at hslot ⊢; rw [hty2]; exact hslot
  have hidx := relTypeSlot_getRelMatMut chunk hc g2 ty hT2 slot hslot2
  have hspec := getRelMatMut_spec chunk hc g2 ty hT2
  have hG3 := GInv_getRelMatMut chunk hc g2 ty hGi2 hT2
  have hrel3 := getRelMatMut_relMs chunk hc g2 ty hT2
  have hnc3 := getRelMatMut_nodeCap chunk hc g2 ty
  have hf3 := getRelMatMut_fields chunk hc g2 ty
  have hG4 := GInv_resize chunk hc _ hG3
  obtain ⟨-, -, -, k4, k5⟩ := resize_keeps chunk hc (getRelMatMut chunk hc g2 ty).1
  have hnc4 := (resize_nodeCap_ge chunk hc (getRelMatMut chunk hc g2 ty).1).1
  have hf4 := resize_keeps_relTypes chunk hc (getRelMatMut chunk hc g2 ty).1
  generalize hg4 : resize chunk hc (getRelMatMut chunk hc g2 ty).1 = g4 at hG4 k4 k5 hnc4 hf4
  have hT4 : TInv g4 := by
    have := hspec.1; simp only [TInv] at this ⊢; rw [k4, k5]; exact this
  have hnc : g.nodeCap ≤ g4.nodeCap := by omega
  have hrm4 : g4.relMs = g.relMs ∨ g4.relMs = g.relMs ++ [[]] := by
    rw [k5]; rw [hrm2] at hrel3; exact hrel3
  have hfresh4 : ∀ t ∈ g4.relMs, ∀ x ∈ t, x.2.2 ∉ ids := by
    intro t ht x hx
    rcases hrm4 with e | e
    · rw [e] at ht; exact hfresh t ht x hx
    · rw [e] at ht
      rcases List.mem_append.1 ht with ht | ht
      · exact hfresh t ht x hx
      · simp at ht; subst ht; cases hx
  have hept : g4.endpoints = g.endpoints ∧ g4.relTypes = g.relTypes := by
    exact ⟨by rw [hf4.2, hf3.1, hG2'.1], by rw [hf4.1, hf3.2, hG2'.2.1]⟩
  have ht0 : (getRelMatMut chunk hc g2 ty).2 = slot := hidx
  have hidsE : ∀ y ∈ srcs.zip (dsts.zip ids), y.2.2 ∈ ids := by
    intro y hy
    exact (List.of_mem_zip (List.of_mem_zip hy).2).2
  have hbE : ∀ y ∈ srcs.zip (dsts.zip ids), y.1 < g4.nodeCap ∧ y.2.1 < g4.nodeCap := fun y hy => by
    have := hb y hy; omega
  have hunique : ∀ x ∈ srcs.zip (dsts.zip ids), ∀ y ∈ srcs.zip (dsts.zip ids), x.2.2 = y.2.2 → x = y :=
    fun x hx y hy hxy => zip_ids_unique srcs dsts ids hlen hnd x y hx hy hxy
  have hslotLt : slot < g4.relMs.length := by
    have h1 := hspec.2.1
    rw [hidx] at h1
    have h2 : slot < (getRelMatMut chunk hc g2 ty).1.types.length := (List.getElem?_eq_some_iff.1 h1).1
    have h4 : g4.relMs.length = g4.types.length := hT4
    rw [k4] at h4; omega
  have := GInv_createCore g4 (srcs.zip (dsts.zip ids)) ids slot (getRelMatMut chunk hc g2 ty).2 hidx hG4 hT4 hslotLt hbE hidsE hunique hfresh4
  subst hg4
  subst hg2
  exact this

/-! ## Deletes

`delete_implicit_edges` runs before `delete_relationships` in one commit and clears the pair
of two deleted nodes while an *explicit* edge between them still sits in its tensor (the
explicit pass removes it). So between the two the adjacency matrix is exact except for edges
with both endpoints deleted: `GInvX g X` is `GInv` with the edges `X` exempt from "every
tensor edge has its pair in the matrix". -/

structure GInvX (g : G V) (X : Nat × Nat × Nat → Prop) : Prop where
  sound : ∀ p ∈ g.adj.ents, ∃ t ∈ g.relMs, ∃ e ∈ t, e.1 = p.1 ∧ e.2.1 = p.2
  complete : ∀ t ∈ g.relMs, ∀ e ∈ t, ¬ X e → (e.1, e.2.1) ∈ g.adj.ents
  rows : ∀ t ∈ g.relMs, ∀ e ∈ t, e.1 < g.adj.nr ∧ e.2.1 < g.adj.nr
  dim : g.adj.nr = g.nodeCap ∧ g.adj.nc = g.nodeCap
  ep : ∀ t tn, g.relMs[t]? = some tn → ∀ x ∈ tn,
    g.endpoints x.2.2 = some (x.1, x.2.1) ∧ g.relTypes x.2.2 = some t

theorem GInvX_of_GInv (g : G V) (X : Nat × Nat × Nat → Prop) (h : GInv g) : GInvX g X where
  sound p hp := by
    obtain ⟨t, ht, e, he, h1, h2⟩ := (h.adj.exact p.1 p.2).1 hp
    exact ⟨t, ht, e, he, h1, h2⟩
  complete t ht e he _ := (h.adj.exact _ _).2 ⟨t, ht, e, he, rfl, rfl⟩
  rows := h.adj.rows
  dim := h.dim
  ep := h.ep

theorem GInv_of_GInvX (g : G V) (X : Nat × Nat × Nat → Prop) (h : GInvX g X)
    (hX : ∀ t ∈ g.relMs, ∀ x ∈ t, ¬ X x) : GInv g where
  adj := ⟨fun s d => ⟨fun hp => h.sound (s, d) hp, by
      rintro ⟨t, ht, e, he, rfl, rfl⟩; exact h.complete t ht e he (hX t ht e he)⟩, h.rows⟩
  dim := h.dim
  ep := h.ep

theorem remainingEdge_iff (ms : List Ten) (s d : Nat) :
    remainingEdge ms s d = true ↔ ∃ tn ∈ ms, ∃ x ∈ tn, x.1 = s ∧ x.2.1 = d := by
  simp only [remainingEdge, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]

/-- The tensors after a delete: each tensor loses the edges whose `(id, type)` is in `et`. -/
def delMs (ms : List Ten) (et : List (Nat × Nat)) : List Ten :=
  ms.mapIdx (fun t tn => tn.filter (fun x => (x.2.2, t) ∉ et))

theorem delMs_get (ms : List Ten) (et : List (Nat × Nat)) (t : Nat) (T : Ten) :
    (delMs ms et)[t]? = some T ↔ ∃ tn0, ms[t]? = some tn0 ∧ T = tn0.filter (fun x => (x.2.2, t) ∉ et) := by
  simp only [delMs, List.getElem?_mapIdx]
  cases h : ms[t]? with
  | none => simp
  | some tn0 => simp [eq_comm]

/-- A survivor: an edge of tensor `t` of `ms` that `et` does not remove. -/
theorem mem_delMs (ms : List Ten) (et : List (Nat × Nat)) (T : Ten) (hT : T ∈ delMs ms et)
    (x : Nat × Nat × Nat) (hx : x ∈ T) :
    ∃ t tn0, ms[t]? = some tn0 ∧ x ∈ tn0 ∧ (x.2.2, t) ∉ et := by
  obtain ⟨t, ht⟩ := List.mem_iff_getElem?.1 hT
  obtain ⟨tn0, h0, rfl⟩ := (delMs_get ms et t T).1 ht
  rw [List.mem_filter] at hx
  exact ⟨t, tn0, h0, hx.1, by simpa using hx.2⟩

theorem delMs_mem (ms : List Ten) (et : List (Nat × Nat)) (t : Nat) (tn0 : Ten)
    (h0 : ms[t]? = some tn0) (x : Nat × Nat × Nat) (hx : x ∈ tn0) (hn : (x.2.2, t) ∉ et) :
    ∃ T ∈ delMs ms et, x ∈ T := by
  have : (delMs ms et)[t]? = some (tn0.filter (fun x => (x.2.2, t) ∉ et)) :=
    (delMs_get ms et t _).2 ⟨tn0, h0, rfl⟩
  exact ⟨_, List.mem_of_getElem? this, List.mem_filter.2 ⟨hx, by simpa using hn⟩⟩

/-- **The delete core.** `g'` is `g` with the edges `et` removed from the tensors and the
pairs `cand` removed from the adjacency matrix. `X'` is the exemption it leaves. -/
theorem GInvX_delete (g g' : G V) (X X' : Nat × Nat × Nat → Prop) (hg : GInvX g X)
    (et : List (Nat × Nat)) (ids : List Nat) (cand : List (Nat × Nat))
    (hids : ∀ e, e ∈ ids ↔ ∃ t', (e, t') ∈ et)
    (hetT : ∀ e t', (e, t') ∈ et → g.relTypes e = some t')
    (hr : g'.relMs = delMs g.relMs et)
    (he : g'.endpoints = fun x => if x ∈ ids then none else g.endpoints x)
    (ht : g'.relTypes = fun x => if x ∈ ids then none else g.relTypes x)
    (hn : g'.nodeCap = g.nodeCap)
    (ha : g'.adj = g.adj.removePairs g.nodeCap cand)
    (hX : ∀ t0 tn0 x, g.relMs[t0]? = some tn0 → x ∈ tn0 → (x.2.2, t0) ∉ et → ¬ X x)
    (hcl1 : ∀ t0 tn0 x, g.relMs[t0]? = some tn0 → x ∈ tn0 → (x.2.2, t0) ∉ et → ¬ X' x →
      (x.1, x.2.1) ∉ cand)
    (hcl2 : ∀ t0 tn0 x, g.relMs[t0]? = some tn0 → x ∈ tn0 → (x.2.2, t0) ∈ et →
      (x.1, x.2.1) ∈ cand ∨ remainingEdge g'.relMs x.1 x.2.1 = true) :
    GInvX g' X' := by
  have hadj : g'.adj.ents = g.adj.ents.filter (fun p => p ∉ cand) := by
    rw [ha, Mat.removePairs_eq _ _ _ hg.dim.1 hg.dim.2]; simp [Mat.removeMask, hg.dim.1, hg.dim.2]
  have hdim : g'.adj.nr = g.adj.nr ∧ g'.adj.nc = g.adj.nc := by
    rw [ha, Mat.removePairs_eq _ _ _ hg.dim.1 hg.dim.2]; simp [Mat.removeMask, hg.dim.1, hg.dim.2]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro p hp
    rw [hadj, List.mem_filter] at hp
    obtain ⟨hp1, hp2⟩ := hp
    have hp2' : p ∉ cand := by simpa using hp2
    obtain ⟨t0, ht0, x, hx, hx1, hx2⟩ := hg.sound p hp1
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 ht0
    have hpx : (x.1, x.2.1) = p := Prod.ext hx1 hx2
    by_cases hs : (x.2.2, i) ∈ et
    · rcases hcl2 i t0 x hi hx hs with h | h
      · rw [hpx] at h; exact absurd h hp2'
      · obtain ⟨tn, htn, y, hy, hy1, hy2⟩ := (remainingEdge_iff _ _ _).1 h
        rw [hr] at htn
        rw [← hpx]
        exact ⟨tn, by rw [hr]; exact htn, y, hy, hy1, hy2⟩
    · obtain ⟨T, hT, hxT⟩ := delMs_mem g.relMs et i t0 hi x hx hs
      exact ⟨T, by rw [hr]; exact hT, x, hxT, hx1, hx2⟩
  · intro T hT x hx hnx
    rw [hr] at hT
    obtain ⟨t0, tn0, h0, hxt, hs⟩ := mem_delMs _ _ T hT x hx
    have hnX := hX t0 tn0 x h0 hxt hs
    have hcomp := hg.complete tn0 (List.mem_of_getElem? h0) x hxt hnX
    rw [hadj, List.mem_filter]
    exact ⟨hcomp, by simpa using hcl1 t0 tn0 x h0 hxt hs hnx⟩
  · intro T hT x hx
    rw [hr] at hT
    obtain ⟨t0, tn0, h0, hxt, -⟩ := mem_delMs _ _ T hT x hx
    have := hg.rows tn0 (List.mem_of_getElem? h0) x hxt
    rw [hdim.1]; exact this
  · rw [hdim.1, hdim.2, hn]; exact hg.dim
  · intro t tn htn x hx
    rw [hr] at htn
    obtain ⟨tn0, h0, rfl⟩ := (delMs_get _ _ t tn).1 htn
    rw [List.mem_filter] at hx
    obtain ⟨hxt, hxn⟩ := hx
    have hxn' : (x.2.2, t) ∉ et := by simpa using hxn
    have hep := hg.ep t tn0 h0 x hxt
    have hnid : x.2.2 ∉ ids := by
      intro hmem
      obtain ⟨t', ht'⟩ := (hids _).1 hmem
      have h1 := hetT _ _ ht'
      rw [hep.2] at h1
      have : t = t' := Option.some.inj h1
      subst this; exact hxn' ht'
    rw [he, ht]
    simp only [if_neg hnid]
    exact hep

theorem resolveRels_mem (g : G V) (rels : List Nat) (r : Nat × Nat × Nat × Nat) :
    r ∈ resolveRels g rels ↔ r.1 ∈ rels ∧ g.endpoints r.1 = some (r.2.2.1, r.2.2.2) ∧
      g.relTypes r.1 = some r.2.1 := by
  obtain ⟨e, t, s, d⟩ := r
  simp only [resolveRels, List.mem_filterMap]
  constructor
  · rintro ⟨e0, he0, h⟩
    cases hep : g.endpoints e0 with
    | none => simp [hep] at h
    | some sd =>
      cases hty : relTypeId g e0 with
      | none => simp [hep, hty] at h
      | some t0 =>
        simp only [hep, hty, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl, rfl, rfl⟩ := h
        exact ⟨he0, by simpa using hep, by simpa [relTypeId] using hty⟩
  · rintro ⟨he, h1, h2⟩
    refine ⟨e, he, ?_⟩
    simp [h1, h2, relTypeId]

/-- **`delete_relationships` keeps `GInv`**, from a state that is exact up to the edges `X`, as
long as every such edge is among the deleted ids (so the delete removes it). -/
theorem GInvX_deleteRels (O : IdSpaceOps) (g r : G V) (rels : List Nat)
    (out : List (Nat × Nat × Nat × Nat)) (X : Nat × Nat × Nat → Prop) (hg : GInvX g X)
    (hcov : ∀ t ∈ g.relMs, ∀ x ∈ t, X x → x.2.2 ∈ rels)
    (h : deleteRels O g rels = .ok (r, out)) : GInv r := by
  unfold deleteRels at h
  split at h
  · rename_i hnil
    cases h
    refine GInv_of_GInvX g X hg (fun t ht x hx hX => ?_)
    have := hcov t ht x hx hX
    rw [hnil] at this; cases this
  · simp only at h
    split at h
    · cases h
    · rename_i sp hsp
      cases h
      have hmemres : ∀ q, q ∈ resolveRels g rels ↔ q.1 ∈ rels ∧ g.endpoints q.1 = some (q.2.2.1, q.2.2.2) ∧
          g.relTypes q.1 = some q.2.1 := resolveRels_mem g rels
      refine GInv_of_GInvX _ (fun _ => False) ?main (fun _ _ _ _ hh => hh)
      refine GInvX_delete g _ X (fun _ => False) hg ((resolveRels g rels).map (fun r => (r.1, r.2.1)))
          ((resolveRels g rels).map (·.1))
          (((resolveRels g rels).map (fun r => (r.2.2.1, r.2.2.2))).filter (fun p =>
            !remainingEdge (delMs g.relMs ((resolveRels g rels).map (fun r => (r.1, r.2.1)))) p.1 p.2))
          ?hids ?hetT ?e1 ?e2 ?e3 ?e4 ?e5 ?hX ?hcl1 ?hcl2
      case e1 => exact rfl
      case e2 => exact rfl
      case e3 => exact rfl
      case e4 => exact rfl
      case e5 => exact rfl
      · intro e
        simp only [List.mem_map, Prod.mk.injEq]
        constructor
        · rintro ⟨q, hq, rfl⟩; exact ⟨q.2.1, q, hq, rfl, rfl⟩
        · rintro ⟨t', q, hq, h1, -⟩; exact ⟨q, hq, h1⟩
      · intro e t' hmem
        simp only [List.mem_map, Prod.mk.injEq] at hmem
        obtain ⟨q, hq, h1, h2⟩ := hmem
        have := ((hmemres q).1 hq).2.2
        rw [h1, h2] at this; exact this
      · intro t0 tn0 x h0 hx hs hXx
        apply hs
        have hcx := hcov tn0 (List.mem_of_getElem? h0) x hx hXx
        have hepx := hg.ep t0 tn0 h0 x hx
        simp only [List.mem_map, Prod.mk.injEq]
        refine ⟨(x.2.2, t0, x.1, x.2.1), (hmemres _).2 ⟨hcx, hepx.1, hepx.2⟩, rfl, rfl⟩
      · intro t0 tn0 x h0 hx hs _ hcand
        have hrem : remainingEdge (delMs g.relMs ((resolveRels g rels).map (fun r => (r.1, r.2.1)))) x.1 x.2.1 = true := by
          obtain ⟨T, hT, hxT⟩ := delMs_mem g.relMs _ t0 tn0 h0 x hx hs
          exact (remainingEdge_iff _ _ _).2 ⟨T, hT, x, hxT, rfl, rfl⟩
        rw [List.mem_filter] at hcand
        have := hcand.2
        simp [hrem] at this
      · intro t0 tn0 x h0 hx hs
        simp only [List.mem_map, Prod.mk.injEq] at hs
        obtain ⟨q, hq, h1, h2⟩ := hs
        have hq' := (hmemres q).1 hq
        have hepx := hg.ep t0 tn0 h0 x hx
        have hpair : (q.2.2.1, q.2.2.2) = (x.1, x.2.1) := by
          have := hq'.2.1
          rw [h1, hepx.1] at this
          have := Option.some.inj this
          exact Prod.ext_iff.2 ⟨(Prod.mk.inj this).1.symm, (Prod.mk.inj this).2.symm⟩
        by_cases hrem : remainingEdge (delMs g.relMs ((resolveRels g rels).map (fun r => (r.1, r.2.1)))) x.1 x.2.1 = true
        · exact Or.inr hrem
        · left
          rw [List.mem_filter]
          refine ⟨List.mem_map.2 ⟨q, hq, hpair⟩, ?_⟩
          simp only [Bool.not_eq_true] at hrem
          simp [hrem]

/-! ### `delete_implicit_edges` -/

theorem collectImplicit_sub (tn : Ten) (dn ex : List Nat) (x : Nat × Nat × Nat)
    (hx : x ∈ collectImplicit tn dn ex) : x ∈ tn := by
  simp only [collectImplicit, Ten.out, Ten.inc, List.mem_flatMap, List.mem_append,
    List.mem_filter] at hx
  obtain ⟨n, -, (⟨⟨h, -⟩, -⟩ | ⟨⟨h, -⟩, -⟩)⟩ := hx <;> exact h

/-- The implicit edges, `(edge, type, src, dst)`, as `delete_implicit_edges` collects them. -/
def implAll (ms : List Ten) (dn ex : List Nat) : List (Nat × Nat × Nat × Nat) :=
  (ms.mapIdx (fun t tn => (collectImplicit tn dn ex).map (fun x => (x.2.2, t, x.1, x.2.1)))).flatMap id

theorem implAll_mem (ms : List Ten) (dn ex : List Nat) (q : Nat × Nat × Nat × Nat) :
    q ∈ implAll ms dn ex ↔
      ∃ i tn0 x, ms[i]? = some tn0 ∧ x ∈ collectImplicit tn0 dn ex ∧ q = (x.2.2, i, x.1, x.2.1) := by
  simp only [implAll, List.mem_flatMap, id]
  constructor
  · rintro ⟨a, ha, hq⟩
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.1 ha
    rw [List.getElem?_mapIdx] at hi
    cases h0 : ms[i]? with
    | none => simp [h0] at hi
    | some tn0 =>
      rw [h0] at hi
      have hi' := Option.some.inj hi
      rw [← hi'] at hq
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hq
      exact ⟨i, tn0, x, h0, hx, rfl⟩
  · rintro ⟨i, tn0, x, h0, hx, rfl⟩
    refine ⟨(collectImplicit tn0 dn ex).map (fun x => (x.2.2, i, x.1, x.2.1)),
      List.mem_of_getElem? (i := i) ?_, List.mem_map.2 ⟨x, hx, rfl⟩⟩
    rw [List.getElem?_mapIdx, h0]; rfl

/-- **`delete_implicit_edges` leaves `GInv` up to the edges between two deleted nodes** (which
the explicit pass of the same commit removes), and only explicit edges remain at a deleted
node. -/
theorem GInvX_deleteImplicit (O : IdSpaceOps) (g r : G V) (dn ex : List Nat)
    (out : List (Nat × Nat × Nat × Nat)) (hg : GInv g)
    (h : deleteImplicit O g dn ex = .ok (r, out)) :
    GInvX r (fun x => x.1 ∈ dn ∧ x.2.1 ∈ dn) ∧
    ∀ t ∈ r.relMs, ∀ x ∈ t, (x.1 ∈ dn ∨ x.2.1 ∈ dn) → x.2.2 ∈ ex := by
  unfold deleteImplicit at h
  split at h
  · rename_i hnil
    cases h
    refine ⟨GInvX_of_GInv _ _ hg, fun t ht => ?_⟩
    rw [hnil] at ht; cases ht
  · simp only at h
    split at h
    · cases h
    · rename_i sp hsp
      cases h
      refine ⟨?_, ?cov⟩
      case cov =>
        intro t ht x hx hinc
        refine Classical.byContradiction (fun hne => ?_)
        have hT : t ∈ delMs g.relMs ((implAll g.relMs dn ex).map (fun r => (r.1, r.2.1))) := ht
        obtain ⟨t0, tn0, h0, hxt, hs⟩ := mem_delMs _ _ t hT x hx
        apply hs
        have hc : x ∈ collectImplicit tn0 dn ex := (collectImplicit_mem tn0 dn ex x hxt).2 ⟨hinc, hne⟩
        simp only [List.mem_map, Prod.mk.injEq]
        exact ⟨(x.2.2, t0, x.1, x.2.1), (implAll_mem g.relMs dn ex _).2 ⟨t0, tn0, x, h0, hc, rfl⟩, rfl, rfl⟩
      refine GInvX_delete g _ (fun _ => False) _ (GInvX_of_GInv _ _ hg)
        ((implAll g.relMs dn ex).map (fun r => (r.1, r.2.1))) ((implAll g.relMs dn ex).map (·.1))
        (((implAll g.relMs dn ex).map (fun r => (r.2.2.1, r.2.2.2))).filter (fun p =>
          (p.1 ∈ dn ∧ p.2 ∈ dn) ||
            !remainingEdge (delMs g.relMs ((implAll g.relMs dn ex).map (fun r => (r.1, r.2.1)))) p.1 p.2))
        ?hids ?hetT ?e1 ?e2 ?e3 ?e4 ?e5 ?hX ?hcl1 ?hcl2
      case e1 => exact rfl
      case e2 => exact rfl
      case e3 => exact rfl
      case e4 => exact rfl
      case e5 => exact rfl
      case hids =>
        intro e
        simp only [List.mem_map, Prod.mk.injEq]
        constructor
        · rintro ⟨q, hq, rfl⟩; exact ⟨q.2.1, q, hq, rfl, rfl⟩
        · rintro ⟨t', q, hq, h1, -⟩; exact ⟨q, hq, h1⟩
      case hetT =>
        intro e t' hmem
        simp only [List.mem_map, Prod.mk.injEq] at hmem
        obtain ⟨q, hq, h1, h2⟩ := hmem
        obtain ⟨i, tn0, x, h0, hx, rfl⟩ := (implAll_mem g.relMs dn ex q).1 hq
        have := (hg.ep i tn0 h0 x (collectImplicit_sub _ _ _ x hx)).2
        simp only at h1 h2
        rw [← h1, ← h2]; exact this
      case hX => intro _ _ _ _ _ _ hh; exact hh
      case hcl1 =>
        intro t0 tn0 x h0 hx hs hnx hcand
        have hrem : remainingEdge (delMs g.relMs ((implAll g.relMs dn ex).map (fun r => (r.1, r.2.1)))) x.1 x.2.1 = true := by
          obtain ⟨T, hT, hxT⟩ := delMs_mem g.relMs _ t0 tn0 h0 x hx hs
          exact (remainingEdge_iff _ _ _).2 ⟨T, hT, x, hxT, rfl, rfl⟩
        rw [List.mem_filter] at hcand
        have := hcand.2
        simp only [hrem, Bool.not_true, Bool.or_false, decide_eq_true_eq] at this
        exact hnx this
      case hcl2 =>
        intro t0 tn0 x h0 hx hs
        simp only [List.mem_map, Prod.mk.injEq] at hs
        obtain ⟨q, hq, h1, h2⟩ := hs
        obtain ⟨i, tn1, y, h1', hy, rfl⟩ := (implAll_mem g.relMs dn ex q).1 hq
        simp only at h1 h2
        have hi : i = t0 := h2
        subst hi
        have hty := hg.ep i tn1 h1' y (collectImplicit_sub _ _ _ y hy)
        have hepx := hg.ep i tn0 h0 x hx
        have hpair : (y.1, y.2.1) = (x.1, x.2.1) := by
          have := hty.1
          rw [h1, hepx.1] at this
          have := Option.some.inj this
          exact this.symm
        by_cases hrem : remainingEdge (delMs g.relMs ((implAll g.relMs dn ex).map (fun r => (r.1, r.2.1)))) x.1 x.2.1 = true
        · exact Or.inr hrem
        · left
          rw [List.mem_filter]
          refine ⟨List.mem_map.2 ⟨_, hq, hpair⟩, ?_⟩
          simp only [Bool.not_eq_true] at hrem
          simp [hrem]

/-! ### One commit's deletes -/

/-- `Pending::commit`'s edge deletes: `delete_implicit_edges(deleted_nodes, explicit_rels)` (only
when nodes are deleted), then `delete_relationships(explicit_rels)` (`deleteRels` of an empty set
is the identity, as the Rust skips it). -/
def commitDeletes (O : IdSpaceOps) (g : G V) (dn ex : List Nat) : Except String (G V) :=
  match (if dn = [] then Except.ok (g, []) else deleteImplicit O g dn ex) with
  | .error e => .error e
  | .ok (gi, _) =>
    match deleteRels O gi ex with
    | .error e => .error e
    | .ok (gr, _) => .ok gr

/-- **A commit's deletes keep `GInv`**: the adjacency pair of two deleted nodes goes in the
implicit pass while an explicit edge between them is still in its tensor, and the explicit pass
removes that edge, so after both the matrix is exact again. -/
theorem GInv_commitDeletes (O : IdSpaceOps) (g r : G V) (dn ex : List Nat) (hg : GInv g)
    (h : commitDeletes O g dn ex = .ok r) : GInv r := by
  unfold commitDeletes at h
  by_cases hdn : dn = []
  · simp only [hdn, ite_true] at h
    split at h
    · cases h
    · rename_i gr out hr
      cases h
      exact GInvX_deleteRels O g r ex out (fun _ => False) (GInvX_of_GInv g _ hg)
        (fun t ht x hx hh => hh.elim) (by simpa using hr)
  · simp only [hdn, ite_false] at h
    cases hI : deleteImplicit O g dn ex with
    | error e => simp [hI] at h
    | ok p =>
      obtain ⟨gi, out⟩ := p
      simp only [hI] at h
      cases hR : deleteRels O gi ex with
      | error e => simp [hR] at h
      | ok q =>
        obtain ⟨gr, out2⟩ := q
        simp only [hR] at h
        cases h
        obtain ⟨hX, hcov⟩ := GInvX_deleteImplicit O g gi dn ex out hg hI
        exact GInvX_deleteRels O gi r ex out2 _ hX
          (fun t ht x hx hh => hcov t ht x hx (Or.inl hh.1)) hR

/-! ### Restoring from an RDB -/

theorem GInv_regrow2 (g g' : G V) (hx : AdjExact g)
    (hep : ∀ t tn, g.relMs[t]? = some tn → ∀ x ∈ tn,
      g.endpoints x.2.2 = some (x.1, x.2.1) ∧ g.relTypes x.2.2 = some t)
    (hr : g'.relMs = g.relMs) (he : g'.endpoints = g.endpoints) (ht : g'.relTypes = g.relTypes)
    (hc : g.adj.nr ≤ g'.nodeCap)
    (ha : g'.adj = g.adj.resize g'.nodeCap g'.nodeCap) : GInv g' := by
  obtain ⟨h1, h2⟩ := hx
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · intro s d
    rw [ha, hr]
    simp only [Mat.resize, List.mem_filter, decide_eq_true_eq]
    rw [h1 s d]
    constructor
    · exact fun hh => hh.1
    · intro hh
      refine ⟨hh, ?_⟩
      obtain ⟨t, ht, e, he, rfl, rfl⟩ := hh
      have := h2 t ht e he
      omega
  · intro t ht e he
    rw [hr] at ht
    rw [ha]
    simp only [Mat.resize]
    have := h2 t ht e he
    omega
  · rw [ha]; simp [Mat.resize]
  · rw [hr, he, ht]; exact hep

/-- **A load keeps `GInv` if the decoded graph has the exactness it relies on.** `restore` takes
the adjacency matrix as decoded (nothing compares it with the tensors): that is the trusted
part. Given it, `rebuild_derived_matrices` (which resizes the node matrices to
`max(node_cap, saved)`, never below the decoded dimensions) leaves a graph with the full
invariant, including `dim`. -/
theorem GInv_rebuildNodeMs (g : G V) (hx : AdjExact g)
    (hep : ∀ t tn, g.relMs[t]? = some tn → ∀ x ∈ tn,
      g.endpoints x.2.2 = some (x.1, x.2.1) ∧ g.relTypes x.2.2 = some t) :
    GInv (rebuildNodeMs g) := by
  have h1 : g.adj.nr ≤ savedDim g := le_maxL (by simp)
  have h2 : g.adj.nc ≤ savedDim g := le_maxL (by simp)
  exact GInv_regrow2 g _ hx hep rfl rfl rfl (by simp only [rebuildNodeMs, resizeNodeMs]; omega) rfl

/-! ### Every query-built graph -/

theorem TInv_resize (chunk : Nat) (hc : 0 < chunk) (g : G V) (h : TInv g) : TInv (resize chunk hc g) := by
  obtain ⟨-, -, -, k4, k5⟩ := resize_keeps chunk hc g
  simp only [TInv] at h ⊢; rw [k4, k5]; exact h

theorem TInv_createNodes (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g r : G V)
    (nodes : List Nat) (h : TInv g) (hok : createNodes O chunk hc g nodes = .ok r) : TInv r := by
  unfold createNodes at hok
  split at hok
  · cases hok
  · cases hok
    apply TInv_resize
    unfold mnl2
    split
    · split
      · simpa [TInv, resizeNodeMs, setNodeIds] using h
      · simpa [TInv, setNodeIds] using h
    · simpa [TInv, setNodeIds] using h

theorem TInv_deleteRels (O : IdSpaceOps) (g r : G V) (rels : List Nat)
    (out : List (Nat × Nat × Nat × Nat)) (h : TInv g) (hok : deleteRels O g rels = .ok (r, out)) : TInv r := by
  unfold deleteRels at hok
  split at hok
  · cases hok; exact h
  · simp only at hok
    split at hok
    · cases hok
    · cases hok
      simpa [TInv, setRelIds, List.length_mapIdx] using h

theorem TInv_commitDeletes (O : IdSpaceOps) (g r : G V) (dn ex : List Nat) (h : TInv g)
    (hok : commitDeletes O g dn ex = .ok r) : TInv r := by
  unfold commitDeletes at hok
  by_cases hdn : dn = []
  · simp only [hdn, ite_true] at hok
    split at hok
    · cases hok
    · rename_i gr out hr
      cases hok
      exact TInv_deleteRels O g r ex out h (by simpa using hr)
  · simp only [hdn, ite_false] at hok
    cases hI : deleteImplicit O g dn ex with
    | error e => simp [hI] at hok
    | ok p =>
      obtain ⟨gi, out⟩ := p
      simp only [hI] at hok
      have hTi : TInv gi := by
        unfold deleteImplicit at hI
        split at hI
        · cases hI; exact h
        · simp only at hI
          split at hI
          · cases hI
          · cases hI
            simpa [TInv, setRelIds, List.length_mapIdx] using h
      cases hR : deleteRels O gi ex with
      | error e => simp [hR] at hok
      | ok q =>
        obtain ⟨gr, out2⟩ := q
        simp only [hR] at hok
        cases hok
        exact TInv_deleteRels O gi r ex out2 hTi hR

/-- `delete_nodes` touches neither the adjacency matrix nor a tensor nor the endpoint index. -/
theorem deleteNodes_fields (O : IdSpaceOps) (g r : G V) (dn : List Nat) (pairs : List (Nat × Nat))
    (h : deleteNodes O g dn = .ok (r, pairs)) :
    r.adj = g.adj ∧ r.nodeCap = g.nodeCap ∧ r.relMs = g.relMs ∧ r.endpoints = g.endpoints ∧
    r.relTypes = g.relTypes ∧ r.types = g.types := by
  unfold deleteNodes at h
  split at h
  · cases h
  · cases h
    simp [removeLabels, setNodeIds]

theorem GInv_deleteNodes (O : IdSpaceOps) (g r : G V) (dn : List Nat) (pairs : List (Nat × Nat))
    (hg : GInv g) (h : deleteNodes O g dn = .ok (r, pairs)) : GInv r := by
  obtain ⟨a, b, c, d, e, -⟩ := deleteNodes_fields O g r dn pairs h
  exact GInv_same g r hg a b c d e

/-- The graphs a sequence of the engine's mutators builds from `Graph::new`. The premises on a
step are the caller contracts named at `GInv_createRelsBulk`. -/
inductive Built (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) : G V → Prop
  | new (n e v : Nat) (name : String) : Built O chunk hc (newG n e v name)
  | nodes (g r : G V) (ns : List Nat) : Built O chunk hc g →
      createNodes O chunk hc g ns = .ok r → Built O chunk hc r
  | rels (g r : G V) (ty : String) (srcs dsts ids : List Nat) : Built O chunk hc g →
      (∀ y ∈ srcs.zip (dsts.zip ids), y.1 < g.nodeCap ∧ y.2.1 < g.nodeCap) →
      (∀ t ∈ g.relMs, ∀ x ∈ t, x.2.2 ∉ ids) →
      createRelsBulk O chunk hc g ty srcs dsts ids = .ok r → Built O chunk hc r
  | delNodes (g r : G V) (dn : List Nat) (pairs : List (Nat × Nat)) : Built O chunk hc g →
      deleteNodes O g dn = .ok (r, pairs) → Built O chunk hc r
  | del (g r : G V) (dn ex : List Nat) : Built O chunk hc g →
      commitDeletes O g dn ex = .ok r → Built O chunk hc r

/-- **Every graph built by the engine's mutators has `GInv`**, so
`first_node_with_relationships` returns the lowest node of the set with a relationship in either
direction (`firstNodeWithRels_spec_inv`). -/
theorem Built_inv (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g : G V)
    (hb : Built O chunk hc g) : GInv g ∧ TInv g := by
  induction hb with
  | new n e v name => exact ⟨GInv_newG n e v name, by simp [TInv, newG]⟩
  | nodes g r ns _ hok ih => exact ⟨GInv_createNodes O chunk hc g r ns ih.1 hok, TInv_createNodes O chunk hc g r ns ih.2 hok⟩
  | rels g r ty srcs dsts ids _ hbd hfr hok ih =>
    exact GInv_createRelsBulk O chunk hc g r ty srcs dsts ids ih.1 ih.2 hbd hfr hok
  | delNodes g r dn pairs _ hok ih =>
    obtain ⟨a, b, c, d, e, f⟩ := deleteNodes_fields O g r dn pairs hok
    exact ⟨GInv_deleteNodes O g r dn pairs ih.1 hok, by simpa [TInv, c, f] using ih.2⟩
  | del g r dn ex _ hok ih =>
    exact ⟨GInv_commitDeletes O g r dn ex ih.1 hok, TInv_commitDeletes O g r dn ex ih.2 hok⟩

/-! ## The adjacency transpose (`adjacency_matrix_t`)

The untyped incoming hop reads one row of `adjacency_matrix_t` (`build_transposed_iter`). `AdjT`
says it is the transpose of the adjacency matrix: `Graph::new` starts both empty, `connect_pairs` /
`disconnect_pairs` set and clear each pair in both (the one-by-one and the mask paths alike),
`resize_node_matrices` resizes both to `node_cap × node_cap`, and after a load
`rebuild_derived_matrices` rebuilds it from the adjacency matrix, so it holds there with no
hypothesis on the decoded graph. -/

-- `AdjT` and `adjT_mem` are in FirstRel.lean (`first_node_with_relationships` reads the transpose).

theorem AdjT_newG (n e v : Nat) (name : String) : AdjT (newG n e v name : G V) :=
  Mat.IsT_empty n n

theorem AdjT_resizeNodeMs (g : G V) (h : AdjT g) : AdjT (resizeNodeMs g) :=
  Mat.IsT_resize g.adjT g.adj g.nodeCap g.nodeCap h

theorem AdjT_resize (chunk : Nat) (hc : 0 < chunk) (g : G V) (h : AdjT g) :
    AdjT (resize chunk hc g) := by
  have key := AdjT_resizeNodeMs ({ g with nodeCap := growCap chunk g.nodeCap g.nodeCount hc } : G V) h
  simp only [resize]
  (repeat' split) <;> first | exact key | exact h

theorem AdjT_growForNodes (chunk : Nat) (hc : 0 < chunk) (g : G V) (nodes : List Nat) (h : AdjT g) :
    AdjT (growForNodes chunk hc g nodes) := by
  apply AdjT_resize
  unfold mnl2
  split
  · split
    · exact AdjT_resizeNodeMs _ h
    · exact h
  · exact h

theorem AdjT_createNodes (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g r : G V)
    (nodes : List Nat) (h : AdjT g) (hok : createNodes O chunk hc g nodes = .ok r) : AdjT r := by
  unfold createNodes at hok
  split at hok
  · cases hok
  · cases hok
    exact AdjT_growForNodes chunk hc _ nodes h

theorem AdjT_getRelMatMut (chunk : Nat) (hc : 0 < chunk) (g : G V) (s : String) (h : AdjT g) :
    AdjT (getRelMatMut chunk hc g s).1 := by
  by_cases hm : s ∈ g.types
  · simp only [getRelMatMut, hm, ite_true]; exact h
  · simp only [getRelMatMut, hm, ite_false]
    exact AdjT_resize chunk hc _ h

theorem AdjT_createCore (g4 : G V) (es : List (Nat × Nat × Nat)) (ids : List Nat) (slot t : Nat)
    (h4 : AdjT g4) :
    AdjT ({ g4 with
      relMs := g4.relMs.modify t (· ++ es)
      endpoints := fun x => match es.find? (·.2.2 == x) with
        | some y => some (y.1, y.2.1) | none => g4.endpoints x
      adj := es.foldl (fun m y => m.set y.1 y.2.1) g4.adj
      adjT := es.foldl (fun m y => m.set y.2.1 y.1) g4.adjT
      relTypes := fun x => if x ∈ ids then some slot else g4.relTypes x } : G V) :=
  Mat.IsT_foldl_set g4.adjT g4.adj es (fun y => (y.1, y.2.1)) h4

/-- **`create_relationships_bulk` keeps the transpose** (`connect_pairs` sets `(dst, src)` in it
for every `(src, dst)` it sets in the adjacency matrix); no premise on the batch. -/
theorem AdjT_createRelsBulk (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g r : G V) (ty : String)
    (srcs dsts ids : List Nat) (hg : AdjT g)
    (h : createRelsBulk O chunk hc g ty srcs dsts ids = .ok r) : AdjT r := by
  unfold createRelsBulk at h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  rename_i slot _
  split at h
  · cases h
  rename_i sp _
  cases h
  generalize hg2 : (match ids.max? with
      | some m => if m + 1 > (setRelIds g sp).relCap then
          { setRelIds g sp with relCap := growCap chunk (setRelIds g sp).relCap (m + 1) hc } else setRelIds g sp
      | none => setRelIds g sp) = g2
  have h2 : AdjT g2 := by
    rw [← hg2]
    split
    · split <;> exact hg
    · exact hg
  have h4 := AdjT_resize chunk hc _ (AdjT_getRelMatMut chunk hc g2 ty h2)
  have := AdjT_createCore (resize chunk hc (getRelMatMut chunk hc g2 ty).1) (srcs.zip (dsts.zip ids))
    ids slot (getRelMatMut chunk hc g2 ty).2 h4
  subst hg2
  exact this

/-- **`delete_relationships` keeps the transpose** (`disconnect_pairs` clears `(dst, src)` in it for
every `(src, dst)` it clears in the adjacency matrix, through either path). -/
theorem AdjT_deleteRels (O : IdSpaceOps) (g r : G V) (rels : List Nat)
    (out : List (Nat × Nat × Nat × Nat)) (hg : AdjT g) (h : deleteRels O g rels = .ok (r, out)) :
    AdjT r := by
  unfold deleteRels at h
  split at h
  · cases h; exact hg
  · simp only at h
    split at h
    · cases h
    · cases h
      exact Mat.IsT_removePairs _ _ _ _ hg

/-- …and `delete_implicit_edges` keeps it. -/
theorem AdjT_deleteImplicit (O : IdSpaceOps) (g r : G V) (dn ex : List Nat)
    (out : List (Nat × Nat × Nat × Nat)) (hg : AdjT g) (h : deleteImplicit O g dn ex = .ok (r, out)) :
    AdjT r := by
  unfold deleteImplicit at h
  split at h
  · cases h; exact hg
  · simp only at h
    split at h
    · cases h
    · cases h
      exact Mat.IsT_removePairs _ _ _ _ hg

/-- Pairs that lost their last edge leave the transpose too. -/
theorem deleteRels_adjT (O : IdSpaceOps) (g : G V) (rels : List Nat) (r : G V)
    (out : List (Nat × Nat × Nat × Nat))
    (h : deleteRels O g rels = .ok (r, out)) (hw : g.adj.nr = g.nodeCap ∧ g.adj.nc = g.nodeCap)
    (hT : AdjT g) (e t s d : Nat) (hm : (e, t, s, d) ∈ out) (hr : remainingEdge r.relMs s d = false) :
    (d, s) ∉ r.adjT.ents := by
  rw [adjT_mem r (AdjT_deleteRels O g r rels out hT h)]
  exact deleteRels_adj O g rels r out h hw e t s d hm hr

theorem AdjT_commitDeletes (O : IdSpaceOps) (g r : G V) (dn ex : List Nat) (hg : AdjT g)
    (h : commitDeletes O g dn ex = .ok r) : AdjT r := by
  unfold commitDeletes at h
  by_cases hdn : dn = []
  · simp only [hdn, ite_true] at h
    split at h
    · cases h
    · rename_i gr out hr
      cases h
      exact AdjT_deleteRels O g r ex out hg (by simpa using hr)
  · simp only [hdn, ite_false] at h
    cases hI : deleteImplicit O g dn ex with
    | error e => simp [hI] at h
    | ok p =>
      obtain ⟨gi, out⟩ := p
      simp only [hI] at h
      cases hR : deleteRels O gi ex with
      | error e => simp [hR] at h
      | ok q =>
        obtain ⟨gr, out2⟩ := q
        simp only [hR] at h
        cases h
        exact AdjT_deleteRels O gi r ex out2 (AdjT_deleteImplicit O g gi dn ex out hg hI) hR

theorem AdjT_deleteNodes (O : IdSpaceOps) (g r : G V) (dn : List Nat) (pairs : List (Nat × Nat))
    (hg : AdjT g) (h : deleteNodes O g dn = .ok (r, pairs)) : AdjT r := by
  unfold deleteNodes at h
  split at h
  · cases h
  · cases h; exact hg

/-- **After a load the transpose is exact**, whatever was decoded: `rebuild_derived_matrices`
builds it from the resized adjacency matrix. -/
theorem AdjT_rebuildNodeMs (g : G V) : AdjT (rebuildNodeMs g) := Mat.IsT_transpose _

/-- `new_version` dups both matrices. -/
theorem AdjT_newVersion (g : G V) (hg : AdjT g) : AdjT (newVersion g) := hg

/-- **Every graph the engine's mutators build keeps the transpose exact.** -/
theorem Built_adjT (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g : G V)
    (hb : Built O chunk hc g) : AdjT g := by
  induction hb with
  | new n e v name => exact AdjT_newG n e v name
  | nodes g r ns _ hok ih => exact AdjT_createNodes O chunk hc g r ns ih hok
  | rels g r ty srcs dsts ids _ _ _ hok ih => exact AdjT_createRelsBulk O chunk hc g r ty srcs dsts ids ih hok
  | delNodes g r dn pairs _ hok ih => exact AdjT_deleteNodes O g r dn pairs ih hok
  | del g r dn ex _ hok ih => exact AdjT_commitDeletes O g r dn ex ih hok

/-- **For every graph the engine's mutators build, `first_node_with_relationships` returns the
lowest node of the set with a relationship in either direction** (`Built_inv` and `Built_adjT`
discharge both premises of `firstNodeWithRels_spec_inv`). -/
theorem firstNodeWithRels_built (O : IdSpaceOps) (chunk : Nat) (hc : 0 < chunk) (g : G V)
    (hb : Built O chunk hc g) (B : BulkOps g) (nodes : List Nat) (hs : nodes.Pairwise (· < ·)) :
    firstNodeWithRels g B nodes = nodes.find? (hasRel g) :=
  firstNodeWithRels_spec_inv g (Built_inv O chunk hc g hb).1 (Built_adjT O chunk hc g hb) B nodes hs

end GQ
