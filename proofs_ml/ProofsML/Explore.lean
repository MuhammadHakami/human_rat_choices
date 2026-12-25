/-
  Vision4Neuro (2026-12-24): the missing explorer, and the fear that stops the fly.
  Search. V is the set of places already seen. Novelty is a source at every place outside V, the goal map's own wavefront spreads it (Wavefront.lean), and the agent climbs it.
  1. novelty_climb: at any seen place some open neighbour has strictly larger novelty value, as long as the wave reaches the agent (some unseen place is reachable).
  2. leg_ends_somewhere_new: climbing reaches an unseen place within |S| moves.
  3. explorer_finds: whatever the goal, the search stands on it after at most |S| · (number of unseen places) moves. No layout, view or remembered goal appears: the explorer cannot miss a reachable goal.
     Compare Loops.trapped_forever: a repeating agent without novelty never finds it.
  Smell. Food of strength A and a decoy of strength B fall off by γ per cell (0 < γ < 1); the fly scores a cell by A γ^food − B γ^decoy.
  4. fear_turns_back: a step that comes one cell closer to both smells lowers the score exactly when the decoy smells stronger here than the food (A γ^f < B γ^d): the fly turns back.
  5. fear_off_climbs: without the decoy term every step toward the food raises the score.
  Standard axioms only.
-/
import ProofsML.Wavefront

open Finset

theorem novelty_climb {S : Type*} [DecidableEq S] (V : Finset S) (v : S → ℝ) (N : S → Set S) (γ : ℝ) (hγ0 : 0 < γ) (hγ1 : γ < 1)
    (hrec : ∀ x, (if x ∈ V then (0 : ℝ) else 1) < v x → ∃ y ∈ N x, v x = γ * v y) (x : S) (hx : x ∈ V) (hv : 0 < v x) :
    ∃ y ∈ N x, v x < v y :=
  wave_ascent v (fun x => if x ∈ V then (0 : ℝ) else 1) N γ hγ0 hγ1 (fun x => by split <;> norm_num) hrec x (by simpa [hx] using hv)

/-- One move of the search: climb the novelty value of the seen set, and mark the place reached as seen. -/
def look {S : Type*} [DecidableEq S] (f : Finset S → S → S) (p : Finset S × S) : Finset S × S := (insert (f p.1 p.2) p.1, f p.1 p.2)

theorem leg_ends_somewhere_new {S : Type*} [Fintype S] [DecidableEq S] (f : Finset S → S → S) (v : Finset S → S → ℝ)
    (climb : ∀ V x, x ∈ V → V ≠ univ → v V x < v V (f V x)) (V : Finset S) (x : S) (hx : x ∈ V) (hV : V ≠ univ) :
    ∃ n, 1 ≤ n ∧ n ≤ Fintype.card S ∧ ∃ y, y ∉ V ∧ (look f)^[n] (V, x) = (insert y V, y) := by
  classical
  -- as long as the walk stays on seen places, the seen set does not change
  have stay : ∀ n, (∀ i, 1 ≤ i → i ≤ n → (f V)^[i] x ∈ V) → (look f)^[n] (V, x) = (V, (f V)^[n] x) := by
    intro n
    induction n with
    | zero => intro _; rfl
    | succ n ih =>
      intro h
      rw [Function.iterate_succ_apply', ih (fun i h1 h2 => h i h1 (by omega)), Function.iterate_succ_apply']
      have := h (n + 1) (by omega) le_rfl
      rw [Function.iterate_succ_apply'] at this
      simp [look, Finset.insert_eq_of_mem this]
  -- it cannot stay on seen places for |S| moves, because the value rises at every one of them
  have out : ∃ n, 1 ≤ n ∧ n ≤ Fintype.card S ∧ (f V)^[n] x ∉ V := by
    by_contra h
    push Not at h
    have mem : ∀ i, i ≤ Fintype.card S → (f V)^[i] x ∈ V := by
      intro i hi
      rcases Nat.eq_zero_or_pos i with h0 | h0
      · subst h0; exact hx
      · exact h i h0 hi
    have mono : ∀ m n, m < n → n ≤ Fintype.card S → v V ((f V)^[m] x) < v V ((f V)^[n] x) := by
      intro m n hmn hn
      induction n with
      | zero => omega
      | succ k ih =>
        have step : v V ((f V)^[k] x) < v V ((f V)^[k + 1] x) := by
          rw [Function.iterate_succ_apply']; exact climb V _ (mem k (by omega)) hV
        rcases Nat.lt_succ_iff_lt_or_eq.mp hmn with h' | h'
        · exact lt_trans (ih h' (by omega)) step
        · subst h'; exact step
    have inj : Function.Injective (fun i : Fin (Fintype.card S + 1) => (f V)^[i.val] x) := by
      intro i j hij
      simp only at hij
      by_contra hne
      have hi := Nat.lt_succ_iff.mp i.isLt
      have hj := Nat.lt_succ_iff.mp j.isLt
      rcases lt_or_gt_of_ne (Fin.val_injective.ne hne) with hl | hl
      · have := mono _ _ hl hj; rw [hij] at this; exact lt_irrefl _ this
      · have := mono _ _ hl hi; rw [hij] at this; exact lt_irrefl _ this
    have := Fintype.card_le_of_injective _ inj
    rw [Fintype.card_fin] at this; omega
  let n := Nat.find out
  have hn := Nat.find_spec out
  have before : ∀ i, 1 ≤ i → i ≤ n - 1 → (f V)^[i] x ∈ V := by
    intro i h1 h2
    by_contra hc
    exact Nat.find_min out (m := i) (by change i < n; omega) ⟨h1, by have : n ≤ Fintype.card S := hn.2.1; omega, hc⟩
  have hn1 : 1 ≤ n := hn.1
  refine ⟨n, hn1, hn.2.1, (f V)^[n] x, hn.2.2, ?_⟩
  obtain ⟨k, hk⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  rw [hk, Function.iterate_succ_apply', stay k (fun i h1 h2 => before i h1 (by omega)), Function.iterate_succ_apply']
  rfl

/-- The explorer cannot miss: any goal is stood on within |S| · (unseen places) moves. -/
theorem explorer_finds {S : Type*} [Fintype S] [DecidableEq S] (f : Finset S → S → S) (v : Finset S → S → ℝ)
    (climb : ∀ V x, x ∈ V → V ≠ univ → v V x < v V (f V x)) (goal : S) :
    ∀ (k : ℕ) (V : Finset S) (x : S), x ∈ V → goal ∉ V → (univ \ V).card = k →
      ∃ n ≤ Fintype.card S * k, ((look f)^[n] (V, x)).2 = goal := by
  intro k
  induction k with
  | zero =>
    intro V x _ hg hk
    have : goal ∈ univ \ V := by simp [hg]
    rw [Finset.card_eq_zero] at hk; rw [hk] at this; simp at this
  | succ k ih =>
    intro V x hx hg hk
    have hV : V ≠ univ := by rintro rfl; exact hg (mem_univ _)
    obtain ⟨n, _, hn, y, hy, he⟩ := leg_ends_somewhere_new f v climb V x hx hV
    by_cases hyg : y = goal
    · exact ⟨n, by nlinarith [Nat.zero_le (Fintype.card S * k)], by rw [he]; exact hyg⟩
    · have hc : (univ \ insert y V).card = k := by
        have h1 : univ \ insert y V = (univ \ V).erase y := by ext z; simp [not_or]
        rw [h1, Finset.card_erase_of_mem (by simp [hy]), hk]; rfl
      obtain ⟨m, hm, hme⟩ := ih (insert y V) y (mem_insert_self _ _) (by simp [hg, Ne.symm hyg]) hc
      refine ⟨m + n, by nlinarith, ?_⟩
      rw [Function.iterate_add_apply, he]; exact hme

/-- How the fly scores a cell f cells from the food and d cells from the decoy. -/
noncomputable def smell (A B γ : ℝ) (f d : ℕ) : ℝ := A * γ ^ f - B * γ ^ d

theorem fear_turns_back (A B γ : ℝ) (_ : 0 < γ) (hγ1 : γ < 1) (f d : ℕ) :
    smell A B γ f d < smell A B γ (f + 1) (d + 1) ↔ A * γ ^ f < B * γ ^ d := by
  have h : smell A B γ (f + 1) (d + 1) - smell A B γ f d = (1 - γ) * (B * γ ^ d - A * γ ^ f) := by simp only [smell, pow_succ]; ring
  constructor
  · intro hlt
    have : 0 < (1 - γ) * (B * γ ^ d - A * γ ^ f) := by linarith
    have := (mul_pos_iff_of_pos_left (by linarith : (0 : ℝ) < 1 - γ)).mp this
    linarith
  · intro hlt
    have := mul_pos (by linarith : (0 : ℝ) < 1 - γ) (by linarith : 0 < B * γ ^ d - A * γ ^ f)
    linarith

theorem fear_off_climbs (A γ : ℝ) (hA : 0 < A) (hγ0 : 0 < γ) (hγ1 : γ < 1) (f d : ℕ) :
    smell A 0 γ (f + 1) d < smell A 0 γ f d := by
  simp only [smell, zero_mul, sub_zero, pow_succ]
  have : 0 < A * γ ^ f := by positivity
  nlinarith
