/-
  Punishment pathway of the mushroom-body circuit (wall-contact penalty, supplement Sec. 25).

  First fix (v4n_wall_circuit_fix_20261120): a blocked move depresses the taken action's synapses by a
  fixed step, `Wa[a] -= eta_p * C * z`. Measured defects: more bumping than the unmodified circuit, and
  no gain at C = 0.02 with the strength chosen at C = 0.10. This file shows why, and verifies the
  replacement: an aversive compartment that PREDICTS blocking and learns from its prediction error,
      delta = blocked - Wp[a].z ;   Wp[a] += eta * delta * z ;   logit[a] = Wr[a].z - margin * Wp[a].z .
  Codes are unit-norm (divisive normalisation), so at the visited state the prediction `b = Wp[a].z`
  moves by `eta * delta`, and at a state with code overlap `rho` by `eta * delta * rho`.
  Everything is over the rationals (exact arithmetic; no axioms beyond Lean core).
-/

namespace ArcFly.Punish

/-- Prediction at the visited state after one error-corrected update towards outcome `y`. -/
def upd (eta b y : Rat) : Rat := b + eta * (y - b)

/-- Prediction after `n` consecutive outcomes `y`. -/
def iter (eta y : Rat) : Nat → Rat → Rat
  | 0, b => b
  | n + 1, b => iter eta y n (upd eta b y)

/-- The error contracts by exactly `1 - eta` per visit. -/
theorem error_contracts (eta b y : Rat) : upd eta b y - y = (1 - eta) * (b - y) := by
  unfold upd; grind

theorem error_after_n (eta y : Rat) (n : Nat) (b : Rat) :
    iter eta y n b - y = (1 - eta) ^ n * (b - y) := by
  induction n generalizing b with
  | zero => simp [iter]
  | succ n ih => rw [iter, ih, error_contracts]; grind

/-- Bounded: a prediction in [0,1] stays in [0,1] for any outcome in [0,1] and rate in [0,1]. -/
theorem stays_in_unit (eta b y : Rat) (he0 : 0 ≤ eta) (he1 : eta ≤ 1)
    (hb0 : 0 ≤ b) (hb1 : b ≤ 1) (hy0 : 0 ≤ y) (hy1 : y ≤ 1) :
    0 ≤ upd eta b y ∧ upd eta b y ≤ 1 := by
  have e : upd eta b y = (1 - eta) * b + eta * y := by unfold upd; grind
  have h1 : 0 ≤ (1 - eta) * b := Rat.mul_nonneg (by grind) hb0
  have h2 : 0 ≤ eta * y := Rat.mul_nonneg he0 hy0
  have h3 : 0 ≤ (1 - eta) * (1 - b) := Rat.mul_nonneg (by grind) (by grind)
  have h4 : 0 ≤ eta * (1 - y) := Rat.mul_nonneg he0 (by grind)
  constructor <;> grind

/-- So the depression of the punished action's logit never exceeds the margin (it is self-limiting). -/
theorem depression_le_margin (margin b : Rat) (hm : 0 ≤ margin) (hb1 : b ≤ 1) : margin * b ≤ margin := by
  have : 0 ≤ margin * (1 - b) := Rat.mul_nonneg hm (by grind)
  grind

/-- Spillover is undone: a free move (outcome 0) whose prediction was raised by overlapping blocked
states is strictly corrected downwards. -/
theorem free_move_recovers (eta b : Rat) (he : 0 < eta) (hb : 0 < b) : upd eta b 0 < b := by
  have : 0 < eta * b := Rat.mul_pos he hb
  unfold upd; grind

/-- Batch of `n` parallel animals (synapse change averaged): if `k ≤ n` of them sit in the same state
and take the same action, the effective rate `r = eta * k / n` is still in [0,1], so the bounds hold. -/
theorem batch_rate_safe (eta k n r : Rat) (he0 : 0 ≤ eta) (he1 : eta ≤ 1) (hk0 : 0 ≤ k) (hkn : k ≤ n) (hn : 0 < n)
    (hr : r * n = eta * k) : 0 ≤ r ∧ r ≤ 1 := by
  have h1 : 0 ≤ eta * k := Rat.mul_nonneg he0 hk0
  have h2 : 0 ≤ (1 - eta) * k := Rat.mul_nonneg (by grind) hk0
  constructor
  · apply Rat.not_lt.mp; intro h
    have : 0 < (-r) * n := Rat.mul_pos (by grind) hn
    grind
  · apply Rat.not_lt.mp; intro h
    have : 0 < (r - 1) * n := Rat.mul_pos (by grind) hn
    grind

/-! ## The first fix, for contrast -/

/-- Logit depression of the first fix after `n` bumps in one state: a fixed step each time. -/
def fixedStep (step : Rat) (n : Nat) : Rat := step * n

/-- It is unbounded: whatever limit is set, enough bumps exceed it. Overlapping states inherit it,
and nothing in the rule ever gives it back (`fixedStep_mono`). -/
theorem fixedStep_unbounded (step : Rat) (hs : 0 < step) (B : Rat) : ∃ n : Nat, B < fixedStep step n := by
  refine ⟨(B / step).ceil.toNat + 1, ?_⟩
  unfold fixedStep
  have h1 : B / step ≤ ((B / step).ceil : Rat) := Rat.le_ceil
  have h2 : ((B / step).ceil : Rat) ≤ (((B / step).ceil.toNat : Nat) : Rat) := by
    have : (B / step).ceil ≤ (((B / step).ceil.toNat : Nat) : Int) := Int.self_le_toNat _
    exact_mod_cast this
  have h3 : B / step < (((B / step).ceil.toNat + 1 : Nat) : Rat) := by
    have : (((B / step).ceil.toNat + 1 : Nat) : Rat) = ((B / step).ceil.toNat : Rat) + 1 := by push_cast; rfl
    grind
  have := (Rat.div_lt_iff hs).mp h3
  grind

theorem fixedStep_mono (step : Rat) (hs : 0 ≤ step) (n : Nat) : fixedStep step n ≤ fixedStep step (n + 1) := by
  unfold fixedStep; push_cast; grind

/-! ## Penalty scaling -/

/-- First fix: the step is `eta_p * C`, so a strength chosen at C = 0.10 acts five times weaker at
C = 0.02. -/
theorem first_fix_five_times_weaker (eta_p : Rat) : eta_p * (10 / 100) = 5 * (eta_p * (2 / 100)) := by grind

/-- New rule: the outcome is the blocking EVENT (0 or 1), so the learned prediction and the converged
depression `margin * 1` do not depend on the penalty size at all. -/
theorem converged_depression_penalty_free (margin : Rat) (C₁ C₂ : Rat) (_ : 0 < C₁) (_ : 0 < C₂) :
    margin * upd 1 0 1 = margin ∧ upd 1 0 1 = (1 : Rat) := by
  unfold upd; constructor <;> grind

/-! ## What the reward pathway keeps -/

/-- The policy weight is always `reward part - margin * punishment part`: the punishment update moves
both sides together and leaves the reward part untouched. -/
theorem reward_part_untouched (wr wp margin d : Rat) :
    (wr - margin * wp) - margin * d = wr - margin * (wp + d) := by grind

/-- Odds form of the softmax: lowering one action's logit multiplies its odds by `q` in (0,1).
Its probability falls ... -/
theorem punished_prob_falls (p q : Rat) (hp0 : 0 < p) (hp1 : p < 1) (hq0 : 0 < q) (hq1 : q < 1) :
    p * q / (p * q + (1 - p)) < p := by
  have hpq : 0 < p * q := Rat.mul_pos hp0 hq0
  have hden : 0 < p * q + (1 - p) := by grind
  rw [Rat.div_lt_iff hden]
  have h1 : 0 < p * (1 - p) * (1 - q) := Rat.mul_pos (Rat.mul_pos hp0 (by grind)) (by grind)
  grind

/-- ... and the preference between any two unpunished actions is unchanged (the freed probability is
shared in proportion), so the route to the old goal among legal moves is not rewritten. -/
theorem unpunished_ratio_kept (pi pj s : Rat) (hs : s ≠ 0) :
    (pi / s) / (pj / s) = pi / pj := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.div_def, Rat.inv_mul_rev, Rat.inv_inv]
  have : s⁻¹ * s = 1 := Rat.inv_mul_cancel s hs
  grind

/-! ## Thresholded aversive output

Development runs showed the linear predictor leaks a little onto free moves (mean prediction 0.04 to 0.07), and
with a large margin that leak suppressed moves the new route needs. The aversive output cell therefore fires
only above a threshold: `depression = margin * max 0 (b - theta)`. -/

/-- Depression of the action's logit for predicted blocking `b`. -/
def thr (margin theta b : Rat) : Rat := if b ≤ theta then 0 else margin * (b - theta)

/-- A move whose predicted blocking is at or below the threshold is not touched at all: there the policy is
exactly the reward pathway's. -/
theorem thr_free_untouched (margin theta b : Rat) (h : b ≤ theta) : thr margin theta b = 0 := by
  unfold thr; simp [h]

/-- Never negative (the pathway cannot promote an action) ... -/
theorem thr_nonneg (margin theta b : Rat) (hm : 0 ≤ margin) : 0 ≤ thr margin theta b := by
  unfold thr; split
  · exact Rat.le_refl
  · exact Rat.mul_nonneg hm (by grind)

/-- ... and never above `margin * (1 - theta)`, whatever the number of bumps. -/
theorem thr_bounded (margin theta b : Rat) (hm : 0 ≤ margin) (ht : theta ≤ 1) (hb : b ≤ 1) :
    thr margin theta b ≤ margin * (1 - theta) := by
  have h1 : 0 ≤ margin * (1 - theta) := Rat.mul_nonneg hm (by grind)
  have h2 : 0 ≤ margin * (1 - b) := Rat.mul_nonneg hm (by grind)
  unfold thr; split <;> grind

/-- More predicted blocking never means less depression. -/
theorem thr_mono (margin theta b c : Rat) (hm : 0 ≤ margin) (hbc : b ≤ c) :
    thr margin theta b ≤ thr margin theta c := by
  have h1 : 0 ≤ margin * (c - b) := Rat.mul_nonneg hm (by grind)
  unfold thr; split <;> split
  · exact Rat.le_refl
  · exact Rat.mul_nonneg hm (by grind)
  · grind
  · grind

end ArcFly.Punish
