/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import Mathlib

/-!
# Dynamic drift

Cumulative projector-drift bounds and an unconditional local-drift refuter.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

/-! ## Cumulative drift, and why a local drift bound is insufficient -/

section PathBound

variable {E : Type*} [NormedAddCommGroup E]

/-- Distance to the current reconstruction is bounded by initial error plus the full path length. -/
theorem residual_le_initial_add_path
    (item : E) (state : ℕ → E) (i t : ℕ) (hit : i ≤ t) :
    ‖item - state t‖ ≤
      ‖item - state i‖ + ∑ s ∈ Finset.Ico i t, ‖state s - state (s + 1)‖ := by
  induction t, hit using Nat.le_induction with
  | base => simp
  | @succ t hit ih =>
      calc
        ‖item - state (t + 1)‖ ≤
            ‖item - state t‖ + ‖state t - state (t + 1)‖ := by
          rw [show item - state (t + 1) =
            (item - state t) + (state t - state (t + 1)) by abel]
          exact norm_add_le _ _
        _ ≤ (‖item - state i‖ +
              ∑ s ∈ Finset.Ico i t, ‖state s - state (s + 1)‖) +
              ‖state t - state (t + 1)‖ := add_le_add ih le_rfl
        _ = ‖item - state i‖ +
              ∑ s ∈ Finset.Ico i (t + 1), ‖state s - state (s + 1)‖ := by
          rw [Finset.sum_Ico_succ_top hit]
          ring

/-- A uniform local step bound accumulates linearly over the retention window. -/
theorem residual_le_initial_add_window
    (item : E) (state : ℕ → E) (i t : ℕ) (hit : i ≤ t)
    (ε₀ ν : ℝ)
    (hInitial : ‖item - state i‖ ≤ ε₀)
    (hStep : ∀ s ∈ Finset.Ico i t, ‖state s - state (s + 1)‖ ≤ ν) :
    ‖item - state t‖ ≤ ε₀ + (t - i : ℕ) * ν := by
  have hPath := residual_le_initial_add_path item state i t hit
  have hSum :
      (∑ s ∈ Finset.Ico i t, ‖state s - state (s + 1)‖) ≤
        ∑ _s ∈ Finset.Ico i t, ν := by
    exact Finset.sum_le_sum fun s hs ↦ hStep s hs
  calc
    ‖item - state t‖ ≤
        ‖item - state i‖ + ∑ s ∈ Finset.Ico i t, ‖state s - state (s + 1)‖ := hPath
    _ ≤ ε₀ + ∑ _s ∈ Finset.Ico i t, ν := add_le_add hInitial hSum
    _ = ε₀ + (t - i : ℕ) * ν := by simp [Nat.card_Ico, hit]

end PathBound

section ProjectorDrift

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The projector form of the cumulative-drift bound for unit-norm memories. -/
theorem projector_residual_le_cumulative_drift
    (projector : ℕ → E →L[ℝ] E) (item : E)
    (i t : ℕ) (hit : i ≤ t) (ε₀ ν : ℝ)
    (hν : 0 ≤ ν) (hItem : ‖item‖ ≤ 1)
    (hInitial : ‖item - projector i item‖ ≤ ε₀)
    (hDrift : ∀ s ∈ Finset.Ico i t, ‖projector (s + 1) - projector s‖ ≤ ν) :
    ‖item - projector t item‖ ≤ ε₀ + (t - i : ℕ) * ν := by
  apply residual_le_initial_add_window item (fun s ↦ projector s item) i t hit ε₀ ν hInitial
  intro s hs
  have hApply :
      ‖(projector s - projector (s + 1)) item‖ ≤
        ‖projector s - projector (s + 1)‖ * ‖item‖ :=
    ContinuousLinearMap.le_opNorm _ _
  calc
    ‖projector s item - projector (s + 1) item‖ =
        ‖(projector s - projector (s + 1)) item‖ := by simp
    _ ≤ ‖projector s - projector (s + 1)‖ * ‖item‖ := hApply
    _ ≤ ν * 1 := by
      apply mul_le_mul
      · simpa [norm_sub_rev] using hDrift s hs
      · exact hItem
      · exact norm_nonneg _
      · exact hν
    _ = ν := mul_one ν

end ProjectorDrift

/--
For every positive local drift budget there is a scalar state path respecting
that budget at every step while moving beyond every proposed global bound.
Thus a one-step bound alone cannot imply an indefinite-retention guarantee.
-/
theorem bounded_local_drift_can_accumulate_without_bound
    (ν : ℝ) (hν : 0 < ν) :
    ∃ state : ℕ → ℝ,
      (∀ n, |state (n + 1) - state n| ≤ ν) ∧
      ∀ R : ℝ, ∃ n : ℕ, R < state n := by
  refine ⟨fun n ↦ (n : ℝ) * ν, ?_, ?_⟩
  · intro n
    have hEq : ((n + 1 : ℕ) : ℝ) * ν - (n : ℝ) * ν = ν := by
      push_cast
      ring
    rw [hEq, abs_of_pos hν]
  · intro R
    obtain ⟨n, hn⟩ := exists_nat_gt (R / ν)
    refine ⟨n, ?_⟩
    exact (div_lt_iff₀ hν).1 hn

end C2DynamicLowRank
