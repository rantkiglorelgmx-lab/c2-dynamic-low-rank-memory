/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import Mathlib

/-!
# Retrieval failure probability

Margin-event containment, ANN union bounds, and expected recall-loss bounds.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

open MeasureTheory

/-! ## Distributional consequences of the deterministic margin certificate -/

section Events

variable {Query : Type*} [MeasurableSpace Query]

/--
If every retrieval failure is a low-margin query, its probability is bounded
by low-margin mass.
-/
theorem retrieval_failure_measure_le_margin_mass
    (μ : Measure Query) (failure lowMargin : Set Query)
    (hContained : failure ⊆ lowMargin) :
    μ failure ≤ μ lowMargin :=
  measure_mono hContained

/-- Compression and ANN-index failures compose by a union bound, without independence. -/
theorem combined_failure_measure_le
    (μ : Measure Query) (failure lowMargin indexFailure : Set Query)
    (hContained : failure ⊆ lowMargin ∪ indexFailure) :
    μ failure ≤ μ lowMargin + μ indexFailure :=
  (measure_mono hContained).trans (measure_union_le lowMargin indexFailure)

/-- The explicit margin-CDF form of the compression-only probability certificate. -/
theorem compression_failure_le_margin_cdf
    (μ : Measure Query) (margin : Query → ℝ) (ε : ℝ)
    (failure : Set Query)
    (hContained : failure ⊆ {q | margin q ≤ 2 * ε}) :
    μ failure ≤ μ {q | margin q ≤ 2 * ε} :=
  retrieval_failure_measure_le_margin_mass μ failure _ hContained

/--
Any `[0,1]`-valued recall loss that vanishes off the union of low-margin and
index-failure events has expectation at most their total mass.
-/
theorem expected_recall_loss_le_margin_add_index
    (μ : Measure Query) (loss : Query → ENNReal)
    (lowMargin indexFailure : Set Query)
    (hLossOne : ∀ q, loss q ≤ 1)
    (hLossZero : ∀ q, q ∉ lowMargin ∪ indexFailure → loss q = 0) :
    ∫⁻ q, loss q ∂μ ≤ μ lowMargin + μ indexFailure := by
  have hPointwise :
      ∀ q, loss q ≤ (lowMargin ∪ indexFailure).indicator (fun _ ↦ (1 : ENNReal)) q := by
    intro q
    by_cases hq : q ∈ lowMargin ∪ indexFailure
    · simpa [Set.indicator_of_mem hq] using hLossOne q
    · simp [Set.indicator_of_notMem hq, hLossZero q hq]
  calc
    (∫⁻ q, loss q ∂μ) ≤
        ∫⁻ q, (lowMargin ∪ indexFailure).indicator (fun _ ↦ (1 : ENNReal)) q ∂μ :=
      lintegral_mono hPointwise
    _ ≤ μ (lowMargin ∪ indexFailure) := lintegral_indicator_one_le _
    _ ≤ μ lowMargin + μ indexFailure := measure_union_le _ _

end Events

end C2DynamicLowRank
