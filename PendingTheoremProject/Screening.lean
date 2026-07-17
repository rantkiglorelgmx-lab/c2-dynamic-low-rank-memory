/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import Mathlib

/-!
# Static low-rank screening

Rowwise/Frobenius implications and the standard-basis trace obstruction.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

/-! ## Rowwise/Frobenius screening and the standard-basis obstruction -/

section EnergyScreen

variable {Item E : Type*} [Fintype Item]
variable [NormedAddCommGroup E]

/-- A uniform row bound implies the corresponding Frobenius-energy bound. -/
theorem row_bound_implies_energy_bound
    (residual : Item → E) (ε : ℝ) (hε : 0 ≤ ε)
    (hRow : ∀ i, ‖residual i‖ ≤ ε) :
    (∑ i, ‖residual i‖ ^ 2) ≤ (Fintype.card Item : ℝ) * ε ^ 2 := by
  calc
    (∑ i, ‖residual i‖ ^ 2) ≤ ∑ _i : Item, ε ^ 2 := by
      apply Finset.sum_le_sum
      intro i _
      nlinarith [norm_nonneg (residual i), hRow i]
    _ = (Fintype.card Item : ℝ) * ε ^ 2 := by simp

/-- Energy above `N ε²` is a constructive refuter of a claimed rowwise `ε` certificate. -/
theorem energy_screening_refutes_row_bound
    (residual : Item → E) (ε : ℝ) (hε : 0 ≤ ε)
    (hEnergy : (Fintype.card Item : ℝ) * ε ^ 2 < ∑ i, ‖residual i‖ ^ 2) :
    ∃ i, ε < ‖residual i‖ := by
  by_contra h
  push Not at h
  exact (not_lt_of_ge (row_bound_implies_energy_bound residual ε hε h)) hEnergy

/--
Any lower bound on rank-`r` Frobenius error therefore gives an immediate
necessary rowwise screen. The spectral tail from Eckart--Young is one such
lower bound.
-/
theorem energy_lower_bound_implies_rowwise_necessary_condition
    (residual : Item → E) (ε lowerEnergy : ℝ) (hε : 0 ≤ ε)
    (hLower : lowerEnergy ≤ ∑ i, ‖residual i‖ ^ 2)
    (hRow : ∀ i, ‖residual i‖ ≤ ε) :
    lowerEnergy ≤ (Fintype.card Item : ℝ) * ε ^ 2 :=
  hLower.trans (row_bound_implies_energy_bound residual ε hε hRow)

end EnergyScreen

section StandardBasis

/--
Trace/averaging core of the repeated-standard-basis counterexample. If a
rank-`r` projector captures total standard-basis energy `r`, at least one
basis vector has squared residual at least `1 - r/d`.
-/
theorem standard_basis_trace_obstruction
    (d : ℕ) (r : ℝ) (capturedEnergy : Fin d → ℝ)
    (hd : 0 < d)
    (hTrace : ∑ i, capturedEnergy i = r) :
    ∃ i, 1 - r / d ≤ 1 - capturedEnergy i := by
  by_contra h
  push Not at h
  let i0 : Fin d := ⟨0, hd⟩
  have hNonempty : (Finset.univ : Finset (Fin d)).Nonempty :=
    ⟨i0, Finset.mem_univ i0⟩
  have hStrict :
      (∑ i : Fin d, (1 - capturedEnergy i)) <
        ∑ _i : Fin d, (1 - r / d) := by
    exact Finset.sum_lt_sum_of_nonempty hNonempty fun i _ ↦ h i
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul] at hStrict
  rw [hTrace] at hStrict
  have hdReal : (d : ℝ) ≠ 0 := by positivity
  field_simp [hdReal] at hStrict
  exact (lt_irrefl _ hStrict)

/-- Norm form of the standard-basis obstruction. -/
theorem standard_basis_width_lower_bound
    (d : ℕ) (r : ℝ)
    (capturedEnergy residualNorm : Fin d → ℝ)
    (hd : 0 < d) (hrd : r ≤ d)
    (hTrace : ∑ i, capturedEnergy i = r)
    (hResidual : ∀ i, residualNorm i ^ 2 = 1 - capturedEnergy i)
    (hResidualNonneg : ∀ i, 0 ≤ residualNorm i) :
    ∃ i, Real.sqrt (1 - r / d) ≤ residualNorm i := by
  obtain ⟨i, hi⟩ := standard_basis_trace_obstruction d r capturedEnergy hd hTrace
  have hTarget : 0 ≤ 1 - r / d := by
    have hDiv : r / d ≤ 1 := (div_le_one (by positivity)).2 hrd
    linarith
  refine ⟨i, ?_⟩
  rw [← sq_le_sq₀ (Real.sqrt_nonneg _) (hResidualNonneg i), Real.sq_sqrt hTarget,
    hResidual i]
  exact hi

end StandardBasis

end C2DynamicLowRank
