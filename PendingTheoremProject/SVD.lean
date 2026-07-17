/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import Mathlib.Analysis.InnerProductSpace.SingularValues
import PendingTheoremProject.Screening

/-!
# Singular-value screening for a certified truncated SVD

This file connects Mathlib's actual `LinearMap.singularValues` sequence to the
rowwise C2 screen.  A `TruncatedSVDResidualCertificate` records the finite
coordinate identities supplied by an SVD: unit-energy singular-vector columns,
row coefficient energy at most one, and the exact squared residual expansion.
The main theorems derive, rather than assume, the tail-energy identity, its RMS
lower bound, the `σ_(r+1)` row upper bound, and the necessary rowwise screen.
-/

set_option autoImplicit false

open Module

namespace C2DynamicLowRank

section TruncatedSVD

variable {Item E F : Type*} [Fintype Item]
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- The zero-indexed modes discarded by a rank-`r` truncation in dimension `d`. -/
def svdTailIndices (r d : ℕ) : Finset ℕ := Finset.Ico r d

/-- Sum of squared Mathlib singular values discarded by rank `r`. -/
noncomputable def singularTailEnergy (A : E →ₗ[ℝ] F) (r d : ℕ) : ℝ :=
  ∑ j ∈ svdTailIndices r d, (A.singularValues j) ^ 2

/--
Finite coordinate certificate for the residual of a truncated SVD.

`coefficient i j` is the `i`th coordinate of the left singular vector for
mode `j`.  The two energy fields are the finite orthonormal-column identities
needed by the screening proof.  `residual_sq` is the standard truncated-SVD
coordinate expansion for each row residual.
-/
structure TruncatedSVDResidualCertificate
    (A : E →ₗ[ℝ] F) (r d : ℕ) (residual : Item → E) where
  dimension_eq : finrank ℝ E = d
  rank_le_dimension : r ≤ d
  coefficient : Item → ℕ → ℝ
  residual_sq : ∀ i,
    ‖residual i‖ ^ 2 =
      ∑ j ∈ svdTailIndices r d, (A.singularValues j) ^ 2 * coefficient i j ^ 2
  column_unit : ∀ j ∈ svdTailIndices r d, ∑ i, coefficient i j ^ 2 = 1
  row_tail_energy_le_one : ∀ i, ∑ j ∈ svdTailIndices r d, coefficient i j ^ 2 ≤ 1

variable {A : E →ₗ[ℝ] F} {r d : ℕ} {residual : Item → E}

/-- The Frobenius residual energy of a certified truncated SVD is its singular-value tail. -/
theorem truncated_svd_residual_energy_eq_tail
    (certificate : TruncatedSVDResidualCertificate A r d residual) :
    (∑ i, ‖residual i‖ ^ 2) = singularTailEnergy A r d := by
  rw [singularTailEnergy]
  calc
    (∑ i, ‖residual i‖ ^ 2) =
        ∑ i, ∑ j ∈ svdTailIndices r d,
          (A.singularValues j) ^ 2 * certificate.coefficient i j ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      exact certificate.residual_sq i
    _ = ∑ j ∈ svdTailIndices r d,
          ∑ i, (A.singularValues j) ^ 2 * certificate.coefficient i j ^ 2 := by
      rw [Finset.sum_comm]
    _ = ∑ j ∈ svdTailIndices r d, (A.singularValues j) ^ 2 := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [← Finset.mul_sum, certificate.column_unit j hj, mul_one]

/-- Singular-tail energy is nonnegative. -/
theorem singularTailEnergy_nonneg (A : E →ₗ[ℝ] F) (r d : ℕ) :
    0 ≤ singularTailEnergy A r d := by
  apply Finset.sum_nonneg
  intro j _
  positivity

/--
Full lower screening bound for the certified truncated SVD: some row is at
least the RMS singular-tail energy.
-/
theorem truncated_svd_rms_lower_bound [Nonempty Item]
    (certificate : TruncatedSVDResidualCertificate A r d residual) :
    ∃ i, Real.sqrt (singularTailEnergy A r d / Fintype.card Item) ≤ ‖residual i‖ := by
  have hCard : (Fintype.card Item : ℝ) ≠ 0 := by positivity
  have hAverageSum :
      ∑ _i : Item, singularTailEnergy A r d / Fintype.card Item ≤
        ∑ i, ‖residual i‖ ^ 2 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      truncated_svd_residual_energy_eq_tail certificate]
    field_simp
    rfl
  obtain ⟨i, _hi, hi⟩ :=
    Finset.exists_le_of_sum_le (s := (Finset.univ : Finset Item)) Finset.univ_nonempty hAverageSum
  refine ⟨i, ?_⟩
  have hAverageNonneg : 0 ≤ singularTailEnergy A r d / Fintype.card Item :=
    div_nonneg (singularTailEnergy_nonneg A r d) (by positivity)
  rw [← sq_le_sq₀ (Real.sqrt_nonneg _) (norm_nonneg _), Real.sq_sqrt hAverageNonneg]
  exact hi

/-- Every certified truncated-SVD row residual is at most `σ_(r+1)` (zero-indexed `σ_r`). -/
theorem truncated_svd_row_le_next_singular_value
    (certificate : TruncatedSVDResidualCertificate A r d residual) (i : Item) :
    ‖residual i‖ ≤ A.singularValues r := by
  have hWeighted :
      ∑ j ∈ svdTailIndices r d,
          (A.singularValues j) ^ 2 * certificate.coefficient i j ^ 2 ≤
        ∑ j ∈ svdTailIndices r d,
          (A.singularValues r) ^ 2 * certificate.coefficient i j ^ 2 := by
    apply Finset.sum_le_sum
    intro j hj
    have hrj : r ≤ j := (Finset.mem_Ico.mp hj).1
    have hσ : A.singularValues j ≤ A.singularValues r := A.singularValues_antitone hrj
    have hSq : (A.singularValues j) ^ 2 ≤ (A.singularValues r) ^ 2 := by
      nlinarith [A.singularValues_nonneg j, A.singularValues_nonneg r]
    exact mul_le_mul_of_nonneg_right hSq (sq_nonneg _)
  have hFactor :
      ∑ j ∈ svdTailIndices r d,
          (A.singularValues r) ^ 2 * certificate.coefficient i j ^ 2 =
        (A.singularValues r) ^ 2 *
          ∑ j ∈ svdTailIndices r d, certificate.coefficient i j ^ 2 := by
    rw [Finset.mul_sum]
  have hUpper : ‖residual i‖ ^ 2 ≤ (A.singularValues r) ^ 2 := by
    rw [certificate.residual_sq i]
    calc
      _ ≤ ∑ j ∈ svdTailIndices r d,
          (A.singularValues r) ^ 2 * certificate.coefficient i j ^ 2 := hWeighted
      _ = (A.singularValues r) ^ 2 *
          ∑ j ∈ svdTailIndices r d, certificate.coefficient i j ^ 2 := hFactor
      _ ≤ (A.singularValues r) ^ 2 := by
        nlinarith [certificate.row_tail_energy_le_one i,
          sq_nonneg (A.singularValues r)]
  rw [← sq_le_sq₀ (norm_nonneg _) (A.singularValues_nonneg r)]
  exact hUpper

/--
Necessary rowwise screen using the complete singular-value tail.  This is the
Eckart--Young RMS condition specialized to the certified truncated SVD.
-/
theorem singular_tail_rowwise_necessary_condition
    (certificate : TruncatedSVDResidualCertificate A r d residual)
    (ε : ℝ) (hε : 0 ≤ ε) (hRow : ∀ i, ‖residual i‖ ≤ ε) :
    singularTailEnergy A r d ≤ (Fintype.card Item : ℝ) * ε ^ 2 := by
  rw [← truncated_svd_residual_energy_eq_tail certificate]
  exact row_bound_implies_energy_bound residual ε hε hRow

/-- A tail above `N ε²` constructively refutes the truncated-SVD row certificate. -/
theorem singular_tail_screening_refutes_row_bound
    (certificate : TruncatedSVDResidualCertificate A r d residual)
    (ε : ℝ) (hε : 0 ≤ ε)
    (hTail : (Fintype.card Item : ℝ) * ε ^ 2 < singularTailEnergy A r d) :
    ∃ i, ε < ‖residual i‖ := by
  apply energy_screening_refutes_row_bound residual ε hε
  rw [← truncated_svd_residual_energy_eq_tail certificate] at hTail
  exact hTail

end TruncatedSVD

end C2DynamicLowRank
