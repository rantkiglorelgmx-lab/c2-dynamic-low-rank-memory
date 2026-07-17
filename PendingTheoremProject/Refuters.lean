/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import PendingTheoremProject.Screening
import PendingTheoremProject.Dynamics

/-!
# Refuters for unrestricted C2

Symmetric-projector standard-basis counterexamples and the rank-zero unit
obstruction.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

noncomputable section

/-! ## Unconditional refuters for the unrestricted reading of C2 -/

/-- Squared Euclidean residual of standard basis vector `eᵢ` under matrix `P`. -/
def projectorResidualEnergy {d : ℕ}
    (P : Matrix (Fin d) (Fin d) ℝ) (i : Fin d) : ℝ :=
  ∑ j, ((if j = i then 1 else 0) - P j i) ^ 2

/-- A symmetric idempotent matrix has standard-basis residual energy `1 - Pᵢᵢ`. -/
theorem projector_residual_energy_eq
    {d : ℕ} (P : Matrix (Fin d) (Fin d) ℝ)
    (hSymm : P.transpose = P) (hIdem : P * P = P) (i : Fin d) :
    projectorResidualEnergy P i = 1 - P i i := by
  classical
  have hSymmEntry : ∀ j, P j i = P i j := by
    intro j
    have h := congrFun (congrFun hSymm i) j
    simpa using h
  have hIdemEntry : (∑ j, P i j * P j i) = P i i := by
    have h := congrFun (congrFun hIdem i) i
    simpa [Matrix.mul_apply] using h
  have hColumnSq : (∑ j, (P j i) ^ 2) = P i i := by
    calc
      (∑ j, (P j i) ^ 2) = ∑ j, P i j * P j i := by
        apply Finset.sum_congr rfl
        intro j _
        rw [hSymmEntry j]
        ring
      _ = P i i := hIdemEntry
  unfold projectorResidualEnergy
  simp only [sub_sq, Finset.sum_sub_distrib, Finset.sum_add_distrib]
  simp [hColumnSq]
  ring

/--
For every rank-`r` orthogonal projector in dimension `d`, one standard basis
memory has squared residual at least `1-r/d`.
-/
theorem orthogonal_projector_standard_basis_obstruction
    (d : ℕ) (P : Matrix (Fin d) (Fin d) ℝ) (r : ℝ)
    (hd : 0 < d)
    (hSymm : P.transpose = P) (hIdem : P * P = P)
    (hTrace : Matrix.trace P = r) :
    ∃ i, 1 - r / d ≤ projectorResidualEnergy P i := by
  have hDiagonal : ∑ i, P i i = r := by
    simpa [Matrix.trace] using hTrace
  obtain ⟨i, hi⟩ := standard_basis_trace_obstruction d r (fun j ↦ P j j) hd hDiagonal
  refine ⟨i, ?_⟩
  rwa [projector_residual_energy_eq P hSymm hIdem i]

/-- At rank ratio at most `1/5`, a standard-basis stream forces squared error at least `4/5`. -/
theorem eighty_percent_rank_forces_large_standard_basis_error
    (d : ℕ) (P : Matrix (Fin d) (Fin d) ℝ) (r : ℝ)
    (hd : 0 < d)
    (hSymm : P.transpose = P) (hIdem : P * P = P)
    (hTrace : Matrix.trace P = r)
    (hRankRatio : r / d ≤ (1 / 5 : ℝ)) :
    ∃ i, (4 / 5 : ℝ) ≤ projectorResidualEnergy P i := by
  obtain ⟨i, hi⟩ :=
    orthogonal_projector_standard_basis_obstruction d P r hd hSymm hIdem hTrace
  exact ⟨i, by linarith⟩

/-- Therefore no sub-`sqrt(4/5)` uniform-error certificate exists at that rank ratio. -/
theorem no_uniform_small_error_at_eighty_percent_rank
    (d : ℕ) (P : Matrix (Fin d) (Fin d) ℝ) (r ε : ℝ)
    (hd : 0 < d)
    (hSymm : P.transpose = P) (hIdem : P * P = P)
    (hTrace : Matrix.trace P = r)
    (hRankRatio : r / d ≤ (1 / 5 : ℝ))
    (hSmall : ε ^ 2 < (4 / 5 : ℝ)) :
    ¬ ∀ i, projectorResidualEnergy P i ≤ ε ^ 2 := by
  obtain ⟨i, hi⟩ :=
    eighty_percent_rank_forces_large_standard_basis_error
      d P r hd hSymm hIdem hTrace hRankRatio
  intro hAll
  exact (not_lt_of_ge ((hAll i).trans' hi)) hSmall

/-- Even in one dimension, rank-zero reconstruction cannot uniformly achieve error below one. -/
theorem rank_zero_unit_memory_obstruction
    (ε : ℝ) (hε : ε < 1) :
    ¬ ∃ decoded : ℝ,
      decoded ∈ (⊥ : Submodule ℝ ℝ) ∧ ‖(1 : ℝ) - decoded‖ ≤ ε := by
  rintro ⟨decoded, hZero, hError⟩
  have : decoded = 0 := by simpa using hZero
  subst decoded
  norm_num at hError
  linarith

end

end C2DynamicLowRank
