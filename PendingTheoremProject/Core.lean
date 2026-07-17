/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import Mathlib

/-!
# C2 core linear-algebra certificates

Factorized scoring, rowwise error composition, and the exact fixed-subspace
projection criterion.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

noncomputable section

open scoped RealInnerProductSpace

/-! ## Factorized scoring -/

/-- Decode an `r`-coordinate factor through a `d × r` basis matrix. -/
def factorDecode {d r : ℕ}
    (basis : Matrix (Fin d) (Fin r) ℝ) (code : Fin r → ℝ) : Fin d → ℝ :=
  basis.mulVec code

/-- Project a query into the coordinate system of a factor basis. -/
def projectedQuery {d r : ℕ}
    (basis : Matrix (Fin d) (Fin r) ℝ) (query : Fin d → ℝ) : Fin r → ℝ :=
  basis.transpose.mulVec query

/-- Factor scoring is exactly ordinary scoring after projecting the query. -/
theorem factorized_score_identity {d r : ℕ}
    (basis : Matrix (Fin d) (Fin r) ℝ)
    (query : Fin d → ℝ) (code : Fin r → ℝ) :
    dotProduct query (factorDecode basis code) =
      dotProduct (projectedQuery basis query) code := by
  calc
    dotProduct query (factorDecode basis code) =
        dotProduct code (basis.transpose.mulVec query) := by
      exact (Matrix.dotProduct_transpose_mulVec basis code query).symm
    _ = dotProduct (projectedQuery basis query) code := by
      exact dotProduct_comm _ _

/-! ## Deterministic reconstruction and score bounds -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Exact inner-product score used by retrieval. -/
def score (query item : E) : ℝ :=
  inner ℝ query item

/-- A unit-norm query converts a rowwise reconstruction bound into the same score bound. -/
theorem score_error_le_row_error
    (query item decoded : E) (ε : ℝ)
    (hquery : ‖query‖ ≤ 1) (hrow : ‖item - decoded‖ ≤ ε) (hε : 0 ≤ ε) :
    |score query item - score query decoded| ≤ ε := by
  calc
    |score query item - score query decoded| = |inner ℝ query (item - decoded)| := by
      simp [score, inner_sub_right]
    _ ≤ ‖query‖ * ‖item - decoded‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖query‖ * ε := mul_le_mul_of_nonneg_left hrow (norm_nonneg _)
    _ ≤ 1 * ε := mul_le_mul_of_nonneg_right hquery hε
    _ = ε := one_mul ε

omit [InnerProductSpace ℝ E] in
/-- Modeling, tracker, and quantization errors compose additively. -/
theorem tracker_quantization_error_composes
    (item model estimated decoded : E)
    (εModel η εQuant : ℝ)
    (hModel : ‖item - model‖ ≤ εModel)
    (hTracker : ‖model - estimated‖ ≤ η)
    (hQuant : ‖estimated - decoded‖ ≤ εQuant) :
    ‖item - decoded‖ ≤ εModel + η + εQuant := by
  calc
    ‖item - decoded‖ = ‖(item - model) + (model - estimated) + (estimated - decoded)‖ := by
      congr 1
      abel
    _ ≤ ‖item - model‖ + ‖model - estimated‖ + ‖estimated - decoded‖ := by
      exact (norm_add_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
    _ ≤ εModel + η + εQuant := add_le_add (add_le_add hModel hTracker) hQuant

omit [InnerProductSpace ℝ E] in
/-- Exact exceptions and residual-gated factor codes give a uniform rowwise certificate. -/
theorem frozen_bank_exact_exceptions_row_bound
    {Item : Type*} (original decoded : Item → E)
    (isException : Item → Prop) (ε : ℝ)
    (hε : 0 ≤ ε)
    (hExact : ∀ i, isException i → decoded i = original i)
    (hCode : ∀ i, ¬ isException i → ‖original i - decoded i‖ ≤ ε) :
    ∀ i, ‖original i - decoded i‖ ≤ ε := by
  intro i
  by_cases hi : isException i
  · rw [hExact i hi, sub_self, norm_zero]
    exact hε
  · exact hCode i hi

/-! ## Static low-rank existence as an exact projection criterion -/

variable [FiniteDimensional ℝ E]

/-- Orthogonal projection is at least as good as every other reconstruction in the subspace. -/
theorem projection_is_pointwise_optimal
    (subspace : Submodule ℝ E) (item : E) (candidate : subspace) :
    ‖item - subspace.starProjection item‖ ≤ ‖item - (candidate : E)‖ := by
  rw [Submodule.starProjection_minimal]
  exact ciInf_le ⟨0, Set.forall_mem_range.mpr fun _ ↦ norm_nonneg _⟩ candidate

/--
For a fixed finite-dimensional subspace, a rowwise-`ε` factorization exists iff
orthogonal projection itself has rowwise error at most `ε`. This is the
existential core of the `w_r(X) ≤ ε` characterization without choosing basis
coordinates.
-/
theorem fixed_subspace_factorization_iff
    {Item : Type*} (subspace : Submodule ℝ E)
    (original : Item → E) (ε : ℝ) :
    (∀ i, ‖original i - subspace.starProjection (original i)‖ ≤ ε) ↔
      ∃ decoded : Item → E,
        (∀ i, decoded i ∈ subspace) ∧
        ∀ i, ‖original i - decoded i‖ ≤ ε := by
  constructor
  · intro h
    refine ⟨fun i ↦ subspace.starProjection (original i), ?_, h⟩
    intro i
    exact (subspace.orthogonalProjectionOnto (original i)).property
  · rintro ⟨decoded, hmem, herr⟩ i
    exact (projection_is_pointwise_optimal subspace (original i) ⟨decoded i, hmem i⟩).trans
      (herr i)

/--
Global bounded-rank existence criterion: a rowwise-`ε` reconstruction in some
subspace of dimension at most `r` exists iff orthogonal projection onto some
such subspace already meets the same bound.
-/
theorem bounded_rank_factorization_exists_iff
    {Item : Type*} (original : Item → E) (r : ℕ) (ε : ℝ) :
    (∃ subspace : Submodule ℝ E,
        Module.finrank ℝ subspace ≤ r ∧
        ∀ i, ‖original i - subspace.starProjection (original i)‖ ≤ ε) ↔
      ∃ subspace : Submodule ℝ E, ∃ decoded : Item → E,
        Module.finrank ℝ subspace ≤ r ∧
        (∀ i, decoded i ∈ subspace) ∧
        ∀ i, ‖original i - decoded i‖ ≤ ε := by
  constructor
  · rintro ⟨subspace, hRank, hProjection⟩
    obtain ⟨decoded, hMem, hError⟩ :=
      (fixed_subspace_factorization_iff subspace original ε).1 hProjection
    exact ⟨subspace, decoded, hRank, hMem, hError⟩
  · rintro ⟨subspace, decoded, hRank, hMem, hError⟩
    refine ⟨subspace, hRank, ?_⟩
    exact (fixed_subspace_factorization_iff subspace original ε).2
      ⟨decoded, hMem, hError⟩

end

end C2DynamicLowRank
