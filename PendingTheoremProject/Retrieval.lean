/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import PendingTheoremProject.Core

/-!
# Top-k retrieval stability

Strict boundary margins make finite top-`k` certificates unique and stable
under bounded score perturbations.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

/-!
Top-`k` is represented by a finite-set certificate rather than by a sorting
implementation. This makes tie behavior explicit: a strict boundary margin
implies uniqueness, so every conforming top-`k` implementation returns the
same set.
-/

section TopK

variable {Item : Type*}

/-- `chosen` is a (possibly non-unique, in the presence of ties) top-`k` set. -/
structure IsTopK (scores : Item → ℝ) (k : ℕ) (chosen : Finset Item) : Prop where
  card_eq : chosen.card = k
  dominates : ∀ i ∈ chosen, ∀ j ∉ chosen, scores j ≤ scores i

/-- Every selected item beats every unselected item by more than `2ε`. -/
def HasBoundaryMargin
    (scores : Item → ℝ) (chosen : Finset Item) (ε : ℝ) : Prop :=
  ∀ i ∈ chosen, ∀ j ∉ chosen, 2 * ε < scores i - scores j

/-- A `2ε` exact margin survives independent score perturbations of size `ε`. -/
theorem boundary_margin_survives
    (exact approx : Item → ℝ) (chosen : Finset Item) (ε : ℝ)
    (hMargin : HasBoundaryMargin exact chosen ε)
    (hError : ∀ i, |approx i - exact i| ≤ ε) :
    ∀ i ∈ chosen, ∀ j ∉ chosen, approx j < approx i := by
  intro i hi j hj
  have hiError := (abs_le.mp (hError i))
  have hjError := (abs_le.mp (hError j))
  have hij := hMargin i hi j hj
  linarith

/-- A strictly separated top-`k` certificate is unique. -/
theorem IsTopK.eq_of_strict
    {scores : Item → ℝ} {k : ℕ} {chosen other : Finset Item}
    (hChosen : IsTopK scores k chosen)
    (hOther : IsTopK scores k other)
    (hStrict : ∀ i ∈ chosen, ∀ j ∉ chosen, scores j < scores i) :
    other = chosen := by
  classical
  have hChosenSubset : chosen ⊆ other := by
    intro i hiChosen
    by_contra hiOther
    have hNotSubset : ¬ other ⊆ chosen := by
      intro hOtherSubset
      have hEq : other = chosen := Finset.eq_of_subset_of_card_le hOtherSubset (by
        rw [hChosen.card_eq, hOther.card_eq])
      exact hiOther (hEq.symm ▸ hiChosen)
    simp only [Finset.not_subset] at hNotSubset
    obtain ⟨j, hjOther, hjChosen⟩ := hNotSubset
    have hForward : scores j < scores i := hStrict i hiChosen j hjChosen
    have hBackward : scores i ≤ scores j := hOther.dominates j hjOther i hiOther
    exact (not_lt_of_ge hBackward) hForward
  exact (Finset.eq_of_subset_of_card_le hChosenSubset (by
    rw [hChosen.card_eq, hOther.card_eq])).symm

/--
The exact top-`k` set remains top-`k`, and is the unique approximate top-`k`
set, whenever its exact boundary margin is greater than `2ε`.
-/
theorem topK_stability_of_margin
    (exact approx : Item → ℝ) (k : ℕ) (chosen : Finset Item) (ε : ℝ)
    (hTop : IsTopK exact k chosen)
    (hMargin : HasBoundaryMargin exact chosen ε)
    (hError : ∀ i, |approx i - exact i| ≤ ε) :
    IsTopK approx k chosen ∧
      ∀ other, IsTopK approx k other → other = chosen := by
  have hStrict := boundary_margin_survives exact approx chosen ε hMargin hError
  have hApprox : IsTopK approx k chosen :=
    { card_eq := hTop.card_eq
      dominates := fun i hi j hj ↦ (hStrict i hi j hj).le }
  exact ⟨hApprox, fun other hOther ↦ hApprox.eq_of_strict hOther hStrict⟩

section Recall

variable [DecidableEq Item]

/-- Standard Recall@`k` loss represented in `ℝ≥0∞`. -/
noncomputable def recallAtKLoss
    (k : ℕ) (served exact : Finset Item) : ENNReal :=
  ((k - (served ∩ exact).card : ℕ) : ENNReal) / (k : ENNReal)

/-- Actual Recall@`k` loss is bounded by binary top-`k` disagreement loss. -/
theorem recallAtKLoss_le_disagreement
    (k : ℕ) (served exact : Finset Item) (hExactCard : exact.card = k) :
    recallAtKLoss k served exact ≤ if served = exact then 0 else 1 := by
  classical
  by_cases hEq : served = exact
  · subst served
    simp [recallAtKLoss, hExactCard]
  · simp only [hEq, if_false, recallAtKLoss]
    have hNumerator :
        ((k - (served ∩ exact).card : ℕ) : ENNReal) ≤ (k : ENNReal) := by
      exact_mod_cast Nat.sub_le k (served ∩ exact).card
    exact (ENNReal.div_le_div_right hNumerator (k : ENNReal)).trans
      ENNReal.div_self_le_one

end Recall

end TopK

end C2DynamicLowRank
