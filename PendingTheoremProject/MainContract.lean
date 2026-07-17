/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import PendingTheoremProject.Core
import PendingTheoremProject.Codec
import PendingTheoremProject.Retrieval
import PendingTheoremProject.Storage
import PendingTheoremProject.Probability

/-!
# C2 main contract

The axiom-free composition theorem for certified piecewise dynamic low-rank
memory.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

noncomputable section

open MeasureTheory
open scoped RealInnerProductSpace

/-! ## C2-MAIN: certified frozen-bank retrieval -/

variable {Item Query E : Type*}
variable [DecidableEq Item]
variable [MeasurableSpace Query]
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Queries whose exact top-`k` boundary does not carry the required strict margin. -/
def lowMarginQueries
    (original : Item → E) (exactTop : Query → Finset Item)
    (query : Query → E) (ε : ℝ) : Set Query :=
  {q | ¬ HasBoundaryMargin (fun i ↦ score (query q) (original i)) (exactTop q) ε}

/-- Observable disagreement between a served result and the exact top-`k` oracle. -/
def retrievalFailure
    (servedTop exactTop : Query → Finset Item) : Set Query :=
  {q | servedTop q ≠ exactTop q}

/-- Binary Recall@`k` loss; top-`k` agreement has loss zero. -/
def binaryRecallLoss
    (servedTop exactTop : Query → Finset Item) (q : Query) : ENNReal :=
  if servedTop q = exactTop q then 0 else 1

/-- Complete deterministic, distributional, storage, and exact-scan conclusions of C2*. -/
structure C2MainGuarantees
    (μ : Measure Query)
    (original decoded : Item → E)
    (query : Query → E)
    (exactTop factorTop servedTop : Query → Finset Item)
    (indexFailure : Set Query)
    (k : ℕ) (ε : ℝ)
    (N d r J p bytesRaw bytesCode bytesBasis extra α : ℝ)
    (δ : ENNReal) : Prop where
  rowwiseError : ∀ i, ‖original i - decoded i‖ ≤ ε
  factorTopExactOffLowMargin :
    ∀ q ∉ lowMarginQueries original exactTop query ε, factorTop q = exactTop q
  compressionFailureMeasure :
    μ (retrievalFailure factorTop exactTop) ≤
      μ (lowMarginQueries original exactTop query ε)
  combinedFailureMeasure :
    μ (retrievalFailure servedTop exactTop) ≤
      μ (lowMarginQueries original exactTop query ε) + μ indexFailure
  certifiedFailureBudget : μ (retrievalFailure servedTop exactTop) ≤ δ
  expectedRecallLossBudget :
    ∫⁻ q, binaryRecallLoss servedTop exactTop q ∂μ ≤ δ
  expectedRecallAtKLossBudget :
    ∫⁻ q, recallAtKLoss k (servedTop q) (exactTop q) ∂μ ≤ δ
  storageRatioBound :
    storageRatio N d r J p bytesRaw bytesCode bytesBasis extra ≤ α
  storageByteBound :
    frozenBankBytes N d r J p bytesRaw bytesCode bytesBasis extra ≤
      α * rawBytes N d bytesRaw
  exactScanWorkIdentity :
    exactScanWork N d r J p / (N * d) = structuralRatio N d r J p

/--
C2-MAIN. A measured residual gate, exact score certificates, a frozen-bank
factor scan, explicit index-failure event, exact byte ledger, and a declared
margin/index budget imply the advertised storage and retrieval guarantees.

There is no stream-distribution, tracker-success, or low-rank-existence axiom
in this theorem. Those empirical facts enter only as checked data (`hRow`,
`hStorage`, and `hBudget`).
-/
theorem certified_piecewise_dynamic_low_rank_memory
    (μ : Measure Query)
    (original decoded : Item → E)
    (query : Query → E)
    (exactTop factorTop servedTop : Query → Finset Item)
    (indexFailure : Set Query)
    (k : ℕ) (ε : ℝ)
    (N d r J p bytesRaw bytesCode bytesBasis extra α : ℝ)
    (δ : ENNReal)
    (hε : 0 ≤ ε)
    (hQuery : ∀ q, ‖query q‖ ≤ 1)
    (hRow : ∀ i, ‖original i - decoded i‖ ≤ ε)
    (hExactTop : ∀ q,
      IsTopK (fun i ↦ score (query q) (original i)) k (exactTop q))
    (hFactorTop : ∀ q,
      IsTopK (fun i ↦ score (query q) (decoded i)) k (factorTop q))
    (hIndex : ∀ q, q ∉ indexFailure → servedTop q = factorTop q)
    (hN : 0 < N) (hd : 0 < d) (hBytesRaw : 0 < bytesRaw)
    (hStorage : storageRatio N d r J p bytesRaw bytesCode bytesBasis extra ≤ α)
    (hBudget :
      μ (lowMarginQueries original exactTop query ε) + μ indexFailure ≤ δ) :
    C2MainGuarantees μ original decoded query exactTop factorTop servedTop
      indexFailure k ε N d r J p bytesRaw bytesCode bytesBasis extra α δ := by
  have hScoreError : ∀ q i,
      |score (query q) (decoded i) - score (query q) (original i)| ≤ ε := by
    intro q i
    simpa [abs_sub_comm] using
      score_error_le_row_error (query q) (original i) (decoded i) ε
        (hQuery q) (hRow i) hε
  have hFactorExact :
      ∀ q ∉ lowMarginQueries original exactTop query ε, factorTop q = exactTop q := by
    intro q hq
    have hMargin :
        HasBoundaryMargin (fun i ↦ score (query q) (original i)) (exactTop q) ε := by
      simpa [lowMarginQueries] using hq
    exact (topK_stability_of_margin
      (fun i ↦ score (query q) (original i))
      (fun i ↦ score (query q) (decoded i))
      k (exactTop q) ε (hExactTop q) hMargin (hScoreError q)).2
      (factorTop q) (hFactorTop q)
  have hCompressionContained :
      retrievalFailure factorTop exactTop ⊆
        lowMarginQueries original exactTop query ε := by
    intro q hFailure
    by_contra hLow
    exact hFailure (hFactorExact q hLow)
  have hCombinedContained :
      retrievalFailure servedTop exactTop ⊆
        lowMarginQueries original exactTop query ε ∪ indexFailure := by
    intro q hFailure
    by_contra hUnion
    have hNotLow : q ∉ lowMarginQueries original exactTop query ε := by
      exact fun h ↦ hUnion (Or.inl h)
    have hNotIndex : q ∉ indexFailure := by
      exact fun h ↦ hUnion (Or.inr h)
    exact hFailure ((hIndex q hNotIndex).trans (hFactorExact q hNotLow))
  have hCompressionMeasure :=
    retrieval_failure_measure_le_margin_mass μ
      (retrievalFailure factorTop exactTop)
      (lowMarginQueries original exactTop query ε) hCompressionContained
  have hCombinedMeasure :=
    combined_failure_measure_le μ (retrievalFailure servedTop exactTop)
      (lowMarginQueries original exactTop query ε) indexFailure hCombinedContained
  have hExpected :
      ∫⁻ q, binaryRecallLoss servedTop exactTop q ∂μ ≤
        μ (lowMarginQueries original exactTop query ε) + μ indexFailure := by
    apply expected_recall_loss_le_margin_add_index μ
    · intro q
      by_cases h : servedTop q = exactTop q <;> simp [binaryRecallLoss, h]
    · intro q hq
      have hNotLow : q ∉ lowMarginQueries original exactTop query ε := by
        exact fun h ↦ hq (Or.inl h)
      have hNotIndex : q ∉ indexFailure := by
        exact fun h ↦ hq (Or.inr h)
      have hEq := (hIndex q hNotIndex).trans (hFactorExact q hNotLow)
      simp [binaryRecallLoss, hEq]
  have hExpectedRecall :
      ∫⁻ q, recallAtKLoss k (servedTop q) (exactTop q) ∂μ ≤ δ := by
    calc
      (∫⁻ q, recallAtKLoss k (servedTop q) (exactTop q) ∂μ) ≤
          ∫⁻ q, binaryRecallLoss servedTop exactTop q ∂μ := by
        apply lintegral_mono
        intro q
        simpa [binaryRecallLoss] using
          recallAtKLoss_le_disagreement k (servedTop q) (exactTop q)
            (hExactTop q).card_eq
      _ ≤ δ := hExpected.trans hBudget
  exact
    { rowwiseError := hRow
      factorTopExactOffLowMargin := hFactorExact
      compressionFailureMeasure := hCompressionMeasure
      combinedFailureMeasure := hCombinedMeasure
      certifiedFailureBudget := hCombinedMeasure.trans hBudget
      expectedRecallLossBudget := hExpected.trans hBudget
      expectedRecallAtKLossBudget := hExpectedRecall
      storageRatioBound := hStorage
      storageByteBound := (storage_target_iff N d r J p bytesRaw bytesCode bytesBasis
        extra α hN hd hBytesRaw).1 hStorage
      exactScanWorkIdentity := exact_scan_work_ratio N d r J p hN.ne' hd.ne' }

/--
Concrete frozen-bank corollary of C2-MAIN. The row certificate is derived
inside the proof from exact exceptions and the immediate residual gate.
-/
theorem certified_frozen_basis_bank_memory
    {Generation Code : Type*}
    (bank : FrozenBasisBank
      (Generation := Generation) (Item := Item) (Code := Code) (E := E))
    (μ : Measure Query)
    (original : Item → E)
    (query : Query → E)
    (exactTop factorTop servedTop : Query → Finset Item)
    (indexFailure : Set Query)
    (k : ℕ) (ε : ℝ)
    (N d r J p bytesRaw bytesCode bytesBasis extra α : ℝ)
    (δ : ENNReal)
    (hε : 0 ≤ ε)
    (hExactException : ∀ i x, bank.exception i = some x → x = original i)
    (hCodeGate : ∀ i, bank.exception i = none →
      ‖original i - bank.basisDecode (bank.generation i) (bank.code i)‖ ≤ ε)
    (hQuery : ∀ q, ‖query q‖ ≤ 1)
    (hExactTop : ∀ q,
      IsTopK (fun i ↦ score (query q) (original i)) k (exactTop q))
    (hFactorTop : ∀ q,
      IsTopK (fun i ↦ score (query q) (bank.decode i)) k (factorTop q))
    (hIndex : ∀ q, q ∉ indexFailure → servedTop q = factorTop q)
    (hN : 0 < N) (hd : 0 < d) (hBytesRaw : 0 < bytesRaw)
    (hStorage : storageRatio N d r J p bytesRaw bytesCode bytesBasis extra ≤ α)
    (hBudget :
      μ (lowMarginQueries original exactTop query ε) + μ indexFailure ≤ δ) :
    C2MainGuarantees μ original bank.decode query exactTop factorTop servedTop
      indexFailure k ε N d r J p bytesRaw bytesCode bytesBasis extra α δ := by
  apply certified_piecewise_dynamic_low_rank_memory μ original bank.decode query
    exactTop factorTop servedTop indexFailure k ε N d r J p bytesRaw bytesCode
    bytesBasis extra α δ hε hQuery
  · exact frozen_basis_bank_row_certificate bank original ε hε
      hExactException hCodeGate
  · exact hExactTop
  · exact hFactorTop
  · exact hIndex
  · exact hN
  · exact hd
  · exact hBytesRaw
  · exact hStorage
  · exact hBudget

end

end C2DynamicLowRank
