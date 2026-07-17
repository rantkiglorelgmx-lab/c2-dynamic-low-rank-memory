/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import Mathlib

/-!
# C2 resource accounting

Exact storage-ratio, exception-fraction, and exact-scan-work identities.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

noncomputable section

/-! ## Exact byte and exact-scan accounting -/

/-- Raw full-vector payload bytes. -/
def rawBytes (N d bytesPerCoordinate : ℝ) : ℝ :=
  N * d * bytesPerCoordinate

/--
Payload bytes for compressed items, exact exceptions, frozen bases, and all
explicit extra storage.
-/
def frozenBankBytes
    (N d r J p bytesRaw bytesCode bytesBasis extra : ℝ) : ℝ :=
  (1 - p) * N * r * bytesCode +
    p * N * d * bytesRaw +
    J * d * r * bytesBasis + extra

/-- The normalized storage formula from the C2 certificate. -/
def storageRatio
    (N d r J p bytesRaw bytesCode bytesBasis extra : ℝ) : ℝ :=
  p + (1 - p) * (r * bytesCode) / (d * bytesRaw) +
    (J * r * bytesBasis) / (N * bytesRaw) +
    extra / (N * d * bytesRaw)

/-- The displayed storage ratio is an exact algebraic identity. -/
theorem storage_ratio_exact
    (N d r J p bytesRaw bytesCode bytesBasis extra : ℝ)
    (hN : N ≠ 0) (hd : d ≠ 0) (hRaw : bytesRaw ≠ 0) :
    frozenBankBytes N d r J p bytesRaw bytesCode bytesBasis extra /
        rawBytes N d bytesRaw =
      storageRatio N d r J p bytesRaw bytesCode bytesBasis extra := by
  unfold frozenBankBytes rawBytes storageRatio
  field_simp [hN, hd, hRaw]
  ring

/-- The exact ratio condition is equivalent to the corresponding byte budget. -/
theorem storage_target_iff
    (N d r J p bytesRaw bytesCode bytesBasis extra α : ℝ)
    (hN : 0 < N) (hd : 0 < d) (hRaw : 0 < bytesRaw) :
    storageRatio N d r J p bytesRaw bytesCode bytesBasis extra ≤ α ↔
      frozenBankBytes N d r J p bytesRaw bytesCode bytesBasis extra ≤
        α * rawBytes N d bytesRaw := by
  rw [← storage_ratio_exact N d r J p bytesRaw bytesCode bytesBasis extra
    hN.ne' hd.ne' hRaw.ne']
  apply div_le_iff₀
  unfold rawBytes
  positivity

/-- Eighty-percent payload reduction is exactly a ratio of at most `1/5`. -/
theorem eighty_percent_reduction_iff
    (N d r J p bytesRaw bytesCode bytesBasis extra : ℝ)
    (hN : 0 < N) (hd : 0 < d) (hRaw : 0 < bytesRaw) :
    storageRatio N d r J p bytesRaw bytesCode bytesBasis extra ≤ (1 / 5 : ℝ) ↔
      frozenBankBytes N d r J p bytesRaw bytesCode bytesBasis extra ≤
        (1 / 5 : ℝ) * rawBytes N d bytesRaw :=
  storage_target_iff N d r J p bytesRaw bytesCode bytesBasis extra (1 / 5 : ℝ)
    hN hd hRaw

/-- Equal-precision, zero-extra normalized structural cost. -/
def structuralRatio (N d r J p : ℝ) : ℝ :=
  p + (1 - p) * (r / d) + J * r / N

/-- Equal precision and zero extra bytes reduce the exact formula to `structuralRatio`. -/
theorem equal_precision_ratio
    (N d r J p bytes : ℝ)
    (hN : N ≠ 0) (hd : d ≠ 0) (hBytes : bytes ≠ 0) :
    storageRatio N d r J p bytes bytes bytes 0 = structuralRatio N d r J p := by
  unfold storageRatio structuralRatio
  field_simp [hN, hd, hBytes]
  ring

/-- Exact permitted exception fraction for a target normalized ratio. -/
theorem exception_fraction_iff
    (N d r J p α : ℝ)
    (hd : 0 < d) (hr : r < d) :
    structuralRatio N d r J p ≤ α ↔
      p ≤ (α - r / d - J * r / N) / (1 - r / d) := by
  have hDen : 0 < 1 - r / d := by
    have : r / d < 1 := (div_lt_one hd).2 hr
    linarith
  constructor
  · intro h
    apply (le_div_iff₀ hDen).2
    dsimp [structuralRatio] at h
    nlinarith
  · intro h
    have hp := (le_div_iff₀ hDen).1 h
    dsimp [structuralRatio]
    nlinarith

/-- Minimum generation size controls the normalized frozen-basis density term. -/
theorem basis_density_le_of_min_generation_size
    (N J L r : ℝ)
    (hN : 0 < N) (hL : 0 < L) (hr : 0 ≤ r)
    (hGenerationCount : J * L ≤ N) :
    J * r / N ≤ r / L := by
  apply (div_le_iff₀ hN).2
  have hScaled := mul_le_mul_of_nonneg_left hGenerationCount hr
  rw [show r / L * N = (r * N) / L by ring]
  apply (le_div_iff₀ hL).2
  nlinarith

/-- Arithmetic work for exact scan of all factor generations and exceptions. -/
def exactScanWork (N d r J p : ℝ) : ℝ :=
  J * d * r + (1 - p) * N * r + p * N * d

/-- Exact-scan arithmetic has the same normalized structural expression as payload storage. -/
theorem exact_scan_work_ratio
    (N d r J p : ℝ) (hN : N ≠ 0) (hd : d ≠ 0) :
    exactScanWork N d r J p / (N * d) = structuralRatio N d r J p := by
  unfold exactScanWork structuralRatio
  field_simp [hN, hd]
  ring

/-- Exact rational value of the numerical example in the C2 packet. -/
theorem numerical_example_structural_ratio :
    structuralRatio 1000000 1536 128 100 0 = (721 / 7500 : ℝ) := by
  norm_num [structuralRatio]

/-- Exact permitted exception fraction in the packet's zero-extra numerical example. -/
theorem numerical_example_exception_fraction :
    ((1 / 5 : ℝ) - 128 / 1536 - 100 * 128 / 1000000) /
        (1 - 128 / 1536) = (779 / 6875 : ℝ) := by
  norm_num

end

end C2DynamicLowRank
