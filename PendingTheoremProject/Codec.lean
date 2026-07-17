/-
Copyright (c) 2026 Kyler. All rights reserved.
Authors: Kyler
-/
import PendingTheoremProject.Core

/-!
# Frozen basis-bank codec

An append-only generation codec with residual-gated factor codes and exact
exceptions.
-/

set_option autoImplicit false

namespace C2DynamicLowRank

/-! ## Frozen basis-bank codec with exact exceptions -/

variable {Generation Item Code E : Type*}

/--
Abstract frozen-bank representation. `basisDecode g` is immutable for a
generation; each item stores a generation id and a code, or an exact vector.
-/
structure FrozenBasisBank where
  basisDecode : Generation → Code → E
  generation : Item → Generation
  code : Item → Code
  exception : Item → Option E

/-- Exact exceptions take precedence; factor codes decode through their frozen generation. -/
def FrozenBasisBank.decode
    (bank : FrozenBasisBank (Generation := Generation) (Item := Item) (Code := Code) (E := E))
    (i : Item) : E :=
  match bank.exception i with
  | some exact => exact
  | none => bank.basisDecode (bank.generation i) (bank.code i)

section Normed

variable [NormedAddCommGroup E]

/-- Immediate decode-and-check gating certifies every bank row, including exact exceptions. -/
theorem frozen_basis_bank_row_certificate
    (bank : FrozenBasisBank (Generation := Generation) (Item := Item) (Code := Code) (E := E))
    (original : Item → E) (ε : ℝ) (hε : 0 ≤ ε)
    (hExact : ∀ i x, bank.exception i = some x → x = original i)
    (hCode : ∀ i, bank.exception i = none →
      ‖original i - bank.basisDecode (bank.generation i) (bank.code i)‖ ≤ ε) :
    ∀ i, ‖original i - bank.decode i‖ ≤ ε := by
  intro i
  cases h : bank.exception i with
  | none => simpa [FrozenBasisBank.decode, h] using hCode i h
  | some x =>
      have hx := hExact i x h
      simp [FrozenBasisBank.decode, h, hx, hε]

end Normed

/-- An append-only bank extension explicitly preserves every old item's decode. -/
structure FrozenBasisBank.Extends
    (old new : FrozenBasisBank (Generation := Generation) (Item := Item) (Code := Code) (E := E)) :
    Prop where
  oldDecodePreserved : ∀ i, new.decode i = old.decode i

/-- Frozen-bank extension entails zero rewrites of the old decoded memory. -/
theorem FrozenBasisBank.decode_eq_of_extends
    {old new : FrozenBasisBank (Generation := Generation) (Item := Item) (Code := Code) (E := E)}
    (h : old.Extends new) (i : Item) :
    new.decode i = old.decode i :=
  h.oldDecodePreserved i

end C2DynamicLowRank
