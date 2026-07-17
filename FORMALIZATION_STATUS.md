# C2 Formalization Status

Date: 2026-07-16
Toolchain: Lean 4.32.0 / Mathlib 4.32.0
Build: `lake build` passes
Axiom audit: `lake build PendingTheoremProject.Audit` passes

## Claim coverage

| Packet requirement | Lean evidence | Status |
|---|---|---|
| Factorized score identity | `factorized_score_identity` | Proved |
| Static bounded-rank existence criterion | `bounded_rank_factorization_exists_iff` | Proved |
| Rowwise/Frobenius necessary screen | `row_bound_implies_energy_bound`, `energy_screening_refutes_row_bound` | Proved |
| Exact truncated-SVD tail energy | `truncated_svd_residual_energy_eq_tail` | Proved from finite SVD coordinate certificate and Mathlib singular values |
| SVD RMS lower bound | `truncated_svd_rms_lower_bound` | Proved |
| SVD `σ_(r+1)` row upper bound | `truncated_svd_row_le_next_singular_value` | Proved |
| Singular-tail rowwise refuter | `singular_tail_screening_refutes_row_bound` | Proved |
| Standard-basis low-rank obstruction | `orthogonal_projector_standard_basis_obstruction` | Proved for symmetric idempotent projectors |
| 80% rank-ratio refuter | `no_uniform_small_error_at_eighty_percent_rank` | Proved |
| Local drift is insufficient | `bounded_local_drift_can_accumulate_without_bound` | Proved |
| Cumulative/window drift bound | `projector_residual_le_cumulative_drift` | Proved |
| Frozen basis bank and exact exceptions | `FrozenBasisBank`, `frozen_basis_bank_row_certificate` | Proved |
| No old-memory rewrite under extension | `FrozenBasisBank.decode_eq_of_extends` | Proved |
| Tracker/model/quantization composition | `tracker_quantization_error_composes` | Proved |
| Row error implies score error | `score_error_le_row_error` | Proved |
| Top-k stability at margin greater than `2ε` | `topK_stability_of_margin` | Proved with uniqueness |
| Margin-CDF failure bound | `compression_failure_le_margin_cdf` | Proved |
| ANN composition | `combined_failure_measure_le` | Proved without independence |
| Expected Recall@k loss | `recallAtKLoss_le_disagreement`, C2-MAIN expectation field | Proved |
| Exact storage formula | `storage_ratio_exact` | Proved |
| 80% storage equivalence | `eighty_percent_reduction_iff` | Proved |
| Exception-fraction threshold | `exception_fraction_iff` | Proved |
| Minimum-generation basis-density bound | `basis_density_le_of_min_generation_size` | Proved |
| Numerical example | `numerical_example_structural_ratio`, `numerical_example_exception_fraction` | Proved exactly |
| Exact-scan work formula | `exact_scan_work_ratio` | Proved |
| Corrected C2* implication | `certified_frozen_basis_bank_memory` | Proved end to end |

## Boundary preservation

- The project does not claim favorable rank, exception density, basis density, or query margins for
  arbitrary streams.
- The unrestricted claim is formally contradicted, not silently weakened.
- Exact factor scanning is separated from the ANN failure event.
- Rowwise error—not Frobenius error alone—drives the retrieval certificate.
- The SVD screen uses Mathlib's `LinearMap.singularValues`; finite left-singular-vector coordinate
  identities are explicit fields of `TruncatedSVDResidualCertificate`, not hidden axioms.
- Strict boundary margin eliminates top-k tie ambiguity.
- Basis, metadata, exception, and extra bytes are explicit in the ledger.
- One-step drift is not promoted to an indefinite-retention guarantee.
- No theorem contains `sorry`, `admit`, a project `axiom`, `opaque`, or `unsafe` declaration.

## Axiom audit

All externally relevant declarations are listed in `PendingTheoremProject/Audit.lean`. The audit
reports only `propext`, `Classical.choice`, and `Quot.sound`, as inherited from Lean/Mathlib. There
is no C2-specific axiom.
