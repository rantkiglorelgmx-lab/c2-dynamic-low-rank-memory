# C2 — Unconditional Resolution

Date: 2026-07-16
Toolchain: Lean 4.32.0 / Mathlib 4.32.0

## Result

C2 has a complete theorem/refuter resolution.

The unrestricted claim—uniformly small rowwise error and approximately 80% payload reduction for
arbitrary indefinite embedding streams—is false. The strongest valid replacement is the following
deterministic certificate theorem:

> A frozen bank of generation-specific factor decoders, with exact storage for residual-gate
> failures, preserves the exact top-k set on every query whose exact boundary margin is greater
> than twice the certified row error. Its total failure mass is at most the low-margin query mass
> plus the ANN-index failure mass. Its storage and exact-scan work are governed by exact, explicit
> ledger identities.

Lean theorem `C2DynamicLowRank.certified_frozen_basis_bank_memory` proves the complete concrete
implication; `certified_piecewise_dynamic_low_rank_memory` is its codec-independent certificate
core. No stream-distribution, tracker-success, or low-rank-existence axiom is used.

## Why this is the unconditional solution

“Unconditional” cannot mean that every stream has favorable rank, margin, exception density, and
basis density: the projector counterexample in `Refuters.lean` proves that statement false. Here it
means:

1. every mathematical implication is proved without `sorry` or project-specific axioms;
2. favorable engineering quantities are inputs measured by the certificate, not assumed by Lean's
   logic;
3. the impossible universal interpretation is retained as a formal refuter;
4. the theorem returns the promised conclusions whenever the explicit certificate checks pass.

## Positive theorem

For original rows `xᵢ`, decoded rows `x̂ᵢ`, unit queries `q`, and certified row error `ε`, Lean proves

```text
‖xᵢ - x̂ᵢ‖ ≤ ε
    ⇒ |⟨q,xᵢ⟩ - ⟨q,x̂ᵢ⟩| ≤ ε.
```

If the exact selected set has strict pairwise boundary separation

```text
2ε < score(i) - score(j)
```

for every selected `i` and unselected `j`, the same set is the unique top-k set after compression.
Consequently,

```text
compression failure ⊆ low-margin queries,
served failure ⊆ low-margin queries ∪ index failures,
μ(served failure) ≤ μ(low margin) + μ(index failure).
```

The same bound holds for expected binary Recall@k loss. Thus a checked budget

```text
μ(low margin) + μ(index failure) ≤ δ
```

proves expected loss and failure mass at most `δ`; setting `δ = 0.01` yields the stated one-percent
certificate.

## Frozen-bank construction

`FrozenBasisBank` stores, for each item, an immutable generation id and factor code, or an exact
exception. `frozen_basis_bank_row_certificate` proves that immediate decode-and-check gating gives
a uniform row certificate. `FrozenBasisBank.Extends` makes append-only behavior explicit and proves
that adding generations does not rewrite any old decoded item.

Model, tracker, and quantization errors compose as

```text
ε = εModel + η + εQuant.
```

This is `tracker_quantization_error_composes`.

## Exact resource identities

The formal storage ledger is

```text
S = (1-p) N r b_z + p N d b_x + J d r b_B + S_extra.
```

Lean proves exactly

```text
S / (N d b_x)
  = p
  + (1-p) (r b_z)/(d b_x)
  + (J r b_B)/(N b_x)
  + S_extra/(N d b_x).
```

The 80% condition is exactly a normalized ratio at most `1/5`. With equal precision and zero extra
bytes, the permitted exception fraction is exactly

```text
p ≤ (α - r/d - Jr/N) / (1-r/d),
```

when `r < d`. Exact-scan arithmetic has the same structural ratio. The packet's numerical example
is checked as exact rational arithmetic:

```text
d=1536, r=128, N=1,000,000, J=100
structural ratio = 721/7500 ≈ 0.0961333
permitted p at α=1/5 = 779/6875 ≈ 0.1133091.
```

## Formal refuters

For a symmetric idempotent `d × d` projector with trace `r`, Lean proves that one standard basis
memory has squared residual at least

```text
1 - r/d.
```

At `r/d ≤ 1/5`, one row therefore has squared error at least `4/5`, so no uniform error below
`sqrt(4/5)` is possible. `rank_zero_unit_memory_obstruction` supplies a minimal concrete
one-dimensional counterexample as well.

Separately, `bounded_local_drift_can_accumulate_without_bound` constructs a path with every
one-step change bounded by any declared positive `ν` but unbounded cumulative motion.
`projector_residual_le_cumulative_drift` proves the valid replacement:

```text
current error ≤ initial error + (retention-window length) × ν.
```

## Singular-value screen

`SVD.lean` connects Mathlib's `LinearMap.singularValues` to a finite
`TruncatedSVDResidualCertificate`. From the SVD coordinate identities, Lean derives

```text
∑ᵢ ‖residualᵢ‖² = ∑_{j=r}^{d-1} σⱼ²,
∃ i, sqrt((∑_{j=r}^{d-1} σⱼ²) / N) ≤ ‖residualᵢ‖,
∀ i, ‖residualᵢ‖ ≤ σᵣ.
```

It follows that a rowwise `ε` certificate necessarily satisfies

```text
∑_{j=r}^{d-1} σⱼ² ≤ N ε²,
```

and a strict violation produces a concrete bad row. Singular values are zero-indexed, so `σᵣ`
is the conventional `σ_(r+1)`.

## Real-stream benchmark

The production runtime was exercised on pinned 200,000-item append-only prefixes of GloVe and
Last.fm from ANN-Benchmarks. Both runs preserved the residual-gate row certificate and achieved
more than 80% reduction in embedding payload, but neither met the joint C2* target once the HNSW
index and actual Recall@10 loss were counted. The checked results and exact component ledger are in
`artifacts/C2_REAL_STREAM_BENCHMARK.md`; this failure is retained as empirical boundary evidence.

## Lean theorem DAG

| Layer | Principal theorem | Depends on |
|---|---|---|
| Factor algebra | `factorized_score_identity` | Matrix bilinearity |
| Static existence | `bounded_rank_factorization_exists_iff` | Projection optimality |
| SVD screen | `truncated_svd_rms_lower_bound`, `truncated_svd_row_le_next_singular_value` | Mathlib singular values, finite SVD coordinates |
| Codec | `frozen_basis_bank_row_certificate` | Exact exceptions, residual gate |
| Error composition | `tracker_quantization_error_composes` | Triangle inequality |
| Scores | `score_error_le_row_error` | Cauchy–Schwarz |
| Retrieval | `topK_stability_of_margin` | `boundary_margin_survives`, uniqueness |
| Probability | `combined_failure_measure_le` | Event containment, union bound |
| Recall | `expected_recall_loss_le_margin_add_index` | Indicator domination |
| Storage | `storage_ratio_exact`, `storage_target_iff` | Exact field algebra |
| Work | `exact_scan_work_ratio` | Exact field algebra |
| Dynamics | `projector_residual_le_cumulative_drift` | Path-length telescoping |
| Refuter | `orthogonal_projector_standard_basis_obstruction` | Trace averaging |
| Refuter | `no_uniform_small_error_at_eighty_percent_rank` | Standard-basis obstruction |
| Main | `certified_frozen_basis_bank_memory` | Codec, retrieval, probability, storage, work |

## Verification

```sh
lake build
lake build PendingTheoremProject.Audit
rg -n --glob '*.lean' --glob '!Audit.lean' '\b(sorry|admit|axiom|opaque)\b' \
  PendingTheoremProject PendingTheoremProject.lean
```

The audit reports only Lean/Mathlib's standard `propext`, `Classical.choice`, and `Quot.sound`.
