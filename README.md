# C2 Dynamic Low-Rank Memory

Standalone Lean 4 / Mathlib resolution of C2. The unrestricted universal claim
is formally refuted, and the maximal deterministic frozen-bank retrieval,
storage, and recall certificate is proved without project-specific axioms.

The repository also contains a production Python implementation of the frozen-basis codec,
residual-gated exact exceptions, checksummed persistence, exact factor scans, query certificates,
and per-generation HNSW indexes.

See `C2_SOLUTION.md` for the theorem/refuter resolution and
`FORMALIZATION_STATUS.md` for requirement-by-requirement coverage.

## Build

```sh
cd c2-dynamic-low-rank-memory
lake build
```

Run the axiom audit with:

```sh
lake build PendingTheoremProject.Audit
```

The library entry point is `PendingTheoremProject.lean`; all C2 source modules
are under `PendingTheoremProject/`.

## Python runtime

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```

The public datasets are downloaded locally and verified against pinned SHA-256 hashes; dataset
files and persisted runtime banks are ignored by Git.

```sh
.venv/bin/python benchmarks/download_real_streams.py
.venv/bin/python benchmarks/run_real_streams.py \
  --max-train 200000 --queries 100 --generation-size 50000 --persist
```

The checked benchmark outcome is [artifacts/C2_REAL_STREAM_BENCHMARK.md](artifacts/C2_REAL_STREAM_BENCHMARK.md).
It is intentionally negative: the row certificates and payload target pass, while combined
storage (including HNSW) and Recall@10 do not meet the proposed C2* target on both real streams.

## Repository layout

- `PendingTheoremProject/`: Lean definitions, proofs, refuters, SVD screening, and axiom audit.
- `src/c2_memory/`: production codec, persistence, retrieval certificate, and HNSW integration.
- `tests/`: deterministic runtime regression tests, including corruption detection and reloads.
- `benchmarks/`: pinned real-stream downloader and reproducible benchmark runner.
- `artifacts/`: committed machine-readable and Markdown benchmark results.
