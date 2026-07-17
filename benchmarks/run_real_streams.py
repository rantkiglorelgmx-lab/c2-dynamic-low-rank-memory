#!/usr/bin/env python3
"""Benchmark C2* on append-only prefixes of real public embedding streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import numpy as np

from c2_memory import FrozenBasisBank, HNSWBankIndex, exact_scan_with_certificate


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    filename: str
    source_url: str
    sha256: str
    rank: int


CONFIGS: Dict[str, DatasetConfig] = {
    "glove": DatasetConfig(
        name="GloVe 25 angular",
        filename="glove-25-angular.hdf5",
        source_url="https://ann-benchmarks.com/glove-25-angular.hdf5",
        sha256="51004cb0ae962159f0db507a51fec2b395de14b166f55976c89f16bd2f8b6391",
        rank=5,
    ),
    "lastfm": DatasetConfig(
        name="Last.fm 64 angular",
        filename="lastfm-64-dot.hdf5",
        source_url="https://ann-benchmarks.com/lastfm-64-dot.hdf5",
        sha256="2bb2886857b01fabf939fcb7478717cd9ecf03b3fa66f0f0bef325f510ce38fd",
        rank=13,
    ),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_rows(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32, order="C")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    take = min(k, scores.size)
    if take == scores.size:
        candidates = np.arange(scores.size)
    else:
        candidates = np.argpartition(scores, -take)[-take:]
    return candidates[np.lexsort((candidates, -scores[candidates]))]


def recall(expected: Sequence[int], actual: Sequence[int], k: int) -> float:
    if k == 0:
        return 1.0
    return len(set(int(value) for value in expected).intersection(int(value) for value in actual)) / k


def quantiles(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
    }


def load_stream(path: Path, max_train: int, query_count: int) -> Tuple[np.ndarray, np.ndarray, dict]:
    with h5py.File(path, "r") as payload:
        total_train = int(payload["train"].shape[0])
        total_test = int(payload["test"].shape[0])
        train_count = min(max_train, total_train)
        test_count = min(query_count, total_test)
        train = normalize_rows(payload["train"][:train_count])
        queries = normalize_rows(payload["test"][:test_count])
        metadata = {
            "file_distance": str(payload.attrs.get("distance", "unknown")),
            "source_train_count": total_train,
            "source_query_count": total_test,
            "stream_train_count": train_count,
            "benchmark_query_count": test_count,
            "dimension": int(train.shape[1]),
        }
    return train, queries, metadata


def fit_stream_bank(
    train: np.ndarray,
    rank: int,
    generation_size: int,
    calibration_quantile: float,
) -> Tuple[FrozenBasisBank, List[dict], float]:
    first = train[: min(generation_size, train.shape[0])]
    first_fit_count = min(max(1000, first.shape[0] // 5), first.shape[0])
    calibration = first[first_fit_count:] if first_fit_count < first.shape[0] else first
    start = time.perf_counter()
    first_basis = FrozenBasisBank.fit_basis(first[:first_fit_count], rank)
    first_basis_seconds = time.perf_counter() - start
    calibration_errors = FrozenBasisBank.reconstruction_errors(calibration, first_basis)
    epsilon = float(np.quantile(calibration_errors, calibration_quantile))
    bank = FrozenBasisBank(dimension=train.shape[1], rank=rank, epsilon=epsilon, code_dtype=np.float16)
    generation_reports: List[dict] = []

    for generation, offset in enumerate(range(0, train.shape[0], generation_size)):
        batch = train[offset : offset + generation_size]
        fit_count = min(max(1000, batch.shape[0] // 5), batch.shape[0])
        if generation == 0:
            basis = first_basis
            basis_seconds = first_basis_seconds
        else:
            started = time.perf_counter()
            basis = FrozenBasisBank.fit_basis(batch[:fit_count], rank)
            basis_seconds = time.perf_counter() - started
        started = time.perf_counter()
        stats = bank.add_generation(
            batch,
            np.arange(offset, offset + batch.shape[0], dtype=np.int64),
            basis=basis,
            basis_seconds=basis_seconds,
        )
        elapsed = time.perf_counter() - started
        record = asdict(stats)
        record["wall_encode_seconds"] = elapsed
        record["exception_fraction"] = stats.exception_count / stats.input_count
        generation_reports.append(record)
        print(
            "  generation %d: n=%d exceptions=%.3f encode=%.3fs"
            % (generation, stats.input_count, record["exception_fraction"], elapsed),
            flush=True,
        )
    return bank, generation_reports, epsilon


def evaluate_queries(
    train: np.ndarray,
    queries: np.ndarray,
    bank: FrozenBasisBank,
    index: HNSWBankIndex,
    k: int,
    candidate_multiplier: int,
) -> dict:
    raw_factor_recalls: List[float] = []
    factor_ann_recalls: List[float] = []
    raw_ann_recalls: List[float] = []
    factor_latencies: List[float] = []
    ann_latencies: List[float] = []
    raw_latencies: List[float] = []
    raw_low_margin: List[bool] = []
    compression_disagreements: List[bool] = []
    ann_disagreements: List[bool] = []
    combined_disagreements: List[bool] = []
    online_certified: List[bool] = []
    certificate_violations = 0

    for number, query in enumerate(queries):
        started = time.perf_counter()
        raw_scores = train @ query
        raw_ids = topk(raw_scores, min(k + 1, train.shape[0]))
        raw_latencies.append(time.perf_counter() - started)
        expected = raw_ids[:k]
        raw_margin = float("inf") if raw_ids.size <= k else float(raw_scores[raw_ids[k - 1]] - raw_scores[raw_ids[k]])
        raw_low_margin.append(raw_margin <= 2.0 * bank.epsilon * float(np.linalg.norm(query)))

        started = time.perf_counter()
        certificate = exact_scan_with_certificate(bank, query, k)
        factor_latencies.append(time.perf_counter() - started)
        factor_ids = certificate.ids

        started = time.perf_counter()
        ann_ids, _ = index.search(query, k, candidate_multiplier=candidate_multiplier)
        ann_latencies.append(time.perf_counter() - started)

        factor_recall = recall(expected, factor_ids, k)
        ann_factor_recall = recall(factor_ids, ann_ids, k)
        ann_raw_recall = recall(expected, ann_ids, k)
        compression_disagreement = set(expected) != set(factor_ids)
        ann_disagreement = set(factor_ids) != set(ann_ids)
        combined_disagreement = set(expected) != set(ann_ids)
        if certificate.compression_certified and compression_disagreement:
            certificate_violations += 1
        raw_factor_recalls.append(factor_recall)
        factor_ann_recalls.append(ann_factor_recall)
        raw_ann_recalls.append(ann_raw_recall)
        compression_disagreements.append(compression_disagreement)
        ann_disagreements.append(ann_disagreement)
        combined_disagreements.append(combined_disagreement)
        online_certified.append(certificate.compression_certified)
        if (number + 1) % 25 == 0:
            print("  evaluated %d/%d queries" % (number + 1, queries.shape[0]), flush=True)

    low_margin_rate = float(np.mean(raw_low_margin))
    ann_disagreement_rate = float(np.mean(ann_disagreements))
    union_bound = min(1.0, low_margin_rate + ann_disagreement_rate)
    actual_disagreement_rate = float(np.mean(combined_disagreements))
    mean_recall_loss = float(np.mean(1.0 - np.asarray(raw_ann_recalls)))
    return {
        "raw_vs_factor_recall_at_k": quantiles(raw_factor_recalls),
        "factor_vs_ann_recall_at_k": quantiles(factor_ann_recalls),
        "raw_vs_ann_recall_at_k": quantiles(raw_ann_recalls),
        "mean_raw_vs_ann_recall_loss": mean_recall_loss,
        "compression_set_disagreement_rate": float(np.mean(compression_disagreements)),
        "ann_set_disagreement_rate": ann_disagreement_rate,
        "raw_vs_ann_set_disagreement_rate": actual_disagreement_rate,
        "raw_low_margin_rate": low_margin_rate,
        "empirical_union_bound": union_bound,
        "online_compression_certificate_rate": float(np.mean(online_certified)),
        "online_certificate_violations": certificate_violations,
        "raw_scan_latency_seconds": quantiles(raw_latencies),
        "factor_scan_latency_seconds": quantiles(factor_latencies),
        "ann_latency_seconds": quantiles(ann_latencies),
        "checks": {
            "compression_disagreement_le_low_margin_rate": float(np.mean(compression_disagreements))
            <= low_margin_rate + 1e-12,
            "combined_disagreement_le_empirical_union_bound": actual_disagreement_rate <= union_bound + 1e-12,
            "mean_recall_loss_le_combined_disagreement": mean_recall_loss <= actual_disagreement_rate + 1e-12,
            "online_certificates_sound": certificate_violations == 0,
        },
    }


def benchmark_dataset(config: DatasetConfig, args: argparse.Namespace) -> dict:
    path = args.data_directory / config.filename
    if not path.is_file():
        raise FileNotFoundError("run benchmarks/download_real_streams.py first: %s" % path)
    actual_sha = file_sha256(path)
    if actual_sha != config.sha256:
        raise RuntimeError("dataset checksum mismatch: %s" % path)
    print("benchmarking", config.name, flush=True)
    train, queries, source_metadata = load_stream(path, args.max_train, args.queries)
    bank, generation_reports, epsilon = fit_stream_bank(
        train, config.rank, args.generation_size, args.calibration_quantile
    )

    started = time.perf_counter()
    index = HNSWBankIndex(
        bank,
        m=args.hnsw_m,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
    ).build()
    ann_build_seconds = time.perf_counter() - started
    ann_bytes = index.serialized_bytes()
    ledger = bank.storage_ledger(ann_bytes=ann_bytes)
    query_report = evaluate_queries(train, queries, bank, index, args.k, args.candidate_multiplier)

    persistence = {"enabled": bool(args.persist), "bank_path": None, "ann_path": None}
    if args.persist:
        root = args.runtime_directory / config.filename.removesuffix(".hdf5")
        bank_path = bank.save(root / "bank")
        ann_path = index.save(root / "ann")
        restored = FrozenBasisBank.load(bank_path)
        if restored.storage_ledger() != bank.storage_ledger():
            raise RuntimeError("persisted bank ledger did not round-trip")
        restored_index = HNSWBankIndex.load(restored, ann_path)
        probe_ids, probe_scores = index.search(queries[0], args.k, args.candidate_multiplier)
        restored_ids, restored_scores = restored_index.search(queries[0], args.k, args.candidate_multiplier)
        if not np.array_equal(probe_ids, restored_ids) or not np.allclose(probe_scores, restored_scores):
            raise RuntimeError("persisted ANN query did not round-trip")
        persistence = {"enabled": True, "bank_path": str(bank_path), "ann_path": str(ann_path)}

    checks = {
        "certified_row_error": bank.max_certified_row_error <= bank.epsilon + 1e-7,
        "embedding_payload_reduction_at_least_80_percent": ledger["embedding_payload_ratio"] <= 0.20,
        "total_reduction_at_least_80_percent": ledger["total_ratio"] <= 0.20,
        "mean_recall_loss_at_most_1_percent": query_report["mean_raw_vs_ann_recall_loss"] <= 0.01,
    }
    checks["c2_star_empirical_target"] = all(checks.values())
    return {
        "dataset": config.name,
        "source_url": config.source_url,
        "source_sha256": actual_sha,
        "source": source_metadata,
        "normalization": "L2-normalized train and query rows; maximum inner product equals angular ranking",
        "stream_protocol": {
            "generation_size": args.generation_size,
            "rank": config.rank,
            "rank_fraction": config.rank / source_metadata["dimension"],
            "code_dtype": "float16",
            "epsilon_calibration_quantile": args.calibration_quantile,
            "fixed_epsilon": epsilon,
            "top_k": args.k,
            "hnsw_m": args.hnsw_m,
            "hnsw_ef_construction": args.ef_construction,
            "hnsw_ef_search": args.ef_search,
            "candidate_multiplier": args.candidate_multiplier,
        },
        "generations": generation_reports,
        "bank": {
            "count": bank.count,
            "exception_count": bank.exception_count,
            "exception_fraction": bank.exception_fraction,
            "max_certified_row_error": bank.max_certified_row_error,
        },
        "storage": ledger,
        "ann_build_seconds": ann_build_seconds,
        "queries": query_report,
        "persistence": persistence,
        "checks": checks,
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# C2* Real-Stream Benchmark",
        "",
        "Generated from the pinned ANN-Benchmarks files by `benchmarks/run_real_streams.py`.",
        "All ratios include the components named in the storage ledger; `total_ratio` includes HNSW.",
        "",
        "| Dataset | N × d | r | ε | Exceptions | Payload ratio | Total ratio | Raw→factor R@k | Raw→ANN R@k | C2* target |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["datasets"]:
        source = item["source"]
        protocol = item["stream_protocol"]
        query = item["queries"]
        lines.append(
            "| {dataset} | {n:,} × {d} | {rank} | {epsilon:.5f} | {exceptions:.2%} | {payload:.2%} | "
            "{total:.2%} | {factor:.2%} | {ann:.2%} | {target} |".format(
                dataset=item["dataset"],
                n=source["stream_train_count"],
                d=source["dimension"],
                rank=protocol["rank"],
                epsilon=protocol["fixed_epsilon"],
                exceptions=item["bank"]["exception_fraction"],
                payload=item["storage"]["embedding_payload_ratio"],
                total=item["storage"]["total_ratio"],
                factor=query["raw_vs_factor_recall_at_k"]["mean"],
                ann=query["raw_vs_ann_recall_at_k"]["mean"],
                target="PASS" if item["checks"]["c2_star_empirical_target"] else "FAIL",
            )
        )
    lines.extend(
        [
            "",
            "The target requires the certified row bound, at least 80% total storage reduction, and at most 1% mean Recall@k loss.",
            "A failed target is a measured boundary of the C2* assumptions, not a theorem failure.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", metavar="DATASET")
    parser.add_argument("--data-directory", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--runtime-directory", type=Path, default=Path("artifacts/runtime"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/c2_real_stream_benchmark_report.json"))
    parser.add_argument("--markdown-output", type=Path, default=Path("artifacts/C2_REAL_STREAM_BENCHMARK.md"))
    parser.add_argument("--max-train", type=int, default=200_000)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--generation-size", type=int, default=50_000)
    parser.add_argument("--calibration-quantile", type=float, default=0.95)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--hnsw-m", type=int, default=8)
    parser.add_argument("--ef-construction", type=int, default=160)
    parser.add_argument("--ef-search", type=int, default=160)
    parser.add_argument("--candidate-multiplier", type=int, default=8)
    parser.add_argument("--persist", action="store_true")
    args = parser.parse_args()
    if args.max_train <= 0 or args.queries <= 0 or args.generation_size <= 0 or args.k <= 0:
        parser.error("sample sizes and k must be positive")
    if not 0.0 < args.calibration_quantile < 1.0:
        parser.error("calibration quantile must lie strictly between zero and one")
    names = args.datasets or sorted(CONFIGS)
    unknown = sorted(set(names).difference(CONFIGS))
    if unknown:
        parser.error("unknown datasets: %s" % ", ".join(unknown))

    started = time.perf_counter()
    datasets = [benchmark_dataset(CONFIGS[name], args) for name in names]
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.perf_counter() - started,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(markdown_report(report), encoding="utf-8")
    print("wrote", args.output)
    print("wrote", args.markdown_output)


if __name__ == "__main__":
    main()
