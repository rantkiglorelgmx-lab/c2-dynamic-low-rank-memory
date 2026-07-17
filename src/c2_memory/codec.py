"""Frozen-basis streaming codec with exact residual-gated exceptions.

The codec intentionally does not center generations: each decoded item has the
factor form ``B @ z`` from C2. A basis is fitted once, frozen, and never used to
rewrite prior generations. Every item is decoded immediately after coefficient
quantization. Items exceeding the declared L2 error are stored exactly.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


FORMAT_VERSION = 1
PathLike = Union[str, os.PathLike]


class IntegrityError(RuntimeError):
    """Raised when a persisted bank fails manifest or checksum validation."""


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    input_count: int
    fit_count: int
    compressed_count: int
    exception_count: int
    residual_max: float
    residual_mean: float
    residual_p95: float
    basis_seconds: float = 0.0
    encode_seconds: float = 0.0


@dataclass
class FrozenGeneration:
    """One immutable low-rank generation."""

    basis: np.ndarray
    ids: np.ndarray
    codes: np.ndarray
    stats: GenerationStats

    def validate(self, dimension: int, rank: int, code_dtype: np.dtype) -> None:
        if self.basis.shape != (dimension, rank):
            raise ValueError("basis shape does not match bank")
        if self.basis.dtype != np.float32:
            raise ValueError("basis must use float32")
        if self.ids.ndim != 1 or self.ids.dtype != np.int64:
            raise ValueError("generation ids must be one-dimensional int64")
        if self.codes.shape != (self.ids.size, rank):
            raise ValueError("code shape does not match generation ids and rank")
        if self.codes.dtype != code_dtype:
            raise ValueError("code dtype does not match bank")
        if not np.isfinite(self.basis).all() or not np.isfinite(self.codes).all():
            raise ValueError("generation contains non-finite values")


def _as_float32_matrix(values: np.ndarray, dimension: Optional[int] = None) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32, order="C")
    if matrix.ndim != 2:
        raise ValueError("vectors must be a two-dimensional array")
    if dimension is not None and matrix.shape[1] != dimension:
        raise ValueError("vector dimension does not match bank")
    if not np.isfinite(matrix).all():
        raise ValueError("vectors contain NaN or infinity")
    return matrix


def _topk(ids: np.ndarray, scores: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    if k < 0:
        raise ValueError("k must be nonnegative")
    if ids.size != scores.size:
        raise ValueError("ids and scores must have equal length")
    take = min(k, ids.size)
    if take == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    if take == ids.size:
        candidates = np.arange(ids.size)
    else:
        candidates = np.argpartition(scores, -take)[-take:]
    order = np.lexsort((ids[candidates], -scores[candidates]))
    selected = candidates[order]
    return ids[selected].astype(np.int64, copy=False), scores[selected].astype(np.float32, copy=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenBasisBank:
    """Append-only bank of frozen low-rank generations and exact exceptions."""

    def __init__(
        self,
        dimension: int,
        rank: int,
        epsilon: float,
        code_dtype: Union[str, np.dtype] = np.float16,
        raw_dtype: Union[str, np.dtype] = np.float32,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if rank <= 0 or rank > dimension:
            raise ValueError("rank must be in [1, dimension]")
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        self.dimension = int(dimension)
        self.rank = int(rank)
        self.epsilon = float(epsilon)
        self.code_dtype = np.dtype(code_dtype)
        self.raw_dtype = np.dtype(raw_dtype)
        if self.code_dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
            raise ValueError("code_dtype must be float16 or float32")
        if self.raw_dtype != np.dtype(np.float32):
            raise ValueError("raw_dtype must currently be float32")
        self.generations: List[FrozenGeneration] = []
        self._exception_id_parts: List[np.ndarray] = []
        self._exception_vector_parts: List[np.ndarray] = []
        self._id_locations: Optional[Dict[int, Tuple[str, int, int]]] = None

    @staticmethod
    def fit_basis(fit_vectors: np.ndarray, rank: int) -> np.ndarray:
        """Fit an uncentered PCA basis using the covariance eigendecomposition."""

        vectors = _as_float32_matrix(fit_vectors)
        if vectors.shape[0] == 0:
            raise ValueError("fit_vectors cannot be empty")
        if rank <= 0 or rank > vectors.shape[1]:
            raise ValueError("rank must be in [1, dimension]")
        covariance = vectors.T.astype(np.float64) @ vectors.astype(np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1][:rank]
        basis = np.asarray(eigenvectors[:, order], dtype=np.float32, order="C")
        # Eigh is orthonormal in float64; QR restores a tight float32 basis.
        basis, _ = np.linalg.qr(basis, mode="reduced")
        return np.asarray(basis, dtype=np.float32, order="C")

    @staticmethod
    def reconstruction_errors(
        vectors: np.ndarray,
        basis: np.ndarray,
        code_dtype: Union[str, np.dtype] = np.float16,
    ) -> np.ndarray:
        matrix = _as_float32_matrix(vectors, basis.shape[0])
        projected = matrix @ np.asarray(basis, dtype=np.float32)
        codes = projected.astype(np.dtype(code_dtype))
        decoded = codes.astype(np.float32) @ basis.T
        return np.linalg.norm(matrix - decoded, axis=1).astype(np.float32)

    @property
    def exception_ids(self) -> np.ndarray:
        if not self._exception_id_parts:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(self._exception_id_parts)

    @property
    def exception_vectors(self) -> np.ndarray:
        if not self._exception_vector_parts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.concatenate(self._exception_vector_parts, axis=0)

    @property
    def compressed_count(self) -> int:
        return sum(generation.ids.size for generation in self.generations)

    @property
    def exception_count(self) -> int:
        return sum(part.size for part in self._exception_id_parts)

    @property
    def count(self) -> int:
        return self.compressed_count + self.exception_count

    @property
    def exception_fraction(self) -> float:
        return self.exception_count / self.count if self.count else 0.0

    @property
    def max_certified_row_error(self) -> float:
        maxima = [generation.stats.residual_max for generation in self.generations]
        return max(maxima, default=0.0)

    def add_generation(
        self,
        vectors: np.ndarray,
        ids: Sequence[int],
        fit_vectors: Optional[np.ndarray] = None,
        basis: Optional[np.ndarray] = None,
        basis_seconds: float = 0.0,
        encode_seconds: float = 0.0,
    ) -> GenerationStats:
        """Freeze a generation and residual-gate every item.

        A caller may fit on a disjoint training split by passing ``fit_vectors``.
        Passing ``basis`` supports independently audited basis proposal systems.
        """

        matrix = _as_float32_matrix(vectors, self.dimension)
        item_ids = np.asarray(ids, dtype=np.int64)
        if item_ids.ndim != 1 or item_ids.size != matrix.shape[0]:
            raise ValueError("ids must be one-dimensional and match vector count")
        if np.unique(item_ids).size != item_ids.size:
            raise ValueError("ids within a generation must be unique")
        existing = self._all_id_set()
        overlap = existing.intersection(int(value) for value in item_ids)
        if overlap:
            raise ValueError("ids already exist in bank: %s" % sorted(overlap)[:5])
        fit = matrix if fit_vectors is None else _as_float32_matrix(fit_vectors, self.dimension)
        if basis is None:
            frozen_basis = self.fit_basis(fit, self.rank)
        else:
            frozen_basis = np.asarray(basis, dtype=np.float32, order="C")
            if frozen_basis.shape != (self.dimension, self.rank):
                raise ValueError("basis shape does not match bank")
            gram = frozen_basis.T @ frozen_basis
            if not np.allclose(gram, np.eye(self.rank), atol=2e-4, rtol=2e-4):
                raise ValueError("basis is not orthonormal")

        projected = matrix @ frozen_basis
        quantized = projected.astype(self.code_dtype)
        decoded = quantized.astype(np.float32) @ frozen_basis.T
        errors = np.linalg.norm(matrix - decoded, axis=1).astype(np.float32)
        compressed_mask = errors <= self.epsilon
        generation_index = len(self.generations)
        compressed_ids = np.asarray(item_ids[compressed_mask], dtype=np.int64, order="C")
        codes = np.asarray(quantized[compressed_mask], dtype=self.code_dtype, order="C")
        exception_ids = np.asarray(item_ids[~compressed_mask], dtype=np.int64, order="C")
        exception_vectors = np.asarray(matrix[~compressed_mask], dtype=np.float32, order="C")
        compressed_errors = errors[compressed_mask]
        stats = GenerationStats(
            generation=generation_index,
            input_count=int(matrix.shape[0]),
            fit_count=int(fit.shape[0]),
            compressed_count=int(compressed_ids.size),
            exception_count=int(exception_ids.size),
            residual_max=float(compressed_errors.max(initial=0.0)),
            residual_mean=float(compressed_errors.mean()) if compressed_errors.size else 0.0,
            residual_p95=float(np.quantile(compressed_errors, 0.95)) if compressed_errors.size else 0.0,
            basis_seconds=float(basis_seconds),
            encode_seconds=float(encode_seconds),
        )
        generation = FrozenGeneration(frozen_basis, compressed_ids, codes, stats)
        generation.validate(self.dimension, self.rank, self.code_dtype)
        self.generations.append(generation)
        self._exception_id_parts.append(exception_ids)
        self._exception_vector_parts.append(exception_vectors)
        self._id_locations = None
        return stats

    def _all_id_set(self) -> set:
        values = set()
        for generation in self.generations:
            values.update(int(value) for value in generation.ids)
        for part in self._exception_id_parts:
            values.update(int(value) for value in part)
        return values

    def _ensure_locations(self) -> Dict[int, Tuple[str, int, int]]:
        if self._id_locations is None:
            locations: Dict[int, Tuple[str, int, int]] = {}
            for generation_index, generation in enumerate(self.generations):
                for row, value in enumerate(generation.ids):
                    locations[int(value)] = ("code", generation_index, row)
            offset = 0
            for part_index, ids in enumerate(self._exception_id_parts):
                for row, value in enumerate(ids):
                    locations[int(value)] = ("exception", part_index, row)
                offset += ids.size
            self._id_locations = locations
        return self._id_locations

    def decoded_vectors_for(self, ids: Iterable[int]) -> np.ndarray:
        requested = [int(value) for value in ids]
        result = np.empty((len(requested), self.dimension), dtype=np.float32)
        locations = self._ensure_locations()
        for output_row, value in enumerate(requested):
            try:
                kind, group, row = locations[value]
            except KeyError as exc:
                raise KeyError("unknown memory id %d" % value) from exc
            if kind == "code":
                generation = self.generations[group]
                result[output_row] = generation.codes[row].astype(np.float32) @ generation.basis.T
            else:
                result[output_row] = self._exception_vector_parts[group][row]
        return result

    def score_ids(self, query: np.ndarray, ids: Iterable[int]) -> np.ndarray:
        vector = np.asarray(query, dtype=np.float32)
        if vector.shape != (self.dimension,):
            raise ValueError("query dimension does not match bank")
        decoded = self.decoded_vectors_for(ids)
        return (decoded @ vector).astype(np.float32)

    def decoded_items(self) -> Tuple[np.ndarray, np.ndarray]:
        id_parts: List[np.ndarray] = []
        vector_parts: List[np.ndarray] = []
        for generation in self.generations:
            id_parts.append(generation.ids)
            vector_parts.append(generation.codes.astype(np.float32) @ generation.basis.T)
        if self.exception_count:
            id_parts.append(self.exception_ids)
            vector_parts.append(self.exception_vectors)
        if not id_parts:
            return np.empty(0, dtype=np.int64), np.empty((0, self.dimension), dtype=np.float32)
        return np.concatenate(id_parts), np.concatenate(vector_parts, axis=0)

    def exact_scan(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        vector = np.asarray(query, dtype=np.float32)
        if vector.shape != (self.dimension,):
            raise ValueError("query dimension does not match bank")
        id_parts: List[np.ndarray] = []
        score_parts: List[np.ndarray] = []
        for generation in self.generations:
            if generation.ids.size:
                projected_query = vector @ generation.basis
                id_parts.append(generation.ids)
                score_parts.append(generation.codes.astype(np.float32) @ projected_query)
        if self.exception_count:
            id_parts.append(self.exception_ids)
            score_parts.append(self.exception_vectors @ vector)
        if not id_parts:
            return _topk(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), k)
        return _topk(np.concatenate(id_parts), np.concatenate(score_parts), k)

    def storage_ledger(self, ann_bytes: int = 0, extra_bytes: int = 0) -> Dict[str, Union[int, float]]:
        basis_bytes = sum(generation.basis.nbytes for generation in self.generations)
        code_bytes = sum(generation.codes.nbytes for generation in self.generations)
        exception_bytes = sum(part.nbytes for part in self._exception_vector_parts)
        id_bytes = sum(generation.ids.nbytes for generation in self.generations) + sum(
            part.nbytes for part in self._exception_id_parts
        )
        raw_bytes = self.count * self.dimension * self.raw_dtype.itemsize
        embedding_payload_bytes = basis_bytes + code_bytes + exception_bytes
        codec_bytes = embedding_payload_bytes + id_bytes + int(extra_bytes)
        total_bytes = codec_bytes + int(ann_bytes)
        return {
            "count": self.count,
            "dimension": self.dimension,
            "rank": self.rank,
            "generations": len(self.generations),
            "exception_count": self.exception_count,
            "exception_fraction": self.exception_fraction,
            "raw_bytes": raw_bytes,
            "basis_bytes": basis_bytes,
            "code_bytes": code_bytes,
            "exception_bytes": exception_bytes,
            "id_bytes": id_bytes,
            "extra_bytes": int(extra_bytes),
            "ann_bytes": int(ann_bytes),
            "embedding_payload_bytes": embedding_payload_bytes,
            "codec_bytes": codec_bytes,
            "total_bytes": total_bytes,
            "embedding_payload_ratio": embedding_payload_bytes / raw_bytes if raw_bytes else 0.0,
            "codec_ratio": codec_bytes / raw_bytes if raw_bytes else 0.0,
            "total_ratio": total_bytes / raw_bytes if raw_bytes else 0.0,
        }

    def save(self, target: PathLike) -> Path:
        """Persist to a new directory with SHA-256 checksums and atomic publication."""

        destination = Path(target)
        if destination.exists():
            raise FileExistsError("refusing to overwrite existing bank: %s" % destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=destination.name + ".tmp-", dir=str(destination.parent)))
        files = []
        try:
            for index, generation in enumerate(self.generations):
                filename = "generation-%05d.npz" % index
                path = temporary / filename
                np.savez(
                    path,
                    basis=generation.basis,
                    ids=generation.ids,
                    codes=generation.codes,
                )
                files.append({"name": filename, "sha256": _sha256(path), "bytes": path.stat().st_size})
            exception_path = temporary / "exceptions.npz"
            np.savez(exception_path, ids=self.exception_ids, vectors=self.exception_vectors)
            files.append(
                {
                    "name": exception_path.name,
                    "sha256": _sha256(exception_path),
                    "bytes": exception_path.stat().st_size,
                }
            )
            manifest = {
                "format_version": FORMAT_VERSION,
                "dimension": self.dimension,
                "rank": self.rank,
                "epsilon": self.epsilon,
                "code_dtype": self.code_dtype.str,
                "raw_dtype": self.raw_dtype.str,
                "count": self.count,
                "generation_stats": [asdict(generation.stats) for generation in self.generations],
                "files": files,
            }
            (temporary / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.replace(str(temporary), str(destination))
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return destination

    @classmethod
    def load(cls, source: PathLike) -> "FrozenBasisBank":
        directory = Path(source)
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != FORMAT_VERSION:
            raise IntegrityError("unsupported bank format version")
        records = manifest.get("files")
        if not isinstance(records, list) or len(records) != len(manifest.get("generation_stats", [])) + 1:
            raise IntegrityError("bank manifest has the wrong payload count")
        filenames = []
        for record in records:
            filename = record.get("name")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise IntegrityError("bank manifest contains an invalid payload name")
            filenames.append(filename)
        if len(set(filenames)) != len(filenames):
            raise IntegrityError("bank manifest contains duplicate payload names")
        for record in records:
            filename = record.get("name")
            path = directory / filename
            if not path.is_file() or path.stat().st_size != record["bytes"] or _sha256(path) != record["sha256"]:
                raise IntegrityError("bank file failed integrity check: %s" % filename)
        bank = cls(
            dimension=int(manifest["dimension"]),
            rank=int(manifest["rank"]),
            epsilon=float(manifest["epsilon"]),
            code_dtype=np.dtype(manifest["code_dtype"]),
            raw_dtype=np.dtype(manifest["raw_dtype"]),
        )
        stats_records = manifest["generation_stats"]
        for index, stats_record in enumerate(stats_records):
            with np.load(directory / ("generation-%05d.npz" % index), allow_pickle=False) as payload:
                generation = FrozenGeneration(
                    basis=np.asarray(payload["basis"], dtype=np.float32, order="C"),
                    ids=np.asarray(payload["ids"], dtype=np.int64, order="C"),
                    codes=np.asarray(payload["codes"], dtype=bank.code_dtype, order="C"),
                    stats=GenerationStats(**stats_record),
                )
            generation.validate(bank.dimension, bank.rank, bank.code_dtype)
            if (
                generation.stats.generation != index
                or generation.stats.compressed_count != generation.ids.size
                or generation.stats.input_count
                != generation.stats.compressed_count + generation.stats.exception_count
                or generation.stats.residual_max > bank.epsilon + 1e-7
            ):
                raise IntegrityError("generation statistics do not match payload")
            bank.generations.append(generation)
        with np.load(directory / "exceptions.npz", allow_pickle=False) as payload:
            exception_ids = payload["ids"]
            exception_vectors = payload["vectors"]
            if exception_ids.ndim != 1 or exception_ids.dtype != np.int64:
                raise IntegrityError("exception ids have invalid shape or dtype")
            if exception_vectors.shape != (exception_ids.size, bank.dimension):
                raise IntegrityError("exception vectors have invalid shape")
            if exception_vectors.dtype != np.float32 or not np.isfinite(exception_vectors).all():
                raise IntegrityError("exception vectors have invalid dtype or values")
            bank._exception_id_parts = [np.asarray(exception_ids, dtype=np.int64, order="C")]
            bank._exception_vector_parts = [np.asarray(exception_vectors, dtype=np.float32, order="C")]
        if bank.count != int(manifest["count"]):
            raise IntegrityError("manifest count does not match payload")
        if sum(generation.stats.exception_count for generation in bank.generations) != bank.exception_count:
            raise IntegrityError("exception statistics do not match payload")
        if len(bank._all_id_set()) != bank.count:
            raise IntegrityError("persisted bank contains duplicate ids")
        return bank
