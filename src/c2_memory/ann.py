"""HNSW integration for frozen-basis generations."""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from .codec import FrozenBasisBank, IntegrityError, _topk

try:
    import hnswlib
except ImportError as error:  # pragma: no cover - exercised by dependency checks
    hnswlib = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


PathLike = Union[str, os.PathLike]
ANN_FORMAT_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class HNSWBankIndex:
    """One HNSW inner-product index per frozen basis plus an exception index."""

    def __init__(
        self,
        bank: FrozenBasisBank,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 100,
        random_seed: int = 17,
    ) -> None:
        if hnswlib is None:
            raise RuntimeError("hnswlib is required for ANN integration") from _IMPORT_ERROR
        if m <= 0 or ef_construction <= 0 or ef_search <= 0:
            raise ValueError("HNSW parameters must be positive")
        self.bank = bank
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.random_seed = int(random_seed)
        self.generation_indexes: List[Optional[object]] = []
        self.exception_index: Optional[object] = None
        self._serialized_bytes: Optional[int] = None

    @staticmethod
    def _build_index(
        vectors: np.ndarray,
        ids: np.ndarray,
        m: int,
        ef_construction: int,
        ef_search: int,
        random_seed: int,
    ) -> Optional[object]:
        if ids.size == 0:
            return None
        index = hnswlib.Index(space="ip", dim=vectors.shape[1])
        index.init_index(
            max_elements=int(ids.size),
            ef_construction=ef_construction,
            M=m,
            random_seed=random_seed,
        )
        index.add_items(np.asarray(vectors, dtype=np.float32), ids)
        index.set_ef(max(ef_search, 2))
        return index

    def build(self) -> "HNSWBankIndex":
        self.generation_indexes = []
        for offset, generation in enumerate(self.bank.generations):
            self.generation_indexes.append(
                self._build_index(
                    generation.codes.astype(np.float32),
                    generation.ids,
                    self.m,
                    self.ef_construction,
                    self.ef_search,
                    self.random_seed + offset,
                )
            )
        self.exception_index = self._build_index(
            self.bank.exception_vectors,
            self.bank.exception_ids,
            self.m,
            self.ef_construction,
            self.ef_search,
            self.random_seed + len(self.bank.generations),
        )
        self._serialized_bytes = None
        return self

    def search(
        self,
        query: np.ndarray,
        k: int,
        candidate_multiplier: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(self.generation_indexes) != len(self.bank.generations):
            raise RuntimeError("index must be built before search")
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive")
        if k < 0:
            raise ValueError("k must be nonnegative")
        vector = np.asarray(query, dtype=np.float32)
        if vector.shape != (self.bank.dimension,):
            raise ValueError("query dimension does not match bank")
        if k == 0:
            return _topk(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), k)
        candidate_ids: List[np.ndarray] = []
        requested = max(k * candidate_multiplier, k)
        for generation, index in zip(self.bank.generations, self.generation_indexes):
            if index is None:
                continue
            take = min(requested, generation.ids.size)
            projected = np.asarray(vector @ generation.basis, dtype=np.float32).reshape(1, -1)
            labels, _distances = index.knn_query(projected, k=take)
            candidate_ids.append(labels[0].astype(np.int64, copy=False))
        if self.exception_index is not None:
            take = min(requested, self.bank.exception_count)
            labels, _distances = self.exception_index.knn_query(vector.reshape(1, -1), k=take)
            candidate_ids.append(labels[0].astype(np.int64, copy=False))
        if not candidate_ids:
            return _topk(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), k)
        unique_ids = np.unique(np.concatenate(candidate_ids))
        scores = self.bank.score_ids(vector, unique_ids)
        return _topk(unique_ids, scores, k)

    def _write(self, directory: Path) -> int:
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        for generation, index in enumerate(self.generation_indexes):
            if index is None:
                records.append({"generation": generation, "file": None, "bytes": 0, "sha256": None})
            else:
                filename = "generation-%05d.bin" % generation
                path = directory / filename
                index.save_index(str(path))
                records.append(
                    {
                        "generation": generation,
                        "file": filename,
                        "bytes": path.stat().st_size,
                        "sha256": _sha256(path),
                    }
                )
        exception_record = None
        if self.exception_index is not None:
            path = directory / "exceptions.bin"
            self.exception_index.save_index(str(path))
            exception_record = {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        manifest = {
            "format_version": ANN_FORMAT_VERSION,
            "m": self.m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "random_seed": self.random_seed,
            "generations": records,
            "exception": exception_record,
            "bank_count": self.bank.count,
            "bank_dimension": self.bank.dimension,
            "bank_rank": self.bank.rank,
            "bank_generation_counts": [int(generation.ids.size) for generation in self.bank.generations],
            "bank_exception_count": self.bank.exception_count,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return sum(path.stat().st_size for path in directory.iterdir() if path.is_file())

    def save(self, target: PathLike) -> Path:
        destination = Path(target)
        if destination.exists():
            raise FileExistsError("refusing to overwrite existing ANN index: %s" % destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=destination.name + ".tmp-", dir=str(destination.parent)))
        try:
            self._serialized_bytes = self._write(temporary)
            os.replace(str(temporary), str(destination))
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return destination

    @classmethod
    def load(cls, bank: FrozenBasisBank, source: PathLike) -> "HNSWBankIndex":
        directory = Path(source)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != ANN_FORMAT_VERSION:
            raise IntegrityError("unsupported ANN format version")
        expected = {
            "bank_count": bank.count,
            "bank_dimension": bank.dimension,
            "bank_rank": bank.rank,
            "bank_generation_counts": [int(generation.ids.size) for generation in bank.generations],
            "bank_exception_count": bank.exception_count,
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise IntegrityError("ANN manifest does not match bank: %s" % key)

        result = cls(
            bank,
            m=int(manifest["m"]),
            ef_construction=int(manifest["ef_construction"]),
            ef_search=int(manifest["ef_search"]),
            random_seed=int(manifest["random_seed"]),
        )

        def verified_path(record: dict) -> Path:
            filename = record["file"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise IntegrityError("invalid ANN payload filename")
            path = directory / filename
            if (
                not path.is_file()
                or path.stat().st_size != int(record["bytes"])
                or _sha256(path) != record["sha256"]
            ):
                raise IntegrityError("ANN payload failed integrity check: %s" % filename)
            return path

        records = manifest["generations"]
        if len(records) != len(bank.generations):
            raise IntegrityError("ANN generation count does not match bank")
        for generation, record in enumerate(records):
            if int(record["generation"]) != generation:
                raise IntegrityError("ANN generations are not sequential")
            if record["file"] is None:
                if bank.generations[generation].ids.size != 0:
                    raise IntegrityError("ANN payload is missing a nonempty generation")
                result.generation_indexes.append(None)
                continue
            path = verified_path(record)
            index = hnswlib.Index(space="ip", dim=bank.rank)
            index.load_index(str(path), max_elements=int(bank.generations[generation].ids.size))
            index.set_ef(max(result.ef_search, 2))
            result.generation_indexes.append(index)

        exception_record = manifest["exception"]
        if exception_record is not None:
            path = verified_path(exception_record)
            index = hnswlib.Index(space="ip", dim=bank.dimension)
            index.load_index(str(path), max_elements=bank.exception_count)
            index.set_ef(max(result.ef_search, 2))
            result.exception_index = index
        elif bank.exception_count:
            raise IntegrityError("ANN payload is missing nonempty exceptions")
        result._serialized_bytes = sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
        return result

    def serialized_bytes(self) -> int:
        if self._serialized_bytes is not None:
            return self._serialized_bytes
        with tempfile.TemporaryDirectory(prefix="c2-hnsw-size-") as directory:
            self._serialized_bytes = self._write(Path(directory) / "ann")
        return self._serialized_bytes
