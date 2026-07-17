from pathlib import Path

import numpy as np

from c2_memory import FrozenBasisBank, HNSWBankIndex, IntegrityError


def test_hnsw_generation_indexes_recover_exact_factor_topk(tmp_path: Path) -> None:
    rng = np.random.default_rng(44)
    dimension = 18
    rank = 6
    bank = FrozenBasisBank(dimension=dimension, rank=rank, epsilon=0.03)
    for generation in range(3):
        basis, _ = np.linalg.qr(rng.normal(size=(dimension, rank)))
        codes = rng.normal(size=(600, rank)).astype(np.float32)
        vectors = (codes @ basis.T).astype(np.float32)
        vectors += rng.normal(scale=8e-4, size=vectors.shape).astype(np.float32)
        start = generation * vectors.shape[0]
        bank.add_generation(
            vectors,
            np.arange(start, start + vectors.shape[0], dtype=np.int64),
            basis=basis.astype(np.float32),
        )

    index = HNSWBankIndex(bank, m=24, ef_construction=240, ef_search=250).build()
    recalls = []
    for query in rng.normal(size=(20, dimension)).astype(np.float32):
        exact_ids, _ = bank.exact_scan(query, 10)
        ann_ids, ann_scores = index.search(query, 10, candidate_multiplier=8)
        recalls.append(len(set(exact_ids).intersection(ann_ids)) / 10)
        expected_scores = bank.score_ids(query, ann_ids)
        np.testing.assert_allclose(ann_scores, expected_scores, rtol=2e-6, atol=2e-6)

    assert np.mean(recalls) >= 0.99
    target = index.save(tmp_path / "ann")
    assert (target / "manifest.json").is_file()
    assert index.serialized_bytes() > 0
    restored = HNSWBankIndex.load(bank, target)
    query = rng.normal(size=dimension).astype(np.float32)
    expected_ids, expected_scores = index.search(query, 10, candidate_multiplier=8)
    actual_ids, actual_scores = restored.search(query, 10, candidate_multiplier=8)
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_allclose(actual_scores, expected_scores)


def test_empty_bank_search() -> None:
    bank = FrozenBasisBank(dimension=4, rank=2, epsilon=0.1)
    index = HNSWBankIndex(bank).build()
    ids, scores = index.search(np.ones(4, dtype=np.float32), 10)
    assert ids.size == 0
    assert scores.size == 0


def test_zero_k_does_not_query_hnsw() -> None:
    bank = FrozenBasisBank(dimension=2, rank=1, epsilon=0.1)
    bank.add_generation(
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        np.asarray([7]),
        basis=np.asarray([[1.0], [0.0]], dtype=np.float32),
    )
    index = HNSWBankIndex(bank).build()
    ids, scores = index.search(np.ones(2, dtype=np.float32), 0)
    assert ids.size == 0
    assert scores.size == 0


def test_ann_reload_detects_tampering(tmp_path: Path) -> None:
    bank = FrozenBasisBank(dimension=2, rank=1, epsilon=0.1)
    bank.add_generation(
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.asarray([7, 8]),
        basis=np.asarray([[1.0], [0.0]], dtype=np.float32),
    )
    target = HNSWBankIndex(bank).build().save(tmp_path / "ann")
    path = target / "generation-00000.bin"
    with path.open("ab") as handle:
        handle.write(b"tampered")
    try:
        HNSWBankIndex.load(bank, target)
    except IntegrityError as error:
        assert "integrity" in str(error)
    else:
        raise AssertionError("tampered ANN index was accepted")
