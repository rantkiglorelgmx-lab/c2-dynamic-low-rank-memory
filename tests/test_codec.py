from pathlib import Path

import numpy as np
import pytest

from c2_memory import FrozenBasisBank, IntegrityError


def _fixture_bank() -> tuple[FrozenBasisBank, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12)
    basis, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    codes = rng.normal(size=(48, 3)).astype(np.float32)
    vectors = (codes @ basis.T).astype(np.float32)
    vectors += rng.normal(scale=2e-4, size=vectors.shape).astype(np.float32)
    vectors[-1] += np.asarray([0, 0, 0, 0, 0, 0, 0, 2], dtype=np.float32)
    ids = np.arange(100, 148, dtype=np.int64)
    bank = FrozenBasisBank(dimension=8, rank=3, epsilon=0.01)
    bank.add_generation(vectors, ids, basis=basis.astype(np.float32))
    return bank, vectors, ids


def test_residual_gate_and_exact_exceptions() -> None:
    bank, vectors, ids = _fixture_bank()
    decoded = bank.decoded_vectors_for(ids)
    errors = np.linalg.norm(vectors - decoded, axis=1)

    assert bank.count == vectors.shape[0]
    assert bank.exception_count == 1
    assert np.max(errors) <= bank.epsilon + 1e-7
    np.testing.assert_array_equal(bank.exception_ids, ids[-1:])
    np.testing.assert_array_equal(bank.decoded_vectors_for(ids[-1:]), vectors[-1:])


def test_factor_scan_matches_brute_decoded_scan() -> None:
    bank, _vectors, _ids = _fixture_bank()
    query = np.linspace(-0.7, 0.8, bank.dimension, dtype=np.float32)
    actual_ids, actual_scores = bank.exact_scan(query, k=9)
    decoded_ids, decoded = bank.decoded_items()
    expected_order = np.lexsort((decoded_ids, -(decoded @ query)))[:9]

    np.testing.assert_array_equal(actual_ids, decoded_ids[expected_order])
    np.testing.assert_allclose(actual_scores, (decoded @ query)[expected_order], rtol=2e-6, atol=2e-6)


def test_storage_ledger_accounts_for_every_component() -> None:
    bank, _vectors, _ids = _fixture_bank()
    ledger = bank.storage_ledger(ann_bytes=1234, extra_bytes=77)

    assert ledger["raw_bytes"] == bank.count * bank.dimension * 4
    assert ledger["embedding_payload_bytes"] == (
        ledger["basis_bytes"] + ledger["code_bytes"] + ledger["exception_bytes"]
    )
    assert ledger["codec_bytes"] == ledger["embedding_payload_bytes"] + ledger["id_bytes"] + 77
    assert ledger["total_bytes"] == ledger["codec_bytes"] + 1234


def test_persistence_round_trip_and_no_overwrite(tmp_path: Path) -> None:
    bank, _vectors, ids = _fixture_bank()
    target = tmp_path / "bank"
    bank.save(target)
    restored = FrozenBasisBank.load(target)

    assert restored.storage_ledger() == bank.storage_ledger()
    np.testing.assert_allclose(restored.decoded_vectors_for(ids), bank.decoded_vectors_for(ids))
    with pytest.raises(FileExistsError):
        bank.save(target)


def test_persistence_detects_tampering(tmp_path: Path) -> None:
    bank, _vectors, _ids = _fixture_bank()
    target = bank.save(tmp_path / "bank")
    generation = target / "generation-00000.npz"
    with generation.open("ab") as handle:
        handle.write(b"tampered")

    with pytest.raises(IntegrityError):
        FrozenBasisBank.load(target)


def test_ids_must_be_globally_unique() -> None:
    bank, vectors, ids = _fixture_bank()
    with pytest.raises(ValueError, match="already exist"):
        bank.add_generation(vectors[:1], ids[:1])
