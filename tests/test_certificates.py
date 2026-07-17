import numpy as np

from c2_memory import FrozenBasisBank, exact_scan_with_certificate


def test_decoded_margin_certificate_implies_raw_topk_set() -> None:
    vectors = np.asarray(
        [
            [5.0, 0.0],
            [4.0, 0.0],
            [0.5, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    bank = FrozenBasisBank(dimension=2, rank=1, epsilon=0.01)
    bank.add_generation(vectors, np.arange(4), basis=np.asarray([[1.0], [0.0]], dtype=np.float32))
    query = np.asarray([1.0, 0.0], dtype=np.float32)

    certificate = exact_scan_with_certificate(bank, query, 2)
    raw_order = np.argsort(-(vectors @ query), kind="stable")[:2]

    assert certificate.compression_certified
    np.testing.assert_array_equal(certificate.ids, raw_order)


def test_small_boundary_margin_is_not_certified() -> None:
    vectors = np.asarray([[1.0, 0.0], [0.99, 0.0]], dtype=np.float32)
    bank = FrozenBasisBank(dimension=2, rank=1, epsilon=0.01)
    bank.add_generation(vectors, np.arange(2), basis=np.asarray([[1.0], [0.0]], dtype=np.float32))

    certificate = exact_scan_with_certificate(bank, np.asarray([1.0, 0.0], dtype=np.float32), 1)
    assert not certificate.compression_certified
