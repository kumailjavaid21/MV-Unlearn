import numpy as np

from mvunlearn.v8.audit import compare_arrays, limbs, probes_for_case


def test_signed_zero_is_not_a_byte_match():
    comparison = compare_arrays(np.array([0.]), np.array([-0.]))
    assert comparison['values_equal']
    assert not comparison['equal']
    assert comparison['max_abs_diff'] == 0
    assert comparison['hash_unlearned'] != comparison['hash_cold']


def test_integer_limbs_reconstruct_large_statistics_without_float_conversion():
    values = np.array([0, 2**32 - 1, 2**32, 2**61 + 1, -1], dtype=np.int64)
    high, low = limbs(values)
    np.testing.assert_array_equal(values, (high << 32) + low)
    worse = np.array([2**61 + 2], dtype=np.int64)
    assert compare_arrays(values[3:4], worse)['max_abs_diff'] == 1


def test_short_probes_sort_actual_ids_and_keep_controls():
    ids = np.arange(301, 0, -1)
    context = dict(train_ids=ids, train=[ids[:, None]], never=[np.arange(501, 801)[:, None]])
    deleted = np.array([0, 5, 12])
    retained = np.setdiff1d(np.arange(len(ids)), deleted)
    priority = np.arange(len(ids))
    never_order = np.arange(299, -1, -1)
    probes, n_deleted, n_retained, n_never = probes_for_case(context, retained, deleted, priority, never_order, True)
    assert (n_deleted, n_retained, n_never) == (3, 200, 200)
    np.testing.assert_array_equal(probes[0][:3, 0], np.sort(ids[deleted]))
    np.testing.assert_array_equal(probes[0][3:203, 0], ids[retained[:200]])
    np.testing.assert_array_equal(probes[0][203:], context['never'][0][never_order[:200]])
