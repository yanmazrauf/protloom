from research.cafa5 import PILOTS, sample_key


def test_sample_order_is_independent_of_input_order():
    assert len(PILOTS) == 26
    ids = ["A", "B", "C"]
    assert sorted(ids, key=sample_key) == sorted(reversed(ids), key=sample_key)
