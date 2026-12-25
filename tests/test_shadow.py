import pytest
from quant_core.simulation.shadow import PaperOrder, marked_weights, standardized_move


def test_partial_and_restart():
    p = PaperOrder(-10).apply_fill("a", -3)
    assert p.apply_fill("a", -3) == p
    assert p.apply_fill("b", -7).filled == -10
    for order, qty in [(p, -8), (p, 1), (p.cancel(), -1)]:
        with pytest.raises(ValueError):
            order.apply_fill("b", qty)


def test_marks_and_scale():
    assert marked_weights([1, 2], [5, 5], 5) == [0.25, 0.5]
    assert standardized_move(2, [-1, 0, 1], 3) == 2
    with pytest.raises(ValueError):
        standardized_move(2, [], 3)
