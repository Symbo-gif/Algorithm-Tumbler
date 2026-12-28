from copy import deepcopy
from algorithms.core.types import INT, FLOAT, LIST, DICT, ContainerType


def test_independent_graph_types():
    for t in (INT, LIST(INT), DICT(INT, LIST(FLOAT))):
        assert deepcopy(t) == deepcopy(t)
        assert {t: 1}[deepcopy(t)] == 1
    assert INT != FLOAT
    assert LIST(INT) != LIST(FLOAT)
    assert LIST(INT) != ContainerType(INT, 3)
    assert DICT(INT, FLOAT) != DICT(FLOAT, INT)
