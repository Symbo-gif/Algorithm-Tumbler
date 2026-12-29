import pytest
from algorithms.core.node import ASTNode
from algorithms.core.program import InputNode, Program
from algorithms.core.types import INT


def test_inputs_and_replacement():
    x = InputNode('x', INT)
    root = ASTNode([INT, INT], INT, [x, x])
    root.execute = lambda args: sum(args) + 1
    p = Program([root, x], {}, output=root)
    for i in (-10, 0, 5):
        assert p.execute({'x': i}) == 2 * i + 1
    with pytest.raises(KeyError):
        p.execute({})
    q = p.substitute_subtree(x, root)
    assert len(q.nodes) == 3
    assert q.execute({'x': 2}) == 11
    assert p.execute({'x': 2}) == 5


def test_invalid_graphs():
    n = ASTNode([INT], INT)
    with pytest.raises(ValueError, match='arity'):
        Program([n], {})
    n.children.append(n)
    with pytest.raises(ValueError, match='cycles'):
        Program([n], {})
