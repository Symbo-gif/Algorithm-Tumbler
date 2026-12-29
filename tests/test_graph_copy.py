from algorithms.core.node import ASTNode
from algorithms.core.program import Program
from algorithms.core.types import INT


def test_shared_leaf_copy_and_replacement():
    leaf = ASTNode([], INT)
    root = ASTNode([INT, INT], INT, [leaf, leaf])
    parent = Program([leaf, root], {root: [leaf, leaf]})
    clone = parent.copy()
    a, b = clone.nodes
    assert a is not leaf and b is not root
    assert clone.edges[b][0] is b.children[1] is a
    donor = ASTNode([], INT)
    donor.tag = 'donor'
    child = parent.substitute_subtree(leaf, donor)
    x, y = child.nodes
    assert x is not donor and y is not root
    assert x.tag == 'donor'
    assert child.edges[y][0] is y.children[0] is y.children[1] is x
    assert root.children == parent.edges[root] == [leaf, leaf]
    assert not hasattr(leaf, 'tag')
