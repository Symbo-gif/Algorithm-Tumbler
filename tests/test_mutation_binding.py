import random

from algorithms.core import INT, LIST, InputNode, MapNode, Program, UnaryOpNode
from algorithms.core.node import ASTNode
from algorithms.evolution.fitness import fitness
from algorithms.evolution.mutations import crossover, guided_mutation, subtree_mutation
from algorithms.library.manager import ComponentLibrary


def negate_x():
    return Program([], {}, output=UnaryOpNode('-', InputNode('x', INT)))


def factorial_only():
    lib = ComponentLibrary()
    lib.add(ComponentLibrary.seed_default().get('factorial'), 'factorial')
    return lib


def test_subtree_mutation_binds_library_components():
    parent = negate_x()
    seen = set()
    for seed in range(40):
        child = subtree_mutation(parent, random.Random(seed), factorial_only())
        seen.add(child.execute({'x': 3}))
        assert child.input_names == ['x']
    # factorial(x), -factorial(x), or the unchanged parent
    assert seen == {6, -6, -3}
    assert parent.execute({'x': 3}) == -3
    assert len(parent.nodes) == 2


def test_guided_mutation_skips_incompatible_types():
    lib = ComponentLibrary.seed_default()
    parent = negate_x()
    # Only the list-valued sorter matches, so nothing fits an int node.
    same = guided_mutation(parent, 'ascending', random.Random(0), lib)
    assert len(same.nodes) == 2
    assert same.execute({'x': 3}) == -3
    child = guided_mutation(parent, 'factorial', random.Random(0), lib)
    assert len(child.nodes) > len(parent.nodes)
    assert isinstance(child.execute({'x': 3}), int)
    assert parent.execute({'x': 3}) == -3


def test_new_parameter_becomes_named_input():
    lib = ComponentLibrary()
    lib.add(ComponentLibrary.seed_default().get('binary_search'), 'binary_search')
    child = guided_mutation(negate_x(), 'search', random.Random(1), lib)
    assert 'haystack' in child.input_names
    assert isinstance(child.execute({'x': 2, 'haystack': [1, 2, 6], 'needle': 2}), int)


def test_replacement_keeps_shared_nodes_single():
    calls = []
    x = InputNode('x', INT)
    shared = ASTNode([INT], INT, [x])
    shared.execute = lambda args: calls.append(1) or args[0] + 1
    old = ASTNode([INT], INT, [shared])
    old.execute = lambda args: args[0]
    root = ASTNode([INT, INT], INT, [old, shared])
    root.execute = sum
    parent = Program([], {}, output=root)
    new = ASTNode([INT], INT, [shared])
    new.execute = lambda args: args[0] * 10
    child = parent.substitute_subtree(old, new)
    assert len(child.nodes) == 4
    assert child.execute({'x': 1}) == 22
    assert len(calls) == 1
    assert parent.execute({'x': 1}) == 4


def test_function_valued_child_executes():
    fn = ComponentLibrary.seed_default().get('factorial').instantiate()
    program = Program([], {}, output=MapNode(fn, InputNode('xs', LIST(INT))))
    assert program.execute({'xs': [1, 3, 4]}) == [1, 6, 24]
    clone = crossover(program, program, random.Random(0))
    assert clone.execute({'xs': [3]}) == [6]


def test_fitness_binds_scalar_to_single_named_input():
    program = negate_x()
    assert fitness(program, [(3, -3), (0, 0)]) > 1.9
    assert fitness(program, [({'x': 3}, -3)]) > 0.9
