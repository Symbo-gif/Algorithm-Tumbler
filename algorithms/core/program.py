# Copyright 2025 Damien Davison, Michael Maillet, and Sacha Davison, Recursive AI Devs
# SPDX-License-Identifier: Apache-2.0
import copy
from .node import ASTNode


class InputNode(ASTNode):
    """Leaf that reads a named value from the execution inputs."""

    def __init__(self, name, output_type):
        super().__init__([], output_type)
        self.name = name

    def __repr__(self):
        return f'InputNode({self.name})'


def is_unbound(node):
    """True for a function value: declared inputs but no bound children."""
    return bool(node.input_types) and not node.children


def subtree_nodes(root):
    """Every node reachable from root, each listed once."""
    seen, order, stack = set(), [], [root]
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            order.append(node)
            stack.extend(node.children)
    return order


class Program:
    def __init__(self, nodes, edges, output=None):
        # Legacy edges may point either way. Children define execution.
        self.output = output if output is not None else (nodes[-1] if nodes else None)
        self.nodes = []
        active, done = set(), set()

        def visit(node):
            if node in active:
                raise ValueError('Program contains cycles')
            if node in done:
                return
            if len(node.children) != len(node.input_types):
                # An unbound child is a function value (a map callback, say).
                # It is passed to its parent as is, so the root cannot be one.
                if node is self.output or not is_unbound(node):
                    raise ValueError('Invalid arity')
            active.add(node)
            for child, expected in zip(node.children, node.input_types):
                if not is_unbound(child) and child.output_type != expected:
                    raise TypeError('Type mismatch')
                visit(child)
            active.remove(node)
            done.add(node)
            self.nodes.append(node)

        if self.output is not None:
            visit(self.output)

    @property
    def edges(self):
        return {n: list(n.children) for n in self.nodes}

    @property
    def input_names(self):
        """Names read by the program, in execution order, without repeats."""
        names = []
        for n in self.nodes:
            if isinstance(n, InputNode) and n.name not in names:
                names.append(n.name)
        return names

    def execute(self, inputs):
        values = {}
        for n in self.nodes:
            if isinstance(n, InputNode):
                values[n] = inputs[n.name]
            elif is_unbound(n):
                values[n] = n
            else:
                values[n] = n.execute([values[c] for c in n.children])
        return values.get(self.output)

    def ast_size(self):
        return sum(1 + len(n.children) for n in self.nodes)

    def copy(self):
        return copy.deepcopy(self)

    def extract_subtree(self, target):
        return copy.deepcopy(target)

    def substitute_subtree(self, target, replacement):
        if not any(n is target for n in self.nodes):
            raise ValueError('Target not in program')
        if target.output_type != replacement.output_type:
            raise TypeError('Replacement output type mismatch')
        first = {}
        new_replacement = copy.deepcopy(replacement, first)
        # Nodes above the target change, so they are copied again. Any other
        # node the replacement shares with this program keeps a single copy.
        changed = {target}
        for n in self.nodes:
            if any(c in changed for c in n.children):
                changed.add(n)
        memo = {
            id(n): first[id(n)]
            for n in subtree_nodes(replacement)
            if n not in changed
        }
        memo[id(target)] = new_replacement
        return Program([], {}, output=copy.deepcopy(self.output, memo))

    def __repr__(self):
        return f'Program(nodes={len(self.nodes)})'
