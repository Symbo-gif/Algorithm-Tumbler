# Copyright 2025 Damien Davison, Michael Maillet, and Sacha Davison, Recursive AI Devs
# SPDX-License-Identifier: Apache-2.0
import copy
from .node import ASTNode


class InputNode(ASTNode):
    def __init__(self, name, output_type):
        super().__init__([], output_type)
        self.name = name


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
                raise ValueError('Invalid arity')
            active.add(node)
            for child, expected in zip(node.children, node.input_types):
                if child.output_type != expected:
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

    def execute(self, inputs):
        values = {}
        for n in self.nodes:
            if isinstance(n, InputNode):
                values[n] = inputs[n.name]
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
        root = copy.deepcopy(self.output, {id(target): copy.deepcopy(replacement)})
        return Program([], {}, output=root)

    def __repr__(self):
        return f'Program(nodes={len(self.nodes)})'
