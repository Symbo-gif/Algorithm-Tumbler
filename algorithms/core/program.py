# Copyright 2025 Damien Davison, Michael Maillet, and Sacha Davison, Recursive AI Devs
# SPDX-License-Identifier: Apache-2.0

import copy
from .node import ASTNode


class Program:
    def __init__(self, nodes, edges):
        self.nodes = nodes
        self.edges = edges
        self._validate()

    def _validate(self):
        done, active = set(), set()

        def visit(node):
            if node in active:
                raise ValueError('Program contains cycles')
            if node in done:
                return
            active.add(node)
            for child in self.edges.get(node, []):
                visit(child)
            active.remove(node)
            done.add(node)

        for node in self.nodes:
            visit(node)
            for i, child in enumerate(node.children):
                if child.output_type != node.input_types[i]:
                    raise TypeError(f'Type mismatch in {node}')

    def execute(self, inputs):
        memo = {}

        def evaluate(node):
            if node not in memo:
                memo[node] = node.execute([evaluate(c) for c in node.children])
            return memo[node]

        return evaluate(self.nodes[-1]) if self.nodes else None

    def ast_size(self):
        return sum(1 + len(n.children) for n in self.nodes)

    def copy(self):
        return copy.deepcopy(self)

    def extract_subtree(self, target: ASTNode):
        return copy.deepcopy(target)

    def substitute_subtree(self, target: ASTNode, replacement: ASTNode):
        if not any(n is target for n in self.nodes):
            raise ValueError('Target not in program')
        if target.output_type != replacement.output_type:
            raise TypeError('Replacement output type mismatch')
        # Redirect every reference in one copy operation, including edge keys.
        memo = {id(target): copy.deepcopy(replacement)}
        nodes, edges = copy.deepcopy((self.nodes, self.edges), memo)
        edges[nodes[next(i for i, n in enumerate(self.nodes) if n is target)]] = memo[id(target)].children.copy()
        return Program(nodes, edges)

    def __repr__(self):
        return f'Program(nodes={len(self.nodes)})'
