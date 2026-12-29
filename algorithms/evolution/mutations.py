# Copyright 2025 Damien Davison, Michael Maillet, and Sacha Davison, Recursive AI Devs
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random
from ..core.node import ASTNode, Component
from ..core.program import InputNode, Program, is_unbound, subtree_nodes


def _targets(program: Program):
    """Nodes that may be replaced. Function values stay with their parent."""
    return [n for n in program.nodes if not is_unbound(n)]


def bind_component(component: Component, program: Program, target: ASTNode, prng: random.Random) -> ASTNode:
    """Instantiate a component with its parameters wired into the program.

    Library patterns declare inputs but have no children. Arguments come from
    the target's own children when the signatures match, otherwise from nodes
    below the target or from the program's inputs. A parameter with no
    compatible source becomes a new named input.
    """
    node = component.instantiate()
    if not is_unbound(node):
        return node
    if [c.output_type for c in target.children] == list(node.input_types):
        node.children = list(target.children)
        return node
    pool = [n for n in subtree_nodes(target) if n is not target]
    pool += [n for n in program.nodes if isinstance(n, InputNode) and n not in pool]
    names = list(component.parameter_schema)
    children = []
    for i, wanted in enumerate(node.input_types):
        options = [n for n in pool if not is_unbound(n) and n.output_type == wanted]
        if options:
            children.append(prng.choice(options))
        else:
            children.append(InputNode(names[i] if i < len(names) else f'arg{i}', wanted))
    node.children = children
    return node


def subtree_mutation(program: Program, prng: random.Random, library: 'ComponentLibrary') -> Program:
    """Pick random subtree, replace with compatible component or randomize."""
    targets = _targets(program)
    if not targets:
        return program
    target_node = prng.choice(targets)
    output_type = target_node.output_type

    # Option 1: Replace with library component of matching type
    candidates = library.query_by_type(output_type) if hasattr(library, 'query_by_type') else []
    if candidates and prng.random() < 0.7:
        component = prng.choice(candidates)
        return program.substitute_subtree(target_node, bind_component(component, program, target_node, prng))

    # Option 2: Random mutation of node parameters (simplified)
    return program  # Placeholder


def crossover(p1: Program, p2: Program, prng: random.Random) -> Program:
    """Swap compatible subtrees between p1 and p2."""
    targets = _targets(p1)
    if not targets or not p2.nodes:
        return p1
    node1 = prng.choice(targets)
    # Find all nodes in p2 with same output type
    compatible = [n for n in _targets(p2) if n.output_type == node1.output_type]
    if not compatible:
        return p1.copy()  # No crossover possible
    node2 = prng.choice(compatible)
    return p1.substitute_subtree(node1, p2.extract_subtree(node2))


def guided_mutation(program: Program, objective_spec: str, prng: random.Random, library: 'ComponentLibrary') -> Program:
    """Mutation biased toward satisfying objective_spec."""
    matching = library.query_by_spec(objective_spec) if hasattr(library, 'query_by_spec') else []
    # Try to insert components known to help with objective_spec
    for _ in range(5):
        targets = _targets(program)
        if not targets:
            break
        target = prng.choice(targets)
        suitable = [c for c in matching if c.pattern.output_type == target.output_type]
        if not suitable:
            continue
        comp = prng.choice(suitable)
        program = program.substitute_subtree(target, bind_component(comp, program, target, prng))
    return program
