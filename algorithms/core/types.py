# Copyright 2025 Damien Davison, Michael Maillet, and Sacha Davison, Recursive AI Devs
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from typing import Optional, Tuple, Union


class Type:
    pass


@dataclass(frozen=True)
class PrimitiveType(Type):
    name: str

    def __repr__(self):
        return f'PrimitiveType({self.name})'


@dataclass(frozen=True)
class ContainerType(Type):
    element_type: Union[Type, Tuple[Type, Type]]
    size: Optional[int] = None

    def __repr__(self):
        suffix = f', size={self.size}' if self.size is not None else ''
        return f'ContainerType({self.element_type}{suffix})'


INT = PrimitiveType('int')
FLOAT = PrimitiveType('float')
BOOL = PrimitiveType('bool')
STRING = PrimitiveType('str')


def LIST(element_type: Type) -> ContainerType:
    return ContainerType(element_type)


def DICT(key_type: Type, value_type: Type) -> ContainerType:
    return ContainerType((key_type, value_type))
