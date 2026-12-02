from __future__ import annotations

from dataclasses import dataclass
import torch
from pruning.nnprune.structures import gated_structure


@dataclass(frozen=True)
class GatedGroup:
    gate: str
    up: str
    down: str

    @property
    def names(self):
        return self.gate, self.up, self.down


def gated_dead(gate, up, down):
    parameters = {"gate": (gate, None), "up": (up, None), "down": (down, None)}
    return gated_structure(parameters, tuple(parameters)).satisfied(parameters)


@torch.no_grad()
def canonicalize_gated(gate, up, down):
    parameters = {"gate": (gate, None), "up": (up, None), "down": (down, None)}
    structure = gated_structure(parameters, tuple(parameters))
    dead = structure.satisfied(parameters)
    structure.apply(parameters, dead.nonzero().flatten())
    return dead
