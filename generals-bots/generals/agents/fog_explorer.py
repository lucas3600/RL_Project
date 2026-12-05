import jax.numpy as jnp

from generals.core.observation import Observation

from .agent import Agent
from ._fog_explorer_logic import fog_explorer_action


class FogExplorerAgent(Agent):
    """Agent that prioritizes revealing fog of war above all else."""

    def __init__(self, id: str = "FogExplorer"):
        super().__init__(id)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        return fog_explorer_action(key, observation)

    def reset(self):
        pass