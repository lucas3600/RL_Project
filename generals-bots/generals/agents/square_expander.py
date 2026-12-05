import jax.numpy as jnp

from generals.core.observation import Observation

from .agent import Agent
from ._square_expander_logic import square_expander_action


class SquareExpanderAgent(Agent):
    """Agent that expands territory in a square shape."""

    def __init__(self, id: str = "SquareExpander"):
        super().__init__(id)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        return square_expander_action(key, observation)

    def reset(self):
        pass