import jax.numpy as jnp

from generals.core.observation import Observation

from .agent import Agent
from ._border_seeker_logic import border_seeker_action


class BorderSeekerAgent(Agent):
    """Agent that prioritizes expansion toward map borders."""

    def __init__(self, id: str = "BorderSeeker"):
        super().__init__(id)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        return border_seeker_action(key, observation)

    def reset(self):
        pass