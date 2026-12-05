import jax.numpy as jnp

from generals.core.observation import Observation

from .agent import Agent
from ._counter_attack_logic import counter_attack_action


class CounterAttackAgent(Agent):
    """Agent that consolidates troops on enemy borders and retaliates when attacked."""

    def __init__(self, id: str = "CounterAttack"):
        super().__init__(id)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        return counter_attack_action(key, observation)

    def reset(self):
        pass