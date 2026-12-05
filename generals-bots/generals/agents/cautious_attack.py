import jax.numpy as jnp

from generals.core.observation import Observation

from .agent import Agent
from ._cautious_attack_logic import cautious_attacker_action


class CautiousAttackAgent(Agent):
    """Agent that only attacks when stronger than the enemy, targeting weakest border cells."""

    def __init__(self, id: str = "CautiousAttack"):
        super().__init__(id)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        return cautious_attacker_action(key, observation)

    def reset(self):
        pass