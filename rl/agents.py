"""Wrappers qui transforment un modèle entraîné (pytree de paramètres Flax)
en un `Agent` compatible avec l'environnement generals-bots.

Trois wrappers sont fournis :
  - SpatialTrueAgent : pour SpatialAgent (stateless)
  - MemoryTrueAgent  : pour MemoryAgent (garde les 2 frames précédentes)
  - GRUTrueAgent     : pour GRUAgent (garde le carry du ConvGRU)
"""
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.agents.agent import Agent
from generals.core.observation import Observation

from .networks import GRUAgent, MemoryAgent, SpatialAgent
from .utils import (
    compute_mask,
    decode_action_jax,
    load_params,
    preprocess_for_agent,
    preprocess_for_agent2,
)


class SpatialTrueAgent(Agent):
    """Agent basé sur un SpatialAgent entraîné (aucune mémoire entre les coups)."""

    def __init__(self, model_params_path, grid_dims=(10, 10), id="Spatial"):
        super().__init__(id)
        self.network = SpatialAgent()
        self.model_params = load_params(model_params_path)
        self.grid_dims = list(grid_dims)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        spatial, scalar = preprocess_for_agent(observation)
        logits = self.network.apply(
            {"params": self.model_params}, spatial[None, ...], scalar[None, ...]
        )[0]
        masks = compute_mask(observation)
        masked_logits = jnp.where(masks, logits, -1e9)
        action_idx = jrandom.categorical(key, masked_logits)
        return decode_action_jax(action_idx, self.grid_dims[0], self.grid_dims[1]).T

    def reset(self):
        pass


class MemoryTrueAgent(Agent):
    """Agent basé sur un MemoryAgent : concatène les 3 dernières observations."""

    def __init__(self, model_params_path, grid_dims=(18, 18), id="Memory"):
        super().__init__(id)
        self.network = MemoryAgent()
        self.model_params = load_params(model_params_path)
        self.grid_dims = list(grid_dims)
        # Historique des deux coups précédents (spatial, scalaire)
        self._spatial1 = self._spatial2 = None
        self._scalar1 = self._scalar2 = jnp.zeros(5)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        spatial, scalar = preprocess_for_agent(observation)
        if self._spatial1 is None:
            self._spatial1 = jnp.zeros_like(spatial)
            self._spatial2 = jnp.zeros_like(spatial)
        spatial_history = jnp.concatenate(
            [self._spatial2[None, ...], self._spatial1[None, ...], spatial[None, ...]], axis=-1
        )
        scalar_history = jnp.concatenate(
            [self._scalar2[None, ...], self._scalar1[None, ...], scalar[None, ...]], axis=-1
        )
        logits = self.network.apply(
            {"params": self.model_params}, spatial_history, scalar_history
        )[0]
        masks = compute_mask(observation)
        masked_logits = jnp.where(masks, logits, -1e9)
        action_idx = jrandom.categorical(key, masked_logits)
        action = decode_action_jax(action_idx, self.grid_dims[0], self.grid_dims[1]).T

        # Mise à jour de l'historique
        self._spatial2, self._spatial1 = self._spatial1, spatial
        self._scalar2, self._scalar1 = self._scalar1, scalar
        return action

    def reset(self):
        self._spatial1 = self._spatial2 = None
        self._scalar1 = self._scalar2 = jnp.zeros(5)


class GRUTrueAgent(Agent):
    """Agent basé sur un GRUAgent : maintient le carry (état caché spatial) du GRU.

    Utilise le preprocessing `preprocess_for_agent2` (12 canaux)
    """

    def __init__(self, model_params_path, grid_dims=(18, 18), id="GRU"):
        super().__init__(id)
        self.network = GRUAgent()
        self.model_params = load_params(model_params_path)
        self.grid_dims = list(grid_dims)
        self.carry = None

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        spatial, scalar = preprocess_for_agent2(observation)
        if self.carry is None:
            self.carry = jnp.zeros(
                (1, self.grid_dims[0], self.grid_dims[1], self.network.gru_features)
            )
        self.carry, (logits, _value) = self.network.apply(
            {"params": self.model_params},
            self.carry,
            spatial[None, ...],
            scalar[None, ...],
        )
        logits = logits[0]
        masks = compute_mask(observation)
        masked_logits = jnp.where(masks, logits, -1e9)
        action_idx = jrandom.categorical(key, masked_logits)
        return decode_action_jax(action_idx, self.grid_dims[0], self.grid_dims[1]).T

    def reset(self):
        self.carry = None
