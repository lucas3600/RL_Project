"""Architectures de réseaux de neurones (Flax/Linen) pour l'agent generals.io.

Trois familles de modèles ont été expérimentées :
  - SpatialAgent       : CNN "stateless" (une seule frame en entrée)
  - MemoryAgent        : même CNN, mais alimentée avec les 3 dernières frames
  - GRUAgent           : CNN + cellule ConvGRU (mémoire récurrente spatiale)
  - AdvancedGRUActor   : version Actor-Critic du GRU (tête de valeur en plus)

Toutes les architectures exposent le même espace de sortie :
  - `move_logits` : 8 logits par case (4 directions x {tout déplacer, moitié})
  - `pass_logit`  : 1 logit global pour l'action "ne rien faire"
Soit un vecteur de H*W*8 + 1 logits, aplati.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# 1. Agent spatial (CNN stateless)
# ---------------------------------------------------------------------------
class SpatialAgent(nn.Module):
    """CNN qui traite la grille courante + les scalaires globaux.

    Entrées :
      spatial_obs : (Batch, H, W, C)  canaux spatiaux (9 ou 12 selon le preprocessing)
      scalar_obs  : (Batch, 5)         compteurs globaux normalisés
    Sortie :
      logits : (Batch, H*W*8 + 1)
    """

    @nn.compact
    def __call__(self, spatial_obs, scalar_obs):
        # Flux spatial : deux convolutions 3x3
        x = nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(spatial_obs)
        x = nn.relu(x)
        x = nn.Conv(features=64, kernel_size=(3, 3), padding="SAME")(x)
        x = nn.relu(x)

        # Flux scalaire : petit MLP
        s = nn.Dense(features=16)(scalar_obs)
        s = nn.relu(s)

        # Fusion : on "étale" le vecteur scalaire sur toute la grille
        s_broad = jnp.tile(s[:, None, None, :], (1, x.shape[1], x.shape[2], 1))
        combined = jnp.concatenate([x, s_broad], axis=-1)  # (B, H, W, 64+16)

        # Tête de mouvement : conv 1x1 -> 8 logits par case, aplatis
        x = nn.Conv(features=64, kernel_size=(3, 3), padding="SAME")(combined)
        x = nn.relu(x)
        move_logits = nn.Conv(features=8, kernel_size=(1, 1))(x)
        move_logits = move_logits.reshape((spatial_obs.shape[0], -1))

        # Tête "pass" : pooling global + dense
        latent_global = jnp.mean(combined, axis=(1, 2))
        pass_logit = nn.Dense(features=1)(latent_global)

        return jnp.concatenate([move_logits, pass_logit], axis=-1)


# ---------------------------------------------------------------------------
# 2. Agent mémoire (3 frames empilées en canaux)
# ---------------------------------------------------------------------------
class MemoryAgent(nn.Module):
    """Même architecture que SpatialAgent, mais l'entrée spatiale contient
    les 3 dernières frames concaténées en canaux (d'où C = 27 ou 36)."""

    @nn.compact
    def __call__(self, spatial_obs, scalar_obs):
        x = nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(spatial_obs)
        x = nn.relu(x)
        x = nn.Conv(features=64, kernel_size=(3, 3), padding="SAME")(x)
        x = nn.relu(x)

        s = nn.Dense(features=32)(scalar_obs)
        s = nn.relu(s)
        s_broad = jnp.tile(s[:, None, None, :], (1, x.shape[1], x.shape[2], 1))
        combined = jnp.concatenate([x, s_broad], axis=-1)

        x = nn.Conv(features=64, kernel_size=(3, 3), padding="SAME")(combined)
        x = nn.relu(x)
        move_logits = nn.Conv(features=8, kernel_size=(1, 1))(x)
        move_logits = move_logits.reshape((spatial_obs.shape[0], -1))

        latent_global = jnp.mean(combined, axis=(1, 2))
        pass_logit = nn.Dense(features=1)(latent_global)

        return jnp.concatenate([move_logits, pass_logit], axis=-1)


# ---------------------------------------------------------------------------
# 3. Cellule GRU convolutive (mémoire spatiale récurrente)
# ---------------------------------------------------------------------------
class ConvGRUCell(nn.Module):
    """Cellule GRU dont l'état caché est une carte (H, W, features)."""

    features: int
    kernel_size: tuple = (3, 3)

    @nn.compact
    def __call__(self, carry, inputs):
        h = carry
        combined = jnp.concatenate([inputs, h], axis=-1)

        # Portes update (z) et reset (r) calculées en une seule conv
        gates = nn.Conv(features=2 * self.features, kernel_size=self.kernel_size, padding="SAME")(combined)
        z, r = jnp.split(nn.sigmoid(gates), 2, axis=-1)

        # État candidat
        combined_candidate = jnp.concatenate([inputs, r * h], axis=-1)
        h_tilde = nn.Conv(features=self.features, kernel_size=self.kernel_size, padding="SAME")(combined_candidate)
        h_tilde = nn.tanh(h_tilde)

        new_h = (1 - z) * h + z * h_tilde
        return new_h, new_h


# ---------------------------------------------------------------------------
# 4. Agent GRU (meilleur modèle du projet, "GRU_multiple")
# ---------------------------------------------------------------------------
class GRUAgent(nn.Module):
    """CNN + ConvGRU. Le carry est l'état caché spatial du GRU.

    Entrées :
      carry       : (Batch, H, W, gru_features)  état caché précédent
      spatial_obs : (Batch, H, W, C)
      scalar_obs  : (Batch, 5)
    Sorties :
      new_carry : (Batch, H, W, gru_features)
      (logits, value) : logits (Batch, H*W*8+1) et valeur scalaire (Batch,)
    """

    gru_features: int = 32

    @nn.compact
    def __call__(self, carry, spatial_obs, scalar_obs):
        # Extraction de features spatiales
        pres = nn.Conv(features=32, kernel_size=(5, 5), padding="SAME")(spatial_obs)
        pres = nn.relu(pres)
        pres = nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(pres)
        pres = nn.relu(pres)

        # Passage dans la cellule GRU convolutive
        gru_input = nn.Conv(features=16, kernel_size=(1, 1))(spatial_obs)
        gru_cell = ConvGRUCell(features=self.gru_features, kernel_size=(3, 3))
        new_carry, memory = gru_cell(carry, gru_input)

        # Scalaires étalés sur la grille
        s = nn.Dense(features=16)(scalar_obs)
        s = nn.relu(s)
        s_broad = jnp.tile(s[:, None, None, :], (1, spatial_obs.shape[1], spatial_obs.shape[2], 1))

        combined = jnp.concatenate([pres, memory, s_broad], axis=-1)

        # Tête de politique
        x = nn.Conv(features=64, kernel_size=(3, 3), padding="SAME")(combined)
        x = nn.relu(x)
        move_logits = nn.Conv(features=8, kernel_size=(1, 1))(x)
        move_logits = move_logits.reshape((spatial_obs.shape[0], -1))

        latent_global = jnp.mean(combined, axis=(1, 2))
        pass_logit = nn.Dense(features=1)(latent_global)

        # Tête de valeur (utile pour Actor-Critic)
        v = nn.Dense(32)(latent_global)
        value = nn.Dense(1)(nn.relu(v))

        full_logits = jnp.concatenate([move_logits, pass_logit], axis=-1)
        return new_carry, (full_logits, value)


# ---------------------------------------------------------------------------
# 5. Actor-Critic avancé (blocs résiduels + FiLM + GRU)
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    features: int

    @nn.compact
    def __call__(self, x):
        residual = x
        x = nn.Conv(self.features, (3, 3), padding="SAME")(x)
        x = nn.relu(x)
        x = nn.Conv(self.features, (3, 3), padding="SAME")(x)
        return nn.relu(x + residual)


class AdvancedGRUActor(nn.Module):
    """Variante Actor-Critic : ResBlocks + modulation FiLM des scalaires + ConvGRU.

    Retourne (new_carry, (logits, value)).
    """

    gru_features: int = 64

    @nn.compact
    def __call__(self, carry, spatial_obs, scalar_obs):
        # 1. Extraction de features avec blocs résiduels
        x = nn.Conv(64, (3, 3), padding="SAME")(spatial_obs)
        for _ in range(3):
            x = ResBlock(64)(x)

        # 2. Intégration des scalaires par FiLM (modulation affine)
        s = nn.Dense(128)(scalar_obs)
        s = nn.relu(s)
        gamma = nn.Dense(64)(s)[:, None, None, :]
        beta = nn.Dense(64)(s)[:, None, None, :]
        x = x * gamma + beta

        # 3. Mémoire spatiale
        new_carry, memory = ConvGRUCell(features=self.gru_features, kernel_size=(3, 3))(carry, x)

        # 4. Têtes de sortie
        move_logits = nn.Conv(32, (3, 3), padding="SAME")(memory)
        move_logits = nn.relu(move_logits)
        move_logits = nn.Conv(8, (1, 1))(move_logits)

        global_features = jnp.mean(memory, axis=(1, 2))
        pass_logit = nn.Dense(1)(global_features)
        value = nn.Dense(1)(global_features)

        full_logits = jnp.concatenate(
            [move_logits.reshape((spatial_obs.shape[0], -1)), pass_logit], axis=-1
        )
        return new_carry, (full_logits, value)


# ---------------------------------------------------------------------------
# Utilitaire d'inférence
# ---------------------------------------------------------------------------
def select_action(params, model, spatial_obs, scalar_obs, mask, rng_key):
    """Applique le masque d'actions valides puis échantillonne dans les logits."""
    logits = model.apply(params, spatial_obs, scalar_obs)
    masked_logits = jnp.where(mask, logits, -1e9)
    return jax.random.categorical(rng_key, masked_logits)
