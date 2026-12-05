"""Fonctions utilitaires partagées : preprocessing, masque d'actions,
décodage des actions et sauvegarde/chargement des paramètres.

L'observation de l'environnement generals.io est composée de :
  - 9 plans spatiaux (H, W) : armies, generals, cities, mountains,
    owned_cells, opponent_cells, neutral_cells, fog_cells, structures_in_fog
  - 5 scalaires : owned_land_count, owned_army_count, opponent_land_count,
    opponent_army_count, timestep

L'espace d'action est aplati en un vecteur de H*W*8 + 1 :
  - index 0..H*W*8-1 : déplacer depuis une case (8 = 4 directions x 2 splits)
  - index H*W*8     : action "pass" (ne rien faire)
"""
import pickle

import jax
import jax.numpy as jnp

from generals import compute_valid_move_mask


# ---------------------------------------------------------------------------
# Sauvegarde / chargement des poids
# ---------------------------------------------------------------------------
def save_params(params, filename="best_agent.pkl"):
    """Sérialise les paramètres du modèle (pytree JAX) dans un fichier pickle."""
    with open(filename, "wb") as f:
        pickle.dump(params, f)
    print(f"Paramètres sauvegardés dans {filename}")


def load_params(filename="best_agent.pkl"):
    """Recharge des paramètres précédemment sauvegardés."""
    with open(filename, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
@jax.jit
def preprocess_for_agent(obs_dict, max_army=500, max_timestep=500):
    """Version standard : 9 canaux spatiaux bruts + 5 scalaires log-normalisés.

    Retourne (spatial_obs (H, W, 9), scalar_obs (5,)).
    """
    H, W = obs_dict.armies.shape
    max_land = H * W
    spatial_obs = jnp.stack(
        [
            obs_dict.armies,
            obs_dict.generals,
            obs_dict.cities,
            obs_dict.mountains,
            obs_dict.owned_cells,
            obs_dict.opponent_cells,
            obs_dict.neutral_cells,
            obs_dict.fog_cells,
            obs_dict.structures_in_fog,
        ],
        axis=-1,
    )
    scalar_obs = jnp.array(
        [
            jnp.log1p(obs_dict.owned_land_count / max_land),
            jnp.log1p(obs_dict.owned_army_count / max_army),
            jnp.log1p(obs_dict.opponent_land_count / max_land),
            jnp.log1p(obs_dict.opponent_army_count / max_army),
            jnp.log1p(obs_dict.timestep / max_timestep),
        ]
    )
    return spatial_obs, scalar_obs


@jax.jit
def preprocess_for_agent2(obs_dict, max_army=500, max_timestep=500):
    """Variante utilisée pour le meilleur modèle (GRU_multiple) : 12 canaux
    spatiaux qui distinguent explicitement les troupes/territoires propres
    de ceux de l'adversaire, + 5 scalaires log-normalisés.

    Retourne (spatial_obs (H, W, 12), scalar_obs (5,)).
    """
    H, W = obs_dict.armies.shape
    max_land = H * W
    spatial_obs = jnp.stack(
        [
            jnp.log1p(obs_dict.armies * obs_dict.owned_cells) / jnp.log1p(max_army),
            jnp.log1p(obs_dict.armies * obs_dict.opponent_cells) / jnp.log1p(max_army),
            obs_dict.generals * obs_dict.owned_cells,
            obs_dict.generals * obs_dict.opponent_cells,
            obs_dict.cities * obs_dict.owned_cells,
            obs_dict.cities * obs_dict.opponent_cells,
            obs_dict.mountains,
            obs_dict.owned_cells,
            obs_dict.opponent_cells,
            obs_dict.neutral_cells,
            obs_dict.fog_cells,
            obs_dict.structures_in_fog,
        ],
        axis=-1,
    )
    scalar_obs = jnp.array(
        [
            jnp.log1p(obs_dict.owned_land_count) / jnp.log1p(max_land),
            jnp.log1p(obs_dict.owned_army_count) / jnp.log1p(max_army),
            jnp.log1p(obs_dict.opponent_land_count) / jnp.log1p(max_land),
            jnp.log1p(obs_dict.opponent_army_count) / jnp.log1p(max_army),
            obs_dict.timestep / max_timestep,
        ]
    )
    return spatial_obs, scalar_obs


# ---------------------------------------------------------------------------
# Masque d'actions valides
# ---------------------------------------------------------------------------
@jax.jit
def compute_mask(obs):
    """Aplatit le masque de coups valides en un vecteur booléen (H*W*8 + 1,)."""
    valid_move_mask = compute_valid_move_mask(obs.armies, obs.owned_cells, obs.mountains)
    return flatten_mask(valid_move_mask)


@jax.jit
def flatten_mask(valid_move_mask):
    """Transforme un masque (H, W, 4) en (H*W*8 + 1,) : chaque direction est
    dupliquée (split mitad / split total) et on ajoute toujours l'action pass."""
    valid_move_mask = jnp.concatenate([valid_move_mask, valid_move_mask], axis=2)
    moves_mask = valid_move_mask[:, :, :8].reshape(-1)
    pass_mask = jnp.array([True])
    return jnp.concatenate([moves_mask, pass_mask])


# ---------------------------------------------------------------------------
# Décodage action -> format Generals [pass, row, col, direction, split]
# ---------------------------------------------------------------------------
@jax.jit
def decode_action_jax(action_idx, H, W):
    """Décode un index aplati (0..H*W*8) en action Generals [pass, r, c, d, s].

    - inner_idx 0-3 : déplacement total (split=0), 4-7 : moitié (split=1)
    - direction = inner_idx % 4
    """
    num_spatial_actions = H * W * 8

    is_pass = action_idx == num_spatial_actions
    spatial_idx = jnp.where(is_pass, 0, action_idx)

    cell_idx = spatial_idx // 8
    inner_idx = spatial_idx % 8

    row = cell_idx // W
    col = cell_idx % W

    direction = inner_idx % 4
    is_split = inner_idx >= 4

    return jnp.array(
        [
            is_pass.astype(jnp.int32),
            jnp.where(is_pass, 0, row).astype(jnp.int32),
            jnp.where(is_pass, 0, col).astype(jnp.int32),
            jnp.where(is_pass, 0, direction).astype(jnp.int32),
            jnp.where(is_pass, 0, is_split).astype(jnp.int32),
        ]
    )
