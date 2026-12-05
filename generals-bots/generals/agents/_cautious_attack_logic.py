"""JAX-compatible cautious attacker agent logic (internal module)."""
import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core.action import compute_valid_move_mask_obs, DIRECTIONS


@jax.jit
def cautious_attacker_action(key: jnp.ndarray, observation) -> jnp.ndarray:
    valid_mask = compute_valid_move_mask_obs(observation)
    H, W = observation.armies.shape
    N = H * W * 4

    valid_positions = jnp.argwhere(valid_mask, size=N, fill_value=-1)
    num_valid = jnp.sum(jnp.all(valid_positions >= 0, axis=-1))
    should_pass = num_valid == 0

    owned = observation.owned_cells
    opponent = observation.opponent_cells
    neutral = observation.neutral_cells
    armies = observation.armies

    total_own = jnp.sum(jnp.where(owned, armies, 0))
    total_opp = jnp.sum(jnp.where(opponent, armies, 0))
    stronger_than_enemy = total_own > total_opp

    def evaluate_move(idx):
        move = valid_positions[idx]
        is_valid = jnp.all(move >= 0)

        orig_row, orig_col, direction = move[0], move[1], move[2]
        di, dj = DIRECTIONS[direction]
        dest_row = jnp.clip(orig_row + di, 0, H - 1)
        dest_col = jnp.clip(orig_col + dj, 0, W - 1)

        orig_armies = armies[orig_row, orig_col]
        dest_armies = armies[dest_row, dest_col]

        is_opponent_dest = opponent[dest_row, dest_col]
        is_neutral_dest  = neutral[dest_row, dest_col]
        is_owned_dest    = owned[dest_row, dest_col]

        can_capture  = orig_armies > dest_armies + 1
        is_expansion = ~is_owned_dest & (is_opponent_dest | is_neutral_dest)

        # --- MODE ATTAQUE (ennemi visible et on est plus fort globalement) ---
        # Cible prioritaire : case ennemie frontière avec le MOINS de défenseurs
        # => score inversement proportionnel à dest_armies (moins il y a, plus le score est haut)
        attack_score = jnp.where(
            is_opponent_dest & can_capture & stronger_than_enemy,
            1000.0 / (dest_armies.astype(jnp.float32) + 1.0),
            0.0,
        )

        # --- MODE EXPANSION (pas d'ennemi ou trop faible) ---
        expand_score = orig_armies.astype(jnp.float32)
        expand_score = jnp.where(is_expansion & can_capture, expand_score * 10.0, expand_score)
        opponent_multiplier = jnp.where(is_opponent_dest, 2.0, 1.0)
        expand_score = jnp.where(is_expansion & can_capture, expand_score * opponent_multiplier, expand_score)
        expand_score = jnp.where(can_capture, expand_score, 0.0)

        any_opponent = jnp.any(opponent)
        score = jnp.where(any_opponent & stronger_than_enemy, attack_score, expand_score)
        score = jnp.where(is_valid, score, 0.0)

        return score

    scores = jax.vmap(evaluate_move)(jnp.arange(N))
    total_score = jnp.sum(scores)

    probs = jnp.where(
        total_score > 0,
        scores,
        jnp.where(jnp.arange(N) < num_valid, jnp.ones(N), jnp.zeros(N)),
    )
    probs = probs / (jnp.sum(probs) + 1e-8)

    move_idx = jrandom.choice(key, N, p=probs)
    selected_move = valid_positions[move_idx]

    return jnp.array(
        [should_pass.astype(jnp.int32), selected_move[0], selected_move[1], selected_move[2], jnp.int32(0)],
        dtype=jnp.int32,
    )