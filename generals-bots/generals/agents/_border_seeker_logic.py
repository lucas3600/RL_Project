"""JAX-compatible border-seeking agent logic."""
import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core.action import compute_valid_move_mask_obs, DIRECTIONS


@jax.jit
def border_seeker_action(key: jnp.ndarray, observation) -> jnp.ndarray:
    valid_mask = compute_valid_move_mask_obs(observation)
    H, W = observation.armies.shape
    N = H * W * 4

    valid_positions = jnp.argwhere(valid_mask, size=N, fill_value=-1)
    num_valid = jnp.sum(jnp.all(valid_positions >= 0, axis=-1))
    should_pass = num_valid == 0

    armies = observation.armies
    owned = observation.owned_cells
    opponent = observation.opponent_cells
    neutral = observation.neutral_cells

    def distance_to_border(r, c):
        return jnp.minimum(
            jnp.minimum(r, H - 1 - r),
            jnp.minimum(c, W - 1 - c),
        )

    def evaluate_move(idx):
        move = valid_positions[idx]
        is_valid = jnp.all(move >= 0)

        r, c, d = move
        di, dj = DIRECTIONS[d]
        nr = jnp.clip(r + di, 0, H - 1)
        nc = jnp.clip(c + dj, 0, W - 1)

        orig_armies = armies[r, c]
        dest_armies = armies[nr, nc]

        can_capture = orig_armies > dest_armies + 1
        is_owned_dest = owned[nr, nc]
        is_neutral_dest = neutral[nr, nc]
        is_opponent_dest = opponent[nr, nc]

        # --- BORDER HEURISTICS ---
        dist_before = distance_to_border(r, c)
        dist_after = distance_to_border(nr, nc)

        reaches_border = dist_after == 0
        border_gain = dist_before - dist_after

        # --- BASE SCORE ---
        score = orig_armies.astype(jnp.float32)

        # Capture preference
        score = jnp.where(is_neutral_dest, score * 1.5, score)
        score = jnp.where(is_opponent_dest, score * 2.0, score)

        # Border priority
        score = jnp.where(reaches_border, score * 20.0, score)
        score = jnp.where(border_gain > 0, score * (1.0 + border_gain), score)

        # Invalid moves
        score = jnp.where(can_capture & ~is_owned_dest & is_valid, score, 0.0)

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
        [
            should_pass.astype(jnp.int32),
            selected_move[0],
            selected_move[1],
            selected_move[2],
            jnp.int32(0),
        ],
        dtype=jnp.int32,
    )