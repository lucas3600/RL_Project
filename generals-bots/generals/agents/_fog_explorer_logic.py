"""JAX-compatible fog explorer agent logic (internal module)."""
import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core.action import compute_valid_move_mask_obs, DIRECTIONS


@jax.jit
def fog_explorer_action(key: jnp.ndarray, observation) -> jnp.ndarray:
    valid_mask = compute_valid_move_mask_obs(observation)
    H, W = observation.armies.shape
    N = H * W * 4

    valid_positions = jnp.argwhere(valid_mask, size=N, fill_value=-1)
    num_valid = jnp.sum(jnp.all(valid_positions >= 0, axis=-1))
    should_pass = num_valid == 0

    armies = observation.armies
    owned = observation.owned_cells
    fog_map = observation.fog_cells

    def count_fog_neighbors(r, c):
        return (
            fog_map[jnp.clip(r - 1, 0, H - 1), c].astype(jnp.float32)
            + fog_map[jnp.clip(r + 1, 0, H - 1), c].astype(jnp.float32)
            + fog_map[r, jnp.clip(c - 1, 0, W - 1)].astype(jnp.float32)
            + fog_map[r, jnp.clip(c + 1, 0, W - 1)].astype(jnp.float32)
        )

    fog_neighbor_map = jax.vmap(
        jax.vmap(lambda r, c: count_fog_neighbors(r, c), in_axes=(None, 0)),
        in_axes=(0, None)
    )(jnp.arange(H), jnp.arange(W))

    def evaluate_move(idx):
        move = valid_positions[idx]
        is_valid = jnp.all(move >= 0)

        orig_row, orig_col, direction = move[0], move[1], move[2]
        di, dj = DIRECTIONS[direction]
        dest_row = jnp.clip(orig_row + di, 0, H - 1)
        dest_col = jnp.clip(orig_col + dj, 0, W - 1)

        orig_armies = armies[orig_row, orig_col]
        dest_armies = armies[dest_row, dest_col]

        can_move = orig_armies > 1
        can_capture = orig_armies > dest_armies + 1

        dest_is_owned = owned[dest_row, dest_col]
        dest_is_fog = fog_map[dest_row, dest_col]

        fog_neighbors_at_dest = fog_neighbor_map[dest_row, dest_col]

        score = jnp.float32(0)

        direct_fog_score = 500.0 + fog_neighbors_at_dest * 100.0
        score = jnp.where(dest_is_fog & can_capture, direct_fog_score, score)

        border_fog_score = fog_neighbors_at_dest * 50.0
        score = jnp.where(~dest_is_fog & dest_is_owned & can_move, border_fog_score, score)
        score = jnp.where(~dest_is_fog & ~dest_is_owned & can_capture, border_fog_score * 1.5, score)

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