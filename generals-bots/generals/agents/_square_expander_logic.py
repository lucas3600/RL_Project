"""JAX-compatible square expander agent logic (internal module)."""
import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core.action import compute_valid_move_mask_obs, DIRECTIONS

MAX_HALF = 6  # pour une grille 12x12, demi-côté max = 6

@jax.jit
def square_expander_action(key: jnp.ndarray, observation) -> jnp.ndarray:
    valid_mask = compute_valid_move_mask_obs(observation)
    H, W = observation.armies.shape
    N = H * W * 4

    valid_positions = jnp.argwhere(valid_mask, size=N, fill_value=-1)
    num_valid = jnp.sum(jnp.all(valid_positions >= 0, axis=-1))
    should_pass = num_valid == 0

    armies = observation.armies
    owned = observation.owned_cells
    mountains = observation.mountains
    generals_map = observation.generals

    # Centre = position du général
    general_pos = jnp.argwhere(generals_map & owned, size=1, fill_value=0)
    gen_row = general_pos[0, 0].astype(jnp.float32)
    gen_col = general_pos[0, 1].astype(jnp.float32)

    # Montagnes adjacentes à owned = comptent comme territoire
    def mountain_adjacent_to_owned(r, c):
        return mountains[r, c] & (
            owned[jnp.clip(r - 1, 0, H - 1), c]
            | owned[jnp.clip(r + 1, 0, H - 1), c]
            | owned[r, jnp.clip(c - 1, 0, W - 1)]
            | owned[r, jnp.clip(c + 1, 0, W - 1)]
        )

    mountain_border = jax.vmap(
        jax.vmap(lambda r, c: mountain_adjacent_to_owned(r, c), in_axes=(None, 0)),
        in_axes=(0, None)
    )(jnp.arange(H), jnp.arange(W))

    effective_owned = owned | mountain_border

    # Taille fixe à la compilation
    halves = jnp.arange(1, MAX_HALF + 1, dtype=jnp.float32)

    def square_fill_ratio(half):
        rr = jnp.arange(H).astype(jnp.float32)
        cc = jnp.arange(W).astype(jnp.float32)
        in_square = (
            (jnp.abs(rr[:, None] - gen_row) <= half) &
            (jnp.abs(cc[None, :] - gen_col) <= half)
        )
        accessible = in_square & ~mountains
        total = jnp.sum(accessible).astype(jnp.float32)
        filled = jnp.sum(accessible & effective_owned).astype(jnp.float32)
        return filled / (total + 1e-8)

    ratios = jax.vmap(square_fill_ratio)(halves)

    incomplete = ratios < 0.95
    target_half = jnp.where(
        jnp.any(incomplete),
        halves[jnp.argmax(incomplete)],
        halves[-1]
    )

    def evaluate_move(idx):
        move = valid_positions[idx]
        is_valid = jnp.all(move >= 0)

        orig_row, orig_col, direction = move[0], move[1], move[2]
        di, dj = DIRECTIONS[direction]
        dest_row = jnp.clip(orig_row + di, 0, H - 1)
        dest_col = jnp.clip(orig_col + dj, 0, W - 1)

        orig_armies = armies[orig_row, orig_col]
        dest_armies = armies[dest_row, dest_col]

        dest_is_owned = owned[dest_row, dest_col]
        dest_is_mountain = mountains[dest_row, dest_col]
        can_capture = orig_armies > dest_armies + 1
        can_move = orig_armies > 1

        dr = jnp.abs(dest_row.astype(jnp.float32) - gen_row)
        dc = jnp.abs(dest_col.astype(jnp.float32) - gen_col)
        inside_target = (dr <= target_half) & (dc <= target_half)

        dist_to_edge = jnp.maximum(target_half - jnp.maximum(dr, dc), 0.0)

        capture_score = jnp.where(
            ~dest_is_owned & ~dest_is_mountain & inside_target & can_capture,
            900.0 - dist_to_edge * 50.0,
            0.0
        )

        orig_dr = jnp.abs(orig_row.astype(jnp.float32) - gen_row)
        orig_dc = jnp.abs(orig_col.astype(jnp.float32) - gen_col)
        moving_outward = (dr + dc) > (orig_dr + orig_dc)
        orig_inside = (orig_dr <= target_half) & (orig_dc <= target_half)

        push_score = jnp.where(
            dest_is_owned & orig_inside & moving_outward & can_move,
            100.0,
            0.0
        )

        score = jnp.maximum(capture_score, push_score)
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