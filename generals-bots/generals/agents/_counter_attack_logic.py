"""JAX-compatible counter-attack agent logic (internal module)."""
import jax
import jax.numpy as jnp
import jax.random as jrandom
from generals.core.action import compute_valid_move_mask_obs, DIRECTIONS


@jax.jit
def counter_attack_action(key: jnp.ndarray, observation) -> jnp.ndarray:
    """
    Counter-attack agent that consolidates troops on enemy-border cells.

    Strategy:
    1. Identify "front cells" = owned cells adjacent to at least one opponent cell
    2. If no front exists, fall back to consolidating around owned cities/generals
    3. Score moves:
       - From a non-front cell → toward the nearest front cell (consolidation)
       - From a front cell    → attack opponent cell if can capture (retaliation)
    4. Always prefer retaliating when the enemy is in contact.
    """
    valid_mask = compute_valid_move_mask_obs(observation)
    H, W = observation.armies.shape
    N = H * W * 4

    valid_positions = jnp.argwhere(valid_mask, size=N, fill_value=-1)
    num_valid = jnp.sum(jnp.all(valid_positions >= 0, axis=-1))
    should_pass = num_valid == 0

    # ------------------------------------------------------------------ #
    # 1. Build adjacency maps                                              #
    # ------------------------------------------------------------------ #
    owned = observation.owned_cells          # (H, W) bool
    opponent = observation.opponent_cells    # (H, W) bool
    cities = observation.cities              # (H, W) bool  — important buildings
    armies = observation.armies              # (H, W) int

    # front_cell[r,c] = owned AND touches at least one opponent neighbour
    def _touches_opponent(r, c):
        return jnp.any(jnp.array([
            opponent[jnp.clip(r - 1, 0, H - 1), c],
            opponent[jnp.clip(r + 1, 0, H - 1), c],
            opponent[r, jnp.clip(c - 1, 0, W - 1)],
            opponent[r, jnp.clip(c + 1, 0, W - 1)],
        ]))

    front_map = jax.vmap(
        jax.vmap(lambda r, c: owned[r, c] & _touches_opponent(r, c),
                 in_axes=(None, 0)),
        in_axes=(0, None)
    )(jnp.arange(H), jnp.arange(W))           # (H, W) bool

    any_front = jnp.any(front_map)

    # fallback rally points: owned cities/generals, else any owned cell
    owned_cities = owned & cities
    any_owned_city = jnp.any(owned_cities)
    rally_map = jnp.where(any_front, front_map,
                 jnp.where(any_owned_city, owned_cities, owned))

    # ------------------------------------------------------------------ #
    # 2. Score every candidate move                                        #
    # ------------------------------------------------------------------ #
    def evaluate_move(idx):
        move = valid_positions[idx]
        is_valid = jnp.all(move >= 0)

        orig_row, orig_col, direction = move[0], move[1], move[2]
        di, dj = DIRECTIONS[direction]
        dest_row = jnp.clip(orig_row + di, 0, H - 1)
        dest_col = jnp.clip(orig_col + dj, 0, W - 1)

        orig_armies = armies[orig_row, orig_col]
        dest_armies = armies[dest_row, dest_col]

        is_opponent_dest  = opponent[dest_row, dest_col]
        is_dest_owned     = observation.owned_cells[dest_row, dest_col]
        is_dest_rally     = rally_map[dest_row, dest_col]
        orig_is_front     = front_map[orig_row, orig_col]

        can_capture  = orig_armies > dest_armies + 1
        has_surplus  = orig_armies > 2          # keep at least 1 troop behind

        score = jnp.float32(0)

        # --- A. RETALIATION: front cell attacks adjacent opponent --------
        retaliation_score = (
            orig_armies.astype(jnp.float32) * 20.0   # strong incentive
            * jnp.float32(3.0)                        # extra vs opponent
        )
        is_retaliation = orig_is_front & is_opponent_dest & can_capture
        score = jnp.where(is_retaliation, retaliation_score, score)

        # --- B. CONSOLIDATION: non-front cell moves toward rally point ---
        # moving INTO a rally/front cell pools troops there
        consolidation_score = orig_armies.astype(jnp.float32) * 5.0
        # bonus if destination is itself a front cell (direct reinforcement)
        consolidation_score = jnp.where(
            is_dest_rally,
            consolidation_score * 2.0,
            consolidation_score
        )
        is_consolidation = (~orig_is_front) & is_dest_owned & has_surplus
        score = jnp.where(is_consolidation, consolidation_score, score)

        # --- C. FRONT HOLDS: front cell reinforces adjacent front cell ---
        # (sideways movement to balance the line)
        hold_score = orig_armies.astype(jnp.float32) * 3.0
        is_hold = orig_is_front & is_dest_rally & is_dest_owned & has_surplus
        score = jnp.where(is_hold, hold_score, score)

        # invalidate if no surplus or move illegal
        score = jnp.where(is_valid & has_surplus, score, jnp.float32(0))
        return score

    scores = jax.vmap(evaluate_move)(jnp.arange(N))

    # If nothing scored (all moves lack surplus, etc.) fall back to uniform
    total_score = jnp.sum(scores)
    probs = jnp.where(
        total_score > 0,
        scores,
        jnp.where(
            jnp.arange(N) < num_valid,
            jnp.ones(N),
            jnp.zeros(N),
        )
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