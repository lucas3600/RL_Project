""" Entraînement du MemoryAgent (CNN à 3 frames) en self-play, en 18x18.

 Le modèle joue contre une version FIGÉE de lui-même (fixed_params), mise à
 jour toutes les 100 epochs. Cela évite que les deux copies n'apprennent à
 coopérer au lieu de combattre.

 Reward : identique aux autres scripts (+1/case, +5/case adverse conquise,
 +100 victoire, -50 défaite). REINFORCE, gamma = 0.98.

 Usage :
   python -m rl.train.train_memory
"""
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from generals import GeneralsEnv, get_observation

from ..networks import MemoryAgent
from ..utils import (
    compute_mask,
    decode_action_jax,
    load_params,
    preprocess_for_agent,
    save_params,
)

# ----------------------------- Hyperparamètres -----------------------------
BATCH_SIZE = 32
GRID_DIMS = (18, 18)
TRUNCATION = 500
N_EPOCHS = 500
STEPS_PER_EVAL = 500
N_SAMPLES = BATCH_SIZE * 8
GAMMA = 0.98
LR_INIT, LR_END = 1e-4, 1e-5
FREEZE_EVERY = 100       # le self-play passe sur la dernière version figée
OUTPUT_FILE = "best_agent-memory_selfplay.pkl"
PRETRAINED = None        # ex: "best_agent-18x18.pkl"


def main():
    env = GeneralsEnv(grid_dims=GRID_DIMS, truncation=TRUNCATION)
    step_vmap = jax.vmap(env.step)
    get_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))
    get_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))

    seed = int(time.time())
    key = jrandom.PRNGKey(seed)
    key, pool_key = jrandom.split(key)

    # Le MemoryAgent prend 3 frames spatiales (27 canaux) et 3 scalaires x5
    model = MemoryAgent()
    dummy_spat = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], 27))
    dummy_scal = jnp.zeros((1, 15))
    params = model.init(key, dummy_spat, dummy_scal)["params"]
    if PRETRAINED is not None:
        params = load_params(PRETRAINED)
    current_params = params
    fixed_params = params  # adversaire figé du self-play

    lr_sched = optax.linear_schedule(
        init_value=LR_INIT, end_value=LR_END, transition_steps=N_EPOCHS
    )
    optimizer = optax.adam(learning_rate=lr_sched)
    opt_state = optimizer.init(current_params)

    def init_history():
        z_spat = jnp.zeros((BATCH_SIZE, GRID_DIMS[0], GRID_DIMS[1], 9))
        z_scal = jnp.zeros((BATCH_SIZE, 5))
        return z_spat, z_scal

    @jax.jit
    def play_one_batch(params, fixed_params, key, states):
        @jax.jit
        def one_step(carry, _):
            (states, key, last_land, last_opp_cells, running_mask,
             sp_m2_j1, sp_m1_j1, sc_m2_j1, sc_m1_j1,
             sp_m2_j2, sp_m1_j2, sc_m2_j2, sc_m1_j2) = carry
            obs = get_obs_p0(states)

            # --- Joueur 0 : modèle en cours d'entraînement ---
            sp_j1, sc_j1 = jax.vmap(preprocess_for_agent)(obs)
            spatial_hist = jnp.concatenate([sp_m2_j1, sp_m1_j1, sp_j1], axis=-1)
            scalar_hist = jnp.concatenate([sc_m2_j1, sc_m1_j1, sc_j1], axis=-1)
            logits = model.apply({"params": params}, spatial_hist, scalar_hist)
            masks = jax.vmap(compute_mask)(obs)
            masked = jnp.where(masks, logits, -1e9)
            key, subkey = jrandom.split(key)
            action_idx = jrandom.categorical(subkey, masked)
            log_p = jax.nn.log_softmax(masked)
            selected_log_p = jnp.take_along_axis(
                log_p, action_idx[:, None], axis=-1
            ).squeeze()
            actions_p0 = decode_action_jax(action_idx, GRID_DIMS[0], GRID_DIMS[1]).T

            # --- Joueur 1 : version figée (self-play) ---
            obs_p1 = get_obs_p1(states)
            sp_j2, sc_j2 = jax.vmap(preprocess_for_agent)(obs_p1)
            spatial_hist2 = jnp.concatenate([sp_m2_j2, sp_m1_j2, sp_j2], axis=-1)
            scalar_hist2 = jnp.concatenate([sc_m2_j2, sc_m1_j2, sc_j2], axis=-1)
            logits2 = model.apply({"params": fixed_params}, spatial_hist2, scalar_hist2)
            masks2 = jax.vmap(compute_mask)(obs_p1)
            masked2 = jnp.where(masks2, logits2, -1e9)
            key, subkey = jrandom.split(key)
            action_idx2 = jrandom.categorical(subkey, masked2)
            actions_p1 = decode_action_jax(action_idx2, GRID_DIMS[0], GRID_DIMS[1]).T

            actions = jnp.stack([actions_p0, actions_p1], axis=1)
            timesteps, states = step_vmap(states, actions)

            # --- Reward shaping (identique aux autres scripts) ---
            current_land = timesteps.info.land[:, 0]
            reward = (current_land - last_land) * running_mask
            is_done = timesteps.info.winner != -1
            is_winner = timesteps.info.winner == 0
            just_finished = is_done & (running_mask > 0.5)
            reward += jnp.sum(last_opp_cells * obs.owned_cells, axis=(1, 2)) * 5
            reward = reward + jnp.where(just_finished & is_winner, 100.0, 0.0)
            reward = reward + jnp.where(just_finished & ~is_winner, -50.0, 0.0)

            next_mask = running_mask * (1.0 - is_done.astype(jnp.float32))
            return (
                states, key, current_land, obs.opponent_cells, next_mask,
                sp_m1_j1, sp_j1, sc_m1_j1, sc_j1,
                sp_m1_j2, sp_j2, sc_m1_j2, sc_j2,
            ), (selected_log_p, timesteps, reward, running_mask)

        sp0, sc0 = init_history()
        init_land = get_obs_p0(states).owned_land_count
        last_opp = get_obs_p0(states).opponent_cells
        mask = jnp.ones_like(init_land, dtype=jnp.float32)
        carry = (states, key, init_land, last_opp, mask,
                 sp0, sp0, sc0, sc0, sp0, sp0, sc0, sc0)
        _, (all_log_probs, all_timesteps, all_rewards, running_masks) = jax.lax.scan(
            one_step, carry, None, length=STEPS_PER_EVAL
        )

        def compute_returns(rewards, gamma=GAMMA):
            def scan_fn(fut, r):
                d = r + gamma * fut
                return d, d
            _, ret = jax.lax.scan(scan_fn, jnp.zeros(BATCH_SIZE), rewards, reverse=True)
            return ret

        returns = compute_returns(all_rewards)
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = -jnp.mean(all_log_probs * advantages)
        scores = all_rewards.sum(axis=0)
        n_victory = jnp.sum(jnp.any((all_timesteps.info.winner == 0) & (running_masks > 0.5), axis=0))
        n_defeat = jnp.sum(jnp.any((all_timesteps.info.winner == 1) & (running_masks > 0.5), axis=0))
        return loss, (scores, n_victory, n_defeat)

    grad_fn = jax.value_and_grad(play_one_batch, argnums=(0, 1), has_aux=True)

    logger = open("log_memory_selfplay.txt", "w")
    window = [time.time()]
    try:
        for epoch in range(N_EPOCHS):
            grads_acc = jax.tree_util.tree_map(jnp.zeros_like, current_params)
            loss_tot, v_tot, d_tot, score_tot = 0.0, 0.0, 0.0, 0.0
            for _ in range(N_SAMPLES // BATCH_SIZE):
                env.reset(pool_key)
                key, step_key = jrandom.split(key)
                states = jax.vmap(env.init_state)(jrandom.split(step_key, BATCH_SIZE))
                (loss_val, (scores, n_v, n_d)), grads = grad_fn(
                    current_params, fixed_params, step_key, states
                )
                v_tot += n_v
                d_tot += n_d
                score_tot += jnp.mean(scores)
                grads_acc = jax.tree_util.tree_map(
                    lambda g, ga: g + ga / (N_SAMPLES // BATCH_SIZE), grads, grads_acc
                )
                loss_tot += loss_val / (N_SAMPLES // BATCH_SIZE)
            updates, opt_state = optimizer.update(grads_acc, opt_state)
            current_params = optax.apply_updates(current_params, updates)

            msg = (f"Epoch {epoch} | Loss: {loss_tot:.4f} | "
                   f"Score: {score_tot:.1f} | V {v_tot / N_SAMPLES:.3f} D {d_tot / N_SAMPLES:.3f}")
            print(msg)
            logger.write(msg + "\n")
            logger.flush()

            window.append(time.time())
            if len(window) > 50:
                window.pop(0)
            if epoch != 0 and epoch % FREEZE_EVERY == 0:
                print("Self-play : on fige la dernière version comme adversaire.")
                fixed_params = jax.tree_util.tree_map(lambda x: x.copy(), current_params)
    except KeyboardInterrupt:
        print("Interruption manuelle.")
    save_params(current_params, filename=OUTPUT_FILE)
    logger.close()


if __name__ == "__main__":
    main()
