""" Entraînement Actor-Critic d'un AdvancedGRUActor (ResBlocks + FiLM + ConvGRU)
 contre RandomAgent, en 10x10.

 La loss combine :
   - policy loss  : -mean(log_prob * advantage)
   - value loss   : MSE entre la valeur prédite et les returns (coef 0.5)
 Avantages = returns actualisés (gamma = 0.97), normalisés.

 Usage :
   python -m rl.train.train_actor_critic
"""
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from generals import GeneralsEnv, get_observation
from generals.agents import RandomAgent

from ..networks import AdvancedGRUActor
from ..utils import (
    compute_mask,
    decode_action_jax,
    preprocess_for_agent,
    save_params,
)

# ----------------------------- Hyperparamètres -----------------------------
BATCH_SIZE = 16
GRID_DIMS = (10, 10)
TRUNCATION = 500
N_EPOCHS = 1000
STEPS_PER_EVAL = 500
N_SAMPLES = BATCH_SIZE * 8
GAMMA = 0.97
LR = 1e-4
VALUE_COEF = 0.5
OUTPUT_FILE = "best_agent-ac.pkl"


def main():
    env = GeneralsEnv(grid_dims=GRID_DIMS, truncation=TRUNCATION)
    step_vmap = jax.vmap(env.step)
    get_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))
    get_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))

    seed = int(time.time())
    key = jrandom.PRNGKey(seed)
    key, pool_key = jrandom.split(key)

    model = AdvancedGRUActor()
    dummy_carry = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], model.gru_features))
    dummy_spat = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], 12))
    dummy_scal = jnp.zeros((1, 5))
    current_params = model.init(key, dummy_carry, dummy_spat, dummy_scal)["params"]

    agent_1 = RandomAgent()
    act_p1 = jax.vmap(agent_1.act)

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(learning_rate=LR)
    )
    opt_state = optimizer.init(current_params)

    @jax.jit
    def play_one_batch(params, key, states):
        @jax.jit
        def one_step(carry, _):
            states, key, last_land, last_opp_cells, running_mask, gru_carry = carry
            obs = get_obs_p0(states)

            spatial, scalar = jax.vmap(preprocess_for_agent)(obs)
            gru_carry, (logits, value) = model.apply(
                {"params": params}, gru_carry, spatial, scalar
            )

            masks = jax.vmap(compute_mask)(obs)
            masked = jnp.where(masks, logits, -1e9)
            key, subkey = jrandom.split(key)
            action_idx = jrandom.categorical(subkey, masked)
            log_p = jax.nn.log_softmax(masked)
            selected_log_p = jnp.take_along_axis(
                log_p, action_idx[:, None], axis=-1
            ).squeeze()

            actions_p0 = decode_action_jax(action_idx, GRID_DIMS[0], GRID_DIMS[1]).T
            obs_p1 = get_obs_p1(states)
            key, subkey = jrandom.split(key)
            key_envs = jrandom.split(subkey, BATCH_SIZE)
            actions_p1 = act_p1(obs_p1, key_envs)

            actions = jnp.stack([actions_p0, actions_p1], axis=1)
            timesteps, states = step_vmap(states, actions)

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
                states, key, current_land, obs.opponent_cells, next_mask, gru_carry
            ), (selected_log_p, value, timesteps, reward)

        init_gru = jnp.zeros(
            (BATCH_SIZE, GRID_DIMS[0], GRID_DIMS[1], model.gru_features)
        )
        init_land = get_obs_p0(states).owned_land_count
        last_opp = get_obs_p0(states).opponent_cells
        mask = jnp.ones_like(init_land, dtype=jnp.float32)
        _, (all_log_probs, all_values, all_timesteps, all_rewards) = jax.lax.scan(
            one_step,
            (states, key, init_land, last_opp, mask, init_gru),
            None,
            length=STEPS_PER_EVAL,
        )

        def compute_returns(rewards, gamma=GAMMA):
            def scan_fn(fut, r):
                d = r + gamma * fut
                return d, d
            _, ret = jax.lax.scan(scan_fn, jnp.zeros(BATCH_SIZE), rewards, reverse=True)
            return ret

        returns = compute_returns(all_rewards)
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

        policy_loss = -jnp.mean(all_log_probs * advantages)
        value_loss = jnp.mean((all_values - returns) ** 2)
        loss = policy_loss + VALUE_COEF * value_loss

        scores = all_rewards.sum(axis=0)
        n_victory = jnp.sum(jnp.any(all_timesteps.info.winner == 0, axis=0))
        return loss, (scores, n_victory)

    grad_fn = jax.value_and_grad(play_one_batch, has_aux=True)

    window = [time.time()]
    for epoch in range(N_EPOCHS):
        for _ in range(N_SAMPLES // BATCH_SIZE):
            env.reset(pool_key)
            key, step_key = jrandom.split(key)
            states = jax.vmap(env.init_state)(jrandom.split(step_key, BATCH_SIZE))
            (loss_val, (scores, n_victory)), grads = grad_fn(
                current_params, step_key, states
            )
            updates, opt_state = optimizer.update(grads, opt_state)
            current_params = optax.apply_updates(current_params, updates)
            print(
                f"Epoch {epoch} | Loss: {loss_val:.4f} | "
                f"Score: {jnp.mean(scores):.1f} | V {n_victory / BATCH_SIZE:.2f}"
            )
        window.append(time.time())
        if len(window) > 50:
            window.pop(0)
        t = (window[-1] - window[0]) / len(window)
        print(f"  ~{t:.2f}s/epoch, restant: {t * (N_EPOCHS - epoch - 1):.0f}s")

    save_params(current_params, filename=OUTPUT_FILE)


if __name__ == "__main__":
    main()
