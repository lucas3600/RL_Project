""" Entraînement par stratégies d'évolution auto-adaptative (SA-ES).

 Le SpatialAgent (CNN) est optimisé SANS gradient : à chaque génération, on
 génère un candidat en ajoutant un bruit gaussien aux poids, on évalue sa
 fitness sur NUM_ENVS parties vectorisées contre RandomAgent, et on accepte
 le candidat s'il améliore la fitness moyenne. Le pas de mutation sigma
 s'adapte lui-même (self-adaptive).

 Fitness = terrain possédé - terrain adverse / 2 + bonus de résultat
           (+100 victoire, -20 défaite, +20 si la partie est encore en cours).

 Usage :
   python -m rl.train.train_es
"""
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals import GeneralsEnv, get_observation
from generals.agents import RandomAgent

from ..networks import SpatialAgent
from ..utils import (
    compute_mask,
    decode_action_jax,
    preprocess_for_agent,
    save_params,
)

# ----------------------------- Hyperparamètres -----------------------------
NUM_ENVS = 100
GRID_DIMS = (10, 10)
TRUNCATION = 500
NUM_GENERATIONS = 2000
STEPS_PER_EVAL = 100
SIGMA_INIT = 0.05
OUTPUT_FILE = "best_agent-es.pkl"


@jax.jit
def get_model_action(params, obs_dict, rng_key, model, grid_dims):
    """Inférence d'un seul environnement (ajoute la dimension batch)."""
    spatial_obs, scalar_obs = preprocess_for_agent(obs_dict)
    flat_mask = compute_mask(obs_dict)
    logits = model.apply(
        {"params": params}, spatial_obs[None, ...], scalar_obs[None, ...]
    )[0]
    masked_logits = jnp.where(flat_mask, logits, -1e9)
    action_idx = jrandom.categorical(rng_key, masked_logits)
    return decode_action_jax(action_idx, grid_dims[0], grid_dims[1])


def main():
    env = GeneralsEnv(grid_dims=GRID_DIMS, truncation=TRUNCATION)
    key = jrandom.PRNGKey(42)
    key, pool_key = jrandom.split(key)

    model = SpatialAgent()
    dummy_spat = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], 9))
    dummy_scal = jnp.zeros((1, 5))
    current_params = model.init(key, dummy_spat, dummy_scal)["params"]

    agent_1 = RandomAgent()

    step_vmap = jax.vmap(env.step)
    get_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))
    get_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))
    act_p1 = jax.vmap(agent_1.act)

    # Règle d'adaptation de sigma (SA-ES standard)
    tau = 1 / jnp.sqrt(2 * jnp.sqrt(len(jax.tree_util.tree_leaves(current_params))))
    sigma = SIGMA_INIT
    best_avg_score = -jnp.inf

    window = [time.time()]
    for gen in range(NUM_GENERATIONS):
        env.reset(pool_key)

        # Mutation auto-adaptative du pas et des poids
        key, subkey_sigma, subkey_mutate = jrandom.split(key, 3)
        candidate_sigma = sigma * jnp.exp(tau * jrandom.normal(subkey_sigma))
        candidate_params = jax.tree_util.tree_map(
            lambda p: p + candidate_sigma * jrandom.normal(subkey_mutate, p.shape),
            current_params,
        )

        states = jax.vmap(env.init_state)(jrandom.split(key, NUM_ENVS))
        for _ in range(STEPS_PER_EVAL):
            obs_p0 = get_obs_p0(states)
            obs_p1 = get_obs_p1(states)
            key, subkey = jrandom.split(key)
            key_envs = jrandom.split(subkey, NUM_ENVS)
            actions_p0 = jax.vmap(
                lambda p, o, k: get_model_action(p, o, k, model, GRID_DIMS),
                in_axes=(None, 0, 0),
            )(candidate_params, obs_p0, key_envs)
            actions_p1 = act_p1(obs_p1, key_envs)
            actions = jnp.stack([actions_p0, actions_p1], axis=1)
            timesteps, states = step_vmap(states, actions)

        # Fitness avec bonus de résultat
        on_going = timesteps.info.winner == -1
        win = timesteps.info.winner == 0
        defeated = timesteps.info.winner == 1
        bonus = jnp.where(on_going, 20.0, 0.0)
        bonus = jnp.where(win, 100.0, bonus)
        bonus = jnp.where(defeated, -20.0, bonus)
        total_fitness = -timesteps.info.land[:, 1] / 2 + timesteps.info.land[:, 0] + bonus
        candidate_avg_score = jnp.mean(total_fitness)

        window.append(time.time())
        if len(window) > 50:
            window.pop(0)
        t_gen = (window[-1] - window[0]) / len(window)
        remaining = t_gen * (NUM_GENERATIONS - gen - 1)

        if candidate_avg_score > best_avg_score:
            best_avg_score = candidate_avg_score
            current_params = candidate_params
            sigma = candidate_sigma
            print(f"Gen {gen} | Amélioration: {best_avg_score:.1f} | {t_gen:.1f}s | reste {remaining:.0f}s")
        else:
            print(f"Gen {gen} | Rejet | {t_gen:.1f}s | reste {remaining:.0f}s")

    save_params(current_params, filename=OUTPUT_FILE)


if __name__ == "__main__":
    main()
