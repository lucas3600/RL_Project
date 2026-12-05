""" Évaluation et visualisation d'un modèle entraîné.

 Deux modes :
   --mode replay : joue une partie contre un adversaire déterministe et
                   enregistre une vidéo replay.mp4
   --mode winrate : évalue le taux de victoire sur N parties vectorisées

 Exemples :
   python -m rl.evaluate --model best_agent-GRU_multiple.pkl --mode replay --opponent Expander
   python -m rl.evaluate --model best_agent-GRU_multiple.pkl --mode winrate --games 256
"""
import argparse
import os
import time

import imageio
import jax
import jax.numpy as jnp
import jax.random as jrandom
import pygame

from generals import GeneralsEnv, get_observation
from generals.agents import ExpanderAgent, RandomAgent
from generals.agents.border_seeker import BorderSeekerAgent
from generals.agents.cautious_attack import CautiousAttackAgent
from generals.agents.counter_attack import CounterAttackAgent
from generals.gui import ReplayGUI

from .networks import GRUAgent, MemoryAgent, SpatialAgent
from .utils import (
    compute_mask,
    decode_action_jax,
    load_params,
    preprocess_for_agent,
    preprocess_for_agent2,
)

GRID_DIMS = (18, 18)
TRUNCATION = 500
FPS = 10

OPPONENTS = {
    "Random": RandomAgent,
    "Expander": ExpanderAgent,
    "BorderSeeker": BorderSeekerAgent,
    "CautiousAttack": CautiousAttackAgent,
    "CounterAttack": CounterAttackAgent,
}


def load_gru_agent(model_path, key):
    """Charge un GRUAgent entraîné. Retourne (model, params, carry_init)."""
    model = GRUAgent()
    dummy_carry = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], model.gru_features))
    dummy_spat = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], 12))
    dummy_scal = jnp.zeros((1, 5))
    model.init(key, dummy_carry, dummy_spat, dummy_scal)  # vérifie les shapes
    params = load_params(model_path)
    return model, params


def gru_action(model, params, carry, obs, key):
    """Un pas d'inférence GRU pour un seul environnement."""
    spatial, scalar = preprocess_for_agent2(obs)
    carry, (logits, _value) = model.apply(
        {"params": params}, carry, spatial[None, ...], scalar[None, ...]
    )
    logits = logits[0]
    mask = compute_mask(obs)
    masked = jnp.where(mask, logits, -1e9)
    action_idx = jrandom.categorical(key, masked)
    action = decode_action_jax(action_idx, GRID_DIMS[0], GRID_DIMS[1])
    return action, carry


def replay(model, params, opponent, output="replay.mp4"):
    """Joue une partie contre `opponent` et enregistre la vidéo."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    env = GeneralsEnv(grid_dims=GRID_DIMS, truncation=TRUNCATION)
    key = jrandom.PRNGKey(int(time.time()))
    state = env.reset(key)
    gui = ReplayGUI(state, agent_ids=["GRU", opponent.id])

    carry = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], model.gru_features))
    terminated = truncated = False
    step_count = 0
    with imageio.get_writer(output, fps=FPS) as writer:
        while not (terminated or truncated):
            obs_0 = get_observation(state, 0)
            obs_1 = get_observation(state, 1)
            key, k1, k2 = jrandom.split(key, 3)
            act_0, carry = gru_action(model, params, carry, obs_0, k1)
            actions = jnp.stack([act_0, opponent.act(obs_1, k2)])
            timestep, state = env.step(state, actions)
            gui.update(state, timestep.info)
            gui.tick(fps=FPS)
            terminated = bool(timestep.terminated)
            truncated = bool(timestep.truncated)
            step_count += 1
            if step_count % 2 == 0:
                surface = gui._gui._GUI__renderer.screen
                img = pygame.surfarray.array3d(surface)
                writer.append_data(img.swapaxes(0, 1))
    gui.close()
    winner = ["GRU", opponent.id][int(timestep.info.winner)] if timestep.info.winner >= 0 else "aucun"
    print(f"Partie terminée en {step_count} steps. Vainqueur: {winner}")
    print(f"Vidéo enregistrée: {output}")


def winrate(model, params, opponent, games=256, seed=0):
    """Évalue le taux de victoire du modèle sur `games` parties vectorisées."""
    env = GeneralsEnv(grid_dims=GRID_DIMS, truncation=TRUNCATION)
    key = jrandom.PRNGKey(seed)
    step_vmap = jax.vmap(env.step)
    get_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))
    get_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))
    act_p1 = jax.vmap(opponent.act)

    @jax.jit
    def gru_action_batch(params, carry, obs, keys):
        spatial, scalar = jax.vmap(preprocess_for_agent2)(obs)
        carry, (logits, _v) = model.apply({"params": params}, carry, spatial, scalar)
        masks = jax.vmap(compute_mask)(obs)
        masked = jnp.where(masks, logits, -1e9)
        action_idx = jax.vmap(jrandom.categorical)(keys, masked)
        return decode_action_jax(action_idx, GRID_DIMS[0], GRID_DIMS[1]).T, carry

    states = jax.vmap(env.init_state)(jrandom.split(key, games))
    carry = jnp.zeros((games, GRID_DIMS[0], GRID_DIMS[1], model.gru_features))
    winners = jnp.zeros(games, dtype=jnp.int32) - 1
    for _ in range(TRUNCATION):
        obs0 = get_obs_p0(states)
        obs1 = get_obs_p1(states)
        key, k1, k2 = jrandom.split(key, 3)
        keys0 = jrandom.split(k1, games)
        keys1 = jrandom.split(k2, games)
        actions0, carry = gru_action_batch(params, carry, obs0, keys0)
        actions1 = act_p1(obs1, keys1)
        actions = jnp.stack([actions0, actions1], axis=1)
        timesteps, states = step_vmap(states, actions)
        winners = jnp.where(timesteps.info.winner != -1, timesteps.info.winner, winners)
        if bool(jnp.all(timesteps.info.winner != -1)):
            break
    n_win = int(jnp.sum(winners == 0))
    n_loose = int(jnp.sum(winners == 1))
    n_draw = games - n_win - n_loose
    print(f"vs {opponent.id}: {n_win}/{games} victoires ({n_win / games:.1%}), "
          f"{n_loose} défaites, {n_draw} en cours/tronquées")


def main():
    parser = argparse.ArgumentParser(description="Évalue un modèle GRU entraîné.")
    parser.add_argument("--model", required=True, help="Chemin vers le .pkl des poids")
    parser.add_argument("--mode", choices=["replay", "winrate"], default="replay")
    parser.add_argument("--opponent", choices=list(OPPONENTS), default="Expander")
    parser.add_argument("--games", type=int, default=256, help="Nb de parties en mode winrate")
    parser.add_argument("--output", default="replay.mp4")
    args = parser.parse_args()

    key = jrandom.PRNGKey(0)
    model, params = load_gru_agent(args.model, key)
    opponent = OPPONENTS[args.opponent]()

    if args.mode == "replay":
        replay(model, params, opponent, output=args.output)
    else:
        winrate(model, params, opponent, games=args.games)


if __name__ == "__main__":
    main()
