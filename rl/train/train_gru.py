""" Entraînement du modèle GRU (ConvGRU) contre un pool d'adversaires
déterministes (Expander, CounterAttack, CautiousAttack, BorderSeeker).

 C'est la configuration qui a produit le meilleur agent du projet
 ("GRU_multiple", ~64-76 % de victoires contre chaque adversaire du pool
 en 18x18, voir le rapport).

 Méthode : REINFORCE avec avantages normalisés (gamma = 0.98).
 Reward par step :
   + (delta de terrain possédé)
   + 5 par case adverse nouvellement conquise
   + 100 si victoire, -50 si défaite (au moment où la partie bascule)

 Usage :
   python -m rl.train.train_gru
"""
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from generals import GeneralsEnv, get_observation
from generals.agents import ExpanderAgent
from generals.agents.border_seeker import BorderSeekerAgent
from generals.agents.cautious_attack import CautiousAttackAgent
from generals.agents.counter_attack import CounterAttackAgent

from ..networks import GRUAgent
from ..utils import (
    compute_mask,
    decode_action_jax,
    load_params,
    preprocess_for_agent2,
    save_params,
)

# ----------------------------- Hyperparamètres -----------------------------
BATCH_SIZE = 16          # nombre d'environnements vectorisés
GRID_DIMS = (18, 18)     # taille de la grille d'entraînement
TRUNCATION = 500         # nombre max de steps par partie
N_EPOCHS = 500
STEPS_PER_EVAL = 500     # longueur d'un rollout (partie complète ou tronquée)
N_SAMPLES = BATCH_SIZE * 8
GAMMA = 0.98             # facteur d'actualisation des rewards
LR_INIT, LR_END = 5e-4, 1e-5
SAVE_EVERY = 50          # sauvegarde des poids toutes les N epochs
OUTPUT_FILE = "best_agent-GRU_multiple.pkl"
PRETRAINED = None        # ex: "best_agent-GRU-10x10.pkl" pour reprendre un pré-entraînement


def make_env():
    return GeneralsEnv(grid_dims=GRID_DIMS, truncation=TRUNCATION)


def build_model(key):
    """Initialise le modèle GRU et retourne (model, params)."""
    model = GRUAgent()
    dummy_carry = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], model.gru_features))
    dummy_spat = jnp.zeros((1, GRID_DIMS[0], GRID_DIMS[1], 12))
    dummy_scal = jnp.zeros((1, 5))
    variables = model.init(key, dummy_carry, dummy_spat, dummy_scal)
    params = variables["params"]
    if PRETRAINED is not None:
        params = load_params(PRETRAINED)
    return model, params


def make_play_one_batch(model, env, step_vmap, get_obs_p0, get_obs_p1):
    """Construit la fonction de rollout jittée : joue STEPS_PER_EVAL steps contre
    un adversaire donné et retourne (loss, (scores, n_victory, n_defeat))."""

    @jax.jit(static_argnums=(1,))
    def play_one_batch(params, opponent, key, states):
        @jax.jit
        def one_step(carry, _):
            states, key, last_land, last_opp_cells, running_mask, gru_carry = carry
            obs = get_obs_p0(states)

            # Inférence du modèle (avec mémoire GRU)
            spatial, scalar = jax.vmap(preprocess_for_agent2)(obs)
            gru_carry, (logits, _value) = model.apply(
                {"params": params}, gru_carry, spatial, scalar
            )

            # Masquage des actions invalides + échantillonnage
            masks = jax.vmap(compute_mask)(obs)
            masked_logits = jnp.where(masks, logits, -1e9)
            key, subkey = jrandom.split(key)
            action_idx = jrandom.categorical(subkey, masked_logits)
            log_p = jax.nn.log_softmax(masked_logits)
            selected_log_p = jnp.take_along_axis(
                log_p, action_idx[:, None], axis=-1
            ).squeeze()

            actions_p0 = decode_action_jax(action_idx, GRID_DIMS[0], GRID_DIMS[1]).T

            # Action de l'adversaire
            obs_p1 = get_obs_p1(states)
            key, subkey = jrandom.split(key)
            key_envs = jrandom.split(subkey, BATCH_SIZE)
            actions_p1 = jax.vmap(opponent.act)(obs_p1, key_envs)

            actions = jnp.stack([actions_p0, actions_p1], axis=1)
            timesteps, states = step_vmap(states, actions)

            # --- Reward shaping ---
            current_land = timesteps.info.land[:, 0]
            reward = (current_land - last_land) * running_mask
            is_done = timesteps.info.winner != -1
            is_winner = timesteps.info.winner == 0
            just_finished = is_done & (running_mask > 0.5)
            # +5 par case adverse conquise à ce step
            reward += jnp.sum(last_opp_cells * obs.owned_cells, axis=(1, 2)) * 5
            reward = reward + jnp.where(just_finished & is_winner, 100.0, 0.0)
            reward = reward + jnp.where(just_finished & ~is_winner, -50.0, 0.0)

            next_mask = running_mask * (1.0 - is_done.astype(jnp.float32))
            next_opp_cells = obs.opponent_cells
            return (
                states,
                key,
                current_land,
                next_opp_cells,
                next_mask,
                gru_carry,
            ), (selected_log_p, timesteps, reward, running_mask)

        init_gru = jnp.zeros(
            (BATCH_SIZE, GRID_DIMS[0], GRID_DIMS[1], model.gru_features)
        )
        init_land = get_obs_p0(states).owned_land_count
        last_opp_cells = get_obs_p0(states).opponent_cells
        reward_mask = jnp.ones_like(init_land, dtype=jnp.float32)

        # Boucle optimisée pour JAX (scan) + gradient
        _, (all_log_probs, all_timesteps, all_rewards, running_masks) = jax.lax.scan(
            one_step,
            (states, key, init_land, last_opp_cells, reward_mask, init_gru),
            None,
            length=STEPS_PER_EVAL,
        )

        # Avantages = returns actualisés, normalisés
        def compute_returns(rewards, gamma=GAMMA):
            def scan_fn(running_future, step_reward):
                discounted = step_reward + gamma * running_future
                return discounted, discounted

            _, returns = jax.lax.scan(
                scan_fn, jnp.zeros(BATCH_SIZE), rewards, reverse=True
            )
            return returns

        returns = compute_returns(all_rewards)
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)

        loss = -jnp.mean(all_log_probs * advantages)
        final_scores = all_rewards.sum(axis=0)
        winners = jnp.any(
            (all_timesteps.info.winner == 0) & (running_masks > 0.5), axis=0
        )
        n_victory = jnp.sum(winners)
        n_defeat = jnp.sum(
            jnp.any((all_timesteps.info.winner == 1) & (running_masks > 0.5), axis=0)
        )
        return loss, (final_scores, n_victory, n_defeat)

    return play_one_batch


def main():
    env = make_env()
    step_vmap = jax.vmap(env.step)
    get_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))
    get_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))

    seed = int(time.time())
    key = jrandom.PRNGKey(seed)
    key, pool_key = jrandom.split(key)

    model, current_params = build_model(key)
    play_one_batch = make_play_one_batch(model, env, step_vmap, get_obs_p0, get_obs_p1)
    grad_fn = jax.value_and_grad(play_one_batch, has_aux=True)

    # Pool d'adversaires déterministes (fine-tuning contre un mélange)
    pool_of_opponents = [
        ExpanderAgent(),
        CounterAttackAgent(),
        CautiousAttackAgent(),
        BorderSeekerAgent(),
    ]

    # Optimiseur : Adam + clipping, LR décroissant linéairement
    lr_sched = optax.linear_schedule(
        init_value=LR_INIT,
        end_value=LR_END,
        transition_steps=N_EPOCHS * (N_SAMPLES // BATCH_SIZE),
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr_sched))
    opt_state = optimizer.init(current_params)

    logger = open("log_gru_multiple.txt", "w")
    window = [time.time()]
    n_batches = N_SAMPLES // BATCH_SIZE
    try:
        for epoch in range(N_EPOCHS):
            list_victory = [0] * len(pool_of_opponents)
            list_defeat = [0] * len(pool_of_opponents)
            total_loss = 0.0
            mean_score = 0.0

            for _ in range(n_batches):
                grads_acc = jax.tree_util.tree_map(jnp.zeros_like, current_params)
                loss_tot = 0.0
                v_tot = 0.0
                d_tot = 0.0
                # Deux parties par adversaire du pool, gradients moyennés
                for i_opp, opponent in enumerate(pool_of_opponents):
                    for _ in range(2):
                        env.reset(pool_key)
                        key, step_key = jrandom.split(key)
                        states = jax.vmap(env.init_state)(
                            jrandom.split(step_key, BATCH_SIZE)
                        )
                        (loss_val, (scores, n_v, n_d)), grads = grad_fn(
                            current_params, opponent, step_key, states
                        )
                        v_tot += n_v
                        d_tot += n_d
                        grads_acc = jax.tree_util.tree_map(
                            lambda g, ga: g + ga / (n_batches * len(pool_of_opponents) * 2),
                            grads,
                            grads_acc,
                        )
                        loss_tot += loss_val / (n_batches * len(pool_of_opponents) * 2)
                        list_victory[i_opp] += n_v
                        list_defeat[i_opp] += n_d
                        mean_score += jnp.mean(scores)

                updates, opt_state = optimizer.update(grads_acc, opt_state)
                current_params = optax.apply_updates(current_params, updates)
                total_loss += loss_tot

            mean_score /= n_batches * len(pool_of_opponents) * 2
            denom = 2 * n_batches * BATCH_SIZE
            print(f"Epoch {epoch} | Loss: {total_loss:.4f} | Score: {mean_score:.1f}")
            logger.write(f"Epoch {epoch} | Loss: {total_loss:.4f} | Score: {mean_score:.1f}\n")
            for i_opp, opp in enumerate(pool_of_opponents):
                v = list_victory[i_opp] / denom
                d = list_defeat[i_opp] / denom
                print(f"  vs {opp.id}: V {v:.3f}  D {d:.3f}")
                logger.write(f"  vs {opp.id}: V {v:.3f}  D {d:.3f}\n")
            logger.flush()

            # Estimation du temps restant
            window.append(time.time())
            if len(window) > 50:
                window.pop(0)
            t_epoch = (window[-1] - window[0]) / len(window)
            print(f"  ~{t_epoch:.1f}s/epoch, restant estimé: {t_epoch * (N_EPOCHS - epoch - 1):.0f}s")

            if epoch % SAVE_EVERY == 0:
                save_params(current_params, filename=OUTPUT_FILE)
    except KeyboardInterrupt:
        print("Interruption manuelle.")
    print("Sauvegarde finale.")
    save_params(current_params, filename=OUTPUT_FILE)
    logger.close()


if __name__ == "__main__":
    main()
