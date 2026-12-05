# Projet RL — generals.io

Agent de deep reinforcement learning pour le jeu [generals.io](https://generals.io), entraîné en JAX/Flax sur l'environnement `generals-bots` (clone du repo [strakam/generals-bots](https://github.com/strakam/generals-bots), transformé en environnement JAX vectorisable).

## 📁 Structure du projet

```
Projet_RL_propre/
├── README.md                  ← ce fichier
├── requirements.txt
├── generals-bots/             ← environnement de jeu (repo tiers, JAX) + agents déterministes
│   ├── generals/core/         │   cœur du jeu (env, règles, observations)
│   ├── generals/gui/          │   rendu pygame pour les replays
│   ├── generals/agents/       │   agents du repo (Random, Expander) + agents déterministes du projet
│   └── examples/, tests/
└── rl/                        ← notre code d'entraînement (propre et commenté)
    ├── networks.py            │   architectures Flax : SpatialAgent, MemoryAgent, GRUAgent, AdvancedGRUActor
    ├── utils.py               │   preprocessing, masque d'actions, décodage, sauvegarde des poids
    ├── agents.py              │   wrappers Agent (SpatialTrueAgent, MemoryTrueAgent, GRUTrueAgent)
    ├── evaluate.py            │   rejoue une partie (vidéo) ou mesure le winrate
    └── train/                 │   un script d'entraînement par famille d'algorithmes
        ├── train_es.py               │   SA-ES (stratégies d'évolution auto-adaptatives)
        ├── train_policy_gradient.py  │   REINFORCE, SpatialAgent vs Random (pré-entraînement 10x10)
        ├── train_memory.py           │   MemoryAgent en self-play 18x18
        ├── train_gru.py              │   ⭐ GRU vs pool d'adversaires (meilleur modèle, "GRU_multiple")
        └── train_actor_critic.py     │   Actor-Critic (AdvancedGRUActor) vs Random
```

## ⚙️ Installation

```bash
pip install -r requirements.txt
cd generals-bots && pip install -e . && cd ..
```

Nécessite une installation JAX (CPU ou GPU selon la machine) : `pip install "jax[cuda12]"` sur GPU NVIDIA, ou `pip install jax` sur CPU.

## 🚀 Utilisation

### Entraîner un modèle

```bash
python -m rl.train.train_policy_gradient   # pré-entraînement 10x10 vs Random
python -m rl.train.train_gru               # meilleur modèle : GRU 18x18 vs pool d'adversaires
python -m rl.train.train_memory            # self-play 18x18
python -m rl.train.train_es                # évolution (SA-ES)
python -m rl.train.train_actor_critic      # Actor-Critic
```

Chaque script sauvegarde ses poids dans un `.pkl` et écrit un log.

### Évaluer / visualiser un modèle

```bash
# Winrate sur 256 parties contre un adversaire déterministe
python -m rl.evaluate --model best_agent-GRU_multiple.pkl --mode winrate --opponent Expander --games 256

# Vidéo d'une partie (replay.mp4)
python -m rl.evaluate --model best_agent-GRU_multiple.pkl --mode replay --opponent BorderSeeker
```

Adversaires disponibles : `Random`, `Expander`, `BorderSeeker`, `CautiousAttack`, `CounterAttack`.

## 🧠 Méthodologie

1. **Pré-entraînement** : SpatialAgent (CNN) en 10x10 contre `RandomAgent` (REINFORCE). Indispensable : en 18x18, la récompense de victoire est trop rare pour apprendre quoi que ce soit directement.
2. **Fine-tuning** : passage en 18x18 contre `Expander`, puis contre un **pool d'adversaires déterministes** (Expander, CounterAttack, CautiousAttack, BorderSeeker), ce qui donne le meilleur modèle.
3. **Self-play** : le MemoryAgent s'entraîne contre une version figée de lui-même (AlphaGo-like).

**Reward shaping** : +1 par case de terrain gagnée, +5 par case adverse conquise, +100 victoire, −50 défaite. Avantages = returns actualisés (γ = 0.97–0.98), normalisés.

## 🏆 Résultats 

- Meilleur modèle : **GRU_multiple** (GRU 18x18 vs pool d'adversaires) : ~64–76 % de victoires contre chaque adversaire du pool.
- Le MemoryAgent en self-play atteint ~96 % de victoires contre `Random` en 18x18.
- Limite connue : le modèle est sensible aux cartes très différentes du standard 18x18 (plus de montagnes/villes, tailles exotiques type 18x23).

## 📎 Notes

- Le dossier `generals-bots/` est le code tiers de l'environnement, conservé intact (moins `.git` et caches). Nos ajouts personnels sont les agents déterministes dans `generals/agents/` et tout le dossier `rl/`.
- Les poids entraînés (`.pkl`) ne sont pas versionnés ici 
