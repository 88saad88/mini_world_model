# Lightweight World Model for Continuous & Discrete Control

This repository implements a lightweight Model-Based Reinforcement Learning agent inspired by **PlaNet** and **Dreamer**, designed for low-dimensional vector environments like `Pendulum-v1` and `CartPole-v1`.

Instead of learning a policy by trial-and-error directly in the true environment (Model-Free RL like PPO or DQN), this agent learns a compact latent representation of the environment's dynamics, known as a **World Model**. It then uses this internal model to imagine future outcomes and plan optimal actions using the **Cross-Entropy Method (CEM)**, achieving high sample efficiency.

## 🧠 Core Concepts

In a Model-Based RL approach, the agent is split into two distinct phases:

### 1. The World Model (Learning the Dynamics)
The agent learns to predict the next state and reward given its current state and action. It relies on a simplified **Recurrent State-Space Model (RSSM)** which separates the state into two components to handle long-term memory and uncertainty:
- **Deterministic State ($h_t$)**: A Gated Recurrent Unit (GRU) memory that captures the history of past observations and actions.
- **Stochastic State ($z_t$)**: A sampled latent variable that captures the uncertainty of the future. 

The architecture consists of:
- **Encoder**: Compresses the real observation ($o_t$) into an embedding.
- **Transition Model (Prior & Posterior)**: Predicts the stochastic state $z_t$. The *Prior* guesses the next state without seeing the new observation (used for imagination). The *Posterior* corrects this guess using the true observation (used for training).
- **Decoder**: Reconstructs the observation from the latent state to ensure the representation retains physical grounding.
- **Reward Model**: Predicts the expected reward from the latent state.

### 2. Latent Planning (CEM)
Once the World Model understands the physics of the environment, the agent can "think before it acts":
- It generates thousands of possible action sequences.
- It evaluates them by rolling out the **Prior** model entirely in its latent space (imagination).
- It selects the top-performing sequences (elites) and refines its action distribution using the **Cross-Entropy Method (CEM)**.
- It executes the first action of the best sequence (Model Predictive Control).

## 📂 Project Structure

```text
├── world_model/
│   ├── networks.py         # Encoder, Decoder, Reward Model (MLPs)
│   ├── rssm.py             # Transition Model (GRU + Prior/Posterior)
│   ├── buffer.py           # Sequence Replay Buffer for RNN training
│   └── agent.py            # WorldModel wrapper and Loss computation (Recon + Reward + KL)
├── planning/
│   └── cem.py              # Cross-Entropy Method Planner (Continuous & Discrete)
├── baselines/
│   └── ppo_baseline.py     # Standard Model-Free PPO for comparison
├── notebooks/
│   ├── visualisations.ipynb       # Real vs Reconstructed trajectory comparison
│   └── latent_space_tsne.ipynb    # PCA / t-SNE projection of the stochastic latent space
├── train_offline.py        # Offline pre-training script
└── train.py                # Full RL training loop (Collect -> Train WM -> Plan)
```

## 🚀 Getting Started

### Prerequisites
Make sure you have `gymnasium`, `torch`, `matplotlib`, `tqdm` and `scikit-learn` installed:
```bash
pip install gymnasium torch matplotlib tqdm scikit-learn
```

### Usage
1. **Pre-train the World Model (Offline Phase):**
   Run the model on purely random data to verify that it learns to reconstruct the physics of the Pendulum.
   ```bash
   python train_offline.py
   ```
   You can then open `notebooks/visualisations.ipynb` to compare real vs imagined trajectories.

2. **Full RL Loop (Online Phase):**
   Train the agent iteratively. It will collect data using its planner, train its world model, and improve its planning continuously.
   ```bash
   python train.py
   ```

3. **Latent Space Visualization:**
   Run `notebooks/latent_space_tsne.ipynb` to extract the latent vectors ($z_t$) and project them into 2D using t-SNE. You will observe how the agent naturally organizes its latent space based on the pendulum's angle.

4. **Compare with Model-Free (Baseline):**
   ```bash
   pip install stable-baselines3
   python baselines/ppo_baseline.py
   ```
   *Note: Notice how many more environment interactions PPO requires compared to the World Model to reach the same level of performance.*
