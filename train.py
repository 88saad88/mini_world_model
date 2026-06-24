import gymnasium as gym
import torch
import numpy as np
import os
from tqdm import tqdm
from world_model import WorldModel
from world_model.buffer import ReplayBuffer
from planning.cem import CEMPlanner

def train_loop():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Utilisation de l'appareil : {device}")

    env = gym.make('Pendulum-v1')
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # Hyperparamètres
    batch_size = 50
    seq_len = 50
    num_iterations = 20 # Nombre d'épisodes collectés avec la politique
    train_steps_per_iter = 100 # Entraînement du modèle par itération
    seed_steps = 1000 # Remplissage initial aléatoire
    
    # Composants
    buffer = ReplayBuffer(obs_dim, action_dim, capacity=10000, seq_len=seq_len, device=device)
    model = WorldModel(obs_dim, action_dim).to(device)
    planner = CEMPlanner(model, action_dim, horizon=15, num_samples=1000, num_elite=100, num_iters=5)

    print("--- Phase de Seed : Collecte aléatoire ---")
    obs, _ = env.reset()
    for _ in range(seed_steps):
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        buffer.add(obs, action, reward, done)
        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

    print("\n--- Début de la boucle principale ---")
    history_rewards = []
    
    for iteration in range(num_iterations):
        # 1. Entraînement du World Model
        model.train()
        losses = []
        for _ in range(train_steps_per_iter):
            obs_seq, action_seq, reward_seq = buffer.sample_sequence(batch_size)
            logs = model.train_step(obs_seq, action_seq, reward_seq)
            losses.append(logs['loss'])
            
        avg_loss = np.mean(losses)

        # 2. Collecte et Evaluation (On utilise le planificateur pour jouer un épisode)
        model.eval()
        obs, _ = env.reset()
        ep_reward = 0
        
        deter, stoch = model.rssm.init_state(1, device)
        action_t = torch.zeros(1, action_dim, device=device)
        
        for step in range(200): # Pendulum a une limite stricte de 200 pas
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            
            with torch.no_grad():
                action_t, deter, stoch = planner.plan(obs_tensor, deter, stoch, action_t)
            
            action_np = action_t.squeeze(0).cpu().numpy()
            
            # Ajout d'un léger bruit d'exploration (Dreamer style)
            action_np += np.random.normal(0, 0.3, size=action_np.shape)
            action_np = np.clip(action_np, -2.0, 2.0)
            
            next_obs, reward, terminated, truncated, _ = env.step(action_np)
            done = terminated or truncated
            
            # Sauvegarde dans le buffer
            buffer.add(obs, action_np, reward, done)
            
            ep_reward += reward
            obs = next_obs
            
            if done:
                break
                
        history_rewards.append(ep_reward)
        print(f"Iter {iteration+1}/{num_iterations} | WM Loss: {avg_loss:.4f} | Ep Reward: {ep_reward:.2f}")

    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/world_model_final.pth')
    print("Modèle sauvegardé dans checkpoints/world_model_final.pth")
    
    # Optionnel: Sauvegarder les récompenses pour comparaison
    np.save('checkpoints/wm_rewards.npy', history_rewards)

if __name__ == "__main__":
    train_loop()
