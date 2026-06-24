import gymnasium as gym
import torch
import numpy as np
from tqdm import tqdm
from world_model import WorldModel
from world_model.buffer import ReplayBuffer
import os

def collect_random_data(env, buffer, num_steps):
    """Joue avec une politique aléatoire pour remplir le buffer."""
    print(f"Collecte de {num_steps} transitions aléatoires...")
    obs, _ = env.reset()
    for _ in tqdm(range(num_steps)):
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        buffer.add(obs, action, reward, done)
        
        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

def train_offline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Utilisation de l'appareil : {device}")

    env = gym.make('Pendulum-v1')
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Paramètres
    batch_size = 64
    seq_len = 50
    train_steps = 2000
    
    # Init
    buffer = ReplayBuffer(obs_dim, action_dim, capacity=10000, seq_len=seq_len, device=device)
    model = WorldModel(obs_dim, action_dim).to(device)
    
    # 1. Collecte
    collect_random_data(env, buffer, num_steps=5000)
    
    # 2. Entraînement
    print(f"Démarrage de l'entraînement hors-ligne pour {train_steps} étapes...")
    losses = []
    
    for step in tqdm(range(train_steps)):
        obs_seq, action_seq, reward_seq = buffer.sample_sequence(batch_size)
        logs = model.train_step(obs_seq, action_seq, reward_seq)
        losses.append(logs['loss'])
        
        if (step + 1) % 500 == 0:
            print(f"Step {step+1}/{train_steps} - Loss: {np.mean(losses[-100:]):.4f} "
                  f"(Recon: {logs['recon_loss']:.4f}, KL: {logs['kl_loss']:.4f}, Rwd: {logs['reward_loss']:.4f})")
            
    # Sauvegarde du modèle
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/world_model_phase2.pth')
    print("Modèle sauvegardé dans checkpoints/world_model_phase2.pth")

if __name__ == "__main__":
    train_offline()
