import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import os

class RewardLoggerCallback(BaseCallback):
    """Callback personnalisé pour enregistrer les récompenses moyennes par épisode."""
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.current_reward = 0

    def _on_step(self) -> bool:
        self.current_reward += self.locals["rewards"][0]
        if self.locals["dones"][0]:
            self.episode_rewards.append(self.current_reward)
            self.current_reward = 0
            if len(self.episode_rewards) % 5 == 0:
                print(f"PPO Episode {len(self.episode_rewards)} | Ep Reward: {self.episode_rewards[-1]:.2f}")
        return True

def train_ppo():
    print("Entraînement de la Baseline PPO (Model-Free) sur Pendulum-v1...")
    env = gym.make("Pendulum-v1")
    
    # Pendulum est connu pour être résolu assez vite, mais on limite à peu de timesteps
    # pour comparer la sample efficiency avec notre World Model qui n'a besoin que de qqs épisodes.
    # Dans train.py, on fait: 1000 seed + 20 itérations * 200 = 5000 timesteps !
    # PPO a généralement besoin de bien plus de timesteps (ex: 20000 - 100000) pour converger.
    # On va lui donner 10000 timesteps pour voir jusqu'où il va.
    total_timesteps = 10000 
    
    model = PPO("MlpPolicy", env, verbose=0)
    callback = RewardLoggerCallback()
    
    model.learn(total_timesteps=total_timesteps, callback=callback)
    
    os.makedirs('../checkpoints', exist_ok=True)
    model.save("../checkpoints/ppo_pendulum")
    
    # Sauvegarde des récompenses pour le notebook de comparaison
    np.save('../checkpoints/ppo_rewards.npy', callback.episode_rewards)
    print("Entraînement PPO terminé et sauvegardé.")

if __name__ == "__main__":
    train_ppo()
