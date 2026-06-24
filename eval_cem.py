import gymnasium as gym
import torch
import numpy as np
from world_model import WorldModel
from planning.cem import CEMPlanner
from tqdm import tqdm

def eval_cem():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Utilisation de l'appareil : {device}")

    env = gym.make('Pendulum-v1')
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # Charger le modèle
    model = WorldModel(obs_dim, action_dim).to(device)
    try:
        model.load_state_dict(torch.load('checkpoints/world_model_phase2.pth', map_location=device, weights_only=True))
        print("Modèle World Model chargé avec succès !")
    except FileNotFoundError:
        print("Attention: Modèle non trouvé. L'agent planifiera avec un modèle aléatoire (les perfs seront mauvaises).")

    model.eval()

    # Initialiser le planificateur
    # action_min=-2.0, action_max=2.0 correspond à Pendulum
    planner = CEMPlanner(model, action_dim, horizon=15, num_samples=1000, num_elite=100, num_iters=5)

    num_episodes = 5
    total_rewards = []

    print("Démarrage de l'évaluation CEM sur", num_episodes, "épisodes...")

    for ep in range(num_episodes):
        obs, _ = env.reset()
        ep_reward = 0
        
        # Initialisation de l'état latent pour le nouvel épisode
        deter, stoch = model.rssm.init_state(1, device)
        action = torch.zeros(1, action_dim, device=device)
        
        for step in tqdm(range(200), desc=f"Episode {ep+1}/{num_episodes}"):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            
            # Planification
            with torch.no_grad():
                action, deter, stoch = planner.plan(obs_tensor, deter, stoch, action)
            
            # Exécution de l'action choisie
            action_np = action.squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action_np)
            
            ep_reward += reward
            if terminated or truncated:
                break
                
        total_rewards.append(ep_reward)
        print(f"Episode {ep+1} Récompense Totale : {ep_reward:.2f}")

    print(f"Récompense Moyenne : {np.mean(total_rewards):.2f} +/- {np.std(total_rewards):.2f}")

if __name__ == "__main__":
    eval_cem()
