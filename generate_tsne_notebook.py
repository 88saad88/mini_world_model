import nbformat as nbf
nb = nbf.v4.new_notebook()

md1 = nbf.v4.new_markdown_cell("# Visualisation de l'Espace Latent (t-SNE/PCA)\nCe notebook extrait les etats stochastiques ($z_t$) du World Model et les projette en 2D pour verifier s'ils capturent une structure interpretable (ex: angle du pendule).")

code1 = nbf.v4.new_code_cell('''import torch
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import sys
import os
sys.path.append(os.path.abspath('..'))
from world_model import WorldModel

device = torch.device('cpu')
env = gym.make('Pendulum-v1')
obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

model = WorldModel(obs_dim, action_dim).to(device)
try:
    model.load_state_dict(torch.load('../checkpoints/world_model_final.pth', map_location=device, weights_only=True))
    print("Modèle chargé !")
except FileNotFoundError:
    print("Modèle non trouvé. Veuillez entraîner le modèle d'abord.")
''')

code2 = nbf.v4.new_code_cell('''# Collecter des états latents en explorant aléatoirement
model.eval()
stoch_states = []
angles = [] # Vrai angle pour colorer les points

obs, _ = env.reset()
prev_deter, prev_stoch = model.rssm.init_state(1, device)

with torch.no_grad():
    for _ in range(1000):
        # Angle calculé à partir de cos et sin
        cos_theta, sin_theta = obs[0], obs[1]
        angle = np.arctan2(sin_theta, cos_theta)
        angles.append(angle)
        
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        embed = model.encoder(obs_tensor)
        
        # Action au hasard pour explorer
        action = env.action_space.sample()
        action_tensor = torch.tensor(action, dtype=torch.float32, device=device).unsqueeze(0)
        
        prev_deter, prev_stoch, _, _ = model.rssm.step_posterior(prev_deter, prev_stoch, action_tensor, embed)
        stoch_states.append(prev_stoch.squeeze(0).cpu().numpy())
        
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
            prev_deter, prev_stoch = model.rssm.init_state(1, device)

stoch_states = np.array(stoch_states)
angles = np.array(angles)
print("Forme des états latents :", stoch_states.shape)
''')

code3 = nbf.v4.new_code_cell('''# Réduction de dimension : PCA et t-SNE
pca = PCA(n_components=2)
stoch_pca = pca.fit_transform(stoch_states)

tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
stoch_tsne = tsne.fit_transform(stoch_states)
''')

code4 = nbf.v4.new_code_cell('''# Visualisation colorée par l'angle du pendule
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

sc1 = ax1.scatter(stoch_pca[:, 0], stoch_pca[:, 1], c=angles, cmap='hsv', alpha=0.7)
ax1.set_title('PCA de l\\'espace latent stochastique')
fig.colorbar(sc1, ax=ax1, label='Angle du Pendule (rad)')

sc2 = ax2.scatter(stoch_tsne[:, 0], stoch_tsne[:, 1], c=angles, cmap='hsv', alpha=0.7)
ax2.set_title('t-SNE de l\\'espace latent stochastique')
fig.colorbar(sc2, ax=ax2, label='Angle du Pendule (rad)')

plt.show()
''')

nb.cells = [md1, code1, code2, code3, code4]
nbf.write(nb, 'notebooks/latent_space_tsne.ipynb')
