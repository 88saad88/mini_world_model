import nbformat as nbf
nb = nbf.v4.new_notebook()

md1 = nbf.v4.new_markdown_cell('# Visualisation du World Model (Phase 2)\nCe notebook permet de comparer une trajectoire réelle de Pendulum-v1 avec la trajectoire imaginée/reconstruite par notre World Model hors-ligne.')

code1 = nbf.v4.new_code_cell('''import torch
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
sys.path.append(os.path.abspath('..'))
from world_model import WorldModel

# Paramètres
device = torch.device('cpu')
env = gym.make('Pendulum-v1')
obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

# Charger le modèle entraîné
model = WorldModel(obs_dim, action_dim).to(device)
try:
    model.load_state_dict(torch.load('../checkpoints/world_model_phase2.pth', map_location=device, weights_only=True))
    print("Modèle chargé avec succès !")
except FileNotFoundError:
    print("Modèle non trouvé. Veuillez d'abord lancer 'python train_offline.py' à la racine du projet.")
''')

code2 = nbf.v4.new_code_cell('''# Collecter une vraie trajectoire
obs_list = []
action_list = []

obs, _ = env.reset()
for _ in range(50):
    action = env.action_space.sample()
    obs_list.append(obs)
    action_list.append(action)
    obs, _, _, _, _ = env.step(action)

obs_seq = torch.tensor(np.array(obs_list), dtype=torch.float32).unsqueeze(0).to(device) # [1, 50, 3]
action_seq = torch.tensor(np.array(action_list), dtype=torch.float32).unsqueeze(0).to(device) # [1, 50, 1]

print("Trajectoire réelle collectée. Forme :", obs_seq.shape)
''')

code3 = nbf.v4.new_code_cell('''# Reconstruire la trajectoire avec le World Model
model.eval()
with torch.no_grad():
    embed_seq = model.encoder(obs_seq)
    
    prev_deter, prev_stoch = model.rssm.init_state(1, device)
    
    deters = []
    stochs = []
    
    for t in range(50):
        if t == 0:
            prev_action = torch.zeros_like(action_seq[:, 0])
        else:
            prev_action = action_seq[:, t-1]
            
        embed = embed_seq[:, t]
        
        # On utilise le posterior (car on reconstruit une trajectoire vue)
        prev_deter, prev_stoch, _, _ = model.rssm.step_posterior(prev_deter, prev_stoch, prev_action, embed)
        
        deters.append(prev_deter)
        stochs.append(prev_stoch)
        
    deters = torch.stack(deters, dim=1)
    stochs = torch.stack(stochs, dim=1)
    
    obs_pred = model.decoder(deters, stochs)

obs_pred_np = obs_pred.squeeze(0).cpu().numpy()
obs_real_np = obs_seq.squeeze(0).cpu().numpy()
''')

code4 = nbf.v4.new_code_cell('''# Visualisation
fig, axes = plt.subplots(3, 1, figsize=(10, 8))
titles = ['cos(theta)', 'sin(theta)', 'theta dot']

for i in range(3):
    axes[i].plot(obs_real_np[:, i], label='Réel', color='blue')
    axes[i].plot(obs_pred_np[:, i], label='Reconstruit (World Model)', color='red', linestyle='--')
    axes[i].set_title(titles[i])
    axes[i].legend()

plt.tight_layout()
plt.show()
''')

nb.cells = [md1, code1, code2, code3, code4]
nbf.write(nb, 'notebooks/visualisations.ipynb')
