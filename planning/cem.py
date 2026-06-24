import torch
import torch.nn as nn
import torch.nn.functional as F

class CEMPlanner:
    """
    Planificateur CEM pour actions CONTINUES.
    """
    def __init__(self, model, action_dim, horizon=15, num_samples=1000, num_elite=100, num_iters=5, action_min=-2.0, action_max=2.0):
        self.model = model
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elite = num_elite
        self.num_iters = num_iters
        
        self.action_min = action_min
        self.action_max = action_max

    def evaluate_action_sequences(self, prev_deter, prev_stoch, action_seqs):
        num_samples = action_seqs.size(0)
        deter = prev_deter.expand(num_samples, -1)
        stoch = prev_stoch.expand(num_samples, -1)
        
        total_rewards = torch.zeros(num_samples, device=deter.device)
        
        for t in range(self.horizon):
            action = action_seqs[:, t]
            deter, stoch, _ = self.model.rssm.step_prior(deter, stoch, action)
            reward = self.model.reward_model(deter, stoch).squeeze(-1)
            total_rewards += reward
            
        return total_rewards

    @torch.no_grad()
    def plan(self, obs, prev_deter, prev_stoch, prev_action):
        device = obs.device
        embed = self.model.encoder(obs)
        new_deter, new_stoch, _, _ = self.model.rssm.step_posterior(
            prev_deter, prev_stoch, prev_action, embed
        )
        
        mean_actions = torch.zeros(self.horizon, self.action_dim, device=device)
        std_actions = torch.ones(self.horizon, self.action_dim, device=device)
        
        for i in range(self.num_iters):
            samples = torch.randn(self.num_samples, self.horizon, self.action_dim, device=device)
            action_seqs = mean_actions.unsqueeze(0) + samples * std_actions.unsqueeze(0)
            action_seqs = torch.clamp(action_seqs, self.action_min, self.action_max)
            
            rewards = self.evaluate_action_sequences(new_deter, new_stoch, action_seqs)
            
            _, elite_indices = torch.topk(rewards, self.num_elite)
            elite_actions = action_seqs[elite_indices]
            
            mean_actions = elite_actions.mean(dim=0)
            std_actions = elite_actions.std(dim=0)
            std_actions = torch.clamp(std_actions, min=0.1)

        best_action = mean_actions[0].unsqueeze(0)
        return best_action, new_deter, new_stoch


class CEMPlannerDiscrete:
    """
    Planificateur CEM adapté pour les actions DISCRÈTES (ex: CartPole).
    Maintient une distribution de probabilité (catégorielle) pour chaque pas de temps.
    """
    def __init__(self, model, num_actions, horizon=15, num_samples=1000, num_elite=100, num_iters=5):
        self.model = model
        self.num_actions = num_actions
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elite = num_elite
        self.num_iters = num_iters

    def evaluate_action_sequences(self, prev_deter, prev_stoch, action_seqs):
        """action_seqs: [num_samples, horizon, num_actions] (one-hot vectors)"""
        num_samples = action_seqs.size(0)
        deter = prev_deter.expand(num_samples, -1)
        stoch = prev_stoch.expand(num_samples, -1)
        
        total_rewards = torch.zeros(num_samples, device=deter.device)
        
        for t in range(self.horizon):
            action = action_seqs[:, t]
            deter, stoch, _ = self.model.rssm.step_prior(deter, stoch, action)
            reward = self.model.reward_model(deter, stoch).squeeze(-1)
            total_rewards += reward
            
        return total_rewards

    @torch.no_grad()
    def plan(self, obs, prev_deter, prev_stoch, prev_action):
        """prev_action doit être un tenseur one-hot [1, num_actions]"""
        device = obs.device
        embed = self.model.encoder(obs)
        new_deter, new_stoch, _, _ = self.model.rssm.step_posterior(
            prev_deter, prev_stoch, prev_action, embed
        )
        
        # Initialisation : distribution uniforme pour chaque pas de temps
        # probas: [horizon, num_actions]
        probas = torch.ones(self.horizon, self.num_actions, device=device) / self.num_actions
        
        for i in range(self.num_iters):
            # Echantillonnage selon les probabilités via torch.multinomial
            # On flatten pour échantillonner, puis on reshape
            p_flat = probas.unsqueeze(0).expand(self.num_samples, -1, -1).reshape(-1, self.num_actions)
            sampled_indices = torch.multinomial(p_flat, 1).squeeze(-1) # [num_samples * horizon]
            sampled_indices = sampled_indices.view(self.num_samples, self.horizon)
            
            # Convertir en one-hot pour passer dans le modèle
            action_seqs = F.one_hot(sampled_indices, num_classes=self.num_actions).float()
            
            rewards = self.evaluate_action_sequences(new_deter, new_stoch, action_seqs)
            
            _, elite_indices = torch.topk(rewards, self.num_elite)
            elite_actions_indices = sampled_indices[elite_indices] # [num_elite, horizon]
            
            # Mise à jour des probabilités en comptant les fréquences des élites
            # On utilise un peu de lissage (Laplace smoothing) pour éviter les probabilités à 0
            new_probas = torch.zeros_like(probas)
            for t in range(self.horizon):
                counts = torch.bincount(elite_actions_indices[:, t], minlength=self.num_actions).float()
                new_probas[t] = (counts + 1.0) / (self.num_elite + self.num_actions)
                
            probas = new_probas

        # On choisit l'action la plus probable au premier pas de temps
        best_action_idx = torch.argmax(probas[0]).item()
        best_action_onehot = F.one_hot(torch.tensor([best_action_idx], device=device), num_classes=self.num_actions).float()
        
        return best_action_onehot, new_deter, new_stoch
