import torch
import torch.nn as nn
from torch.distributions import kl_divergence, Normal
from .networks import Encoder, Decoder, RewardModel
from .rssm import RSSM

class WorldModel(nn.Module):
    """
    Encapsule l'ensemble du World Model (Encoder, RSSM, Decoder, RewardModel)
    et gère le calcul de la fonction de perte (Loss).
    """
    def __init__(self, obs_dim, action_dim, deter_dim=200, stoch_dim=30, embed_dim=128, lr=1e-3):
        super().__init__()
        self.encoder = Encoder(obs_dim, embed_dim)
        self.rssm = RSSM(action_dim, deter_dim, stoch_dim, embed_dim)
        self.decoder = Decoder(deter_dim, stoch_dim, obs_dim)
        self.reward_model = RewardModel(deter_dim, stoch_dim)
        
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        
    def compute_loss(self, obs_seq, action_seq, reward_seq):
        """
        Calcule la perte sur une trajectoire complète (batch of sequences).
        obs_seq : [batch_size, seq_len, obs_dim]
        action_seq : [batch_size, seq_len, action_dim]
        reward_seq : [batch_size, seq_len, 1]
        """
        batch_size, seq_len, _ = obs_seq.shape
        device = obs_seq.device
        
        # Encodage de toutes les observations d'un coup
        # embed_seq : [batch_size, seq_len, embed_dim]
        embed_seq = self.encoder(obs_seq)
        
        # Initialisation de l'état latent
        prev_deter, prev_stoch = self.rssm.init_state(batch_size, device)
        
        # On suppose que l'action à t=0 qui mène à obs_seq[:, 0] est zéro
        # Ou on décale les actions : action_seq[:, t] a mené à obs_seq[:, t+1].
        # Pour faire simple dans la boucle, l'action précédente au temps t est action_seq[:, t-1]
        # (avec action nulle pour t=0)
        
        priors_mean, priors_logvar = [], []
        posts_mean, posts_logvar = [], []
        deters, stochs = [], []
        
        # Boucle temporelle (le RSSM est un RNN, donc séquentiel)
        for t in range(seq_len):
            if t == 0:
                prev_action = torch.zeros_like(action_seq[:, 0])
            else:
                prev_action = action_seq[:, t-1]
            
            embed = embed_seq[:, t]
            
            # Un pas de posterior (entraînement = accès à la vraie observation)
            prev_deter, prev_stoch, prior_stats, post_stats = self.rssm.step_posterior(
                prev_deter, prev_stoch, prev_action, embed
            )
            
            deters.append(prev_deter)
            stochs.append(prev_stoch)
            priors_mean.append(prior_stats['mean'])
            priors_logvar.append(prior_stats['logvar'])
            posts_mean.append(post_stats['mean'])
            posts_logvar.append(post_stats['logvar'])
            
        # Empilement pour appliquer les MLP en batch sur toute la séquence
        deters = torch.stack(deters, dim=1) # [batch_size, seq_len, deter_dim]
        stochs = torch.stack(stochs, dim=1) # [batch_size, seq_len, stoch_dim]
        priors_mean = torch.stack(priors_mean, dim=1)
        priors_logvar = torch.stack(priors_logvar, dim=1)
        posts_mean = torch.stack(posts_mean, dim=1)
        posts_logvar = torch.stack(posts_logvar, dim=1)
        
        # 1. Perte de Reconstruction (Decoder)
        obs_pred = self.decoder(deters, stochs)
        # Erreur quadratique moyenne (MSE) sur les observations
        recon_loss = nn.functional.mse_loss(obs_pred, obs_seq)
        
        # 2. Perte de Récompense (Reward Model)
        reward_pred = self.reward_model(deters, stochs)
        reward_loss = nn.functional.mse_loss(reward_pred, reward_seq)
        
        # 3. Divergence KL (KL Loss)
        # KL entre posterior (q) et prior (p) : D_KL(q || p)
        # Formule analytique pour 2 Gaussiennes indépendantes (diagonales)
        std_p = torch.exp(0.5 * priors_logvar)
        std_q = torch.exp(0.5 * posts_logvar)
        
        dist_p = Normal(priors_mean, std_p)
        dist_q = Normal(posts_mean, std_q)
        
        kl_loss = kl_divergence(dist_q, dist_p).sum(dim=-1).mean()
        # Note : en pratique dans Dreamer, on clip la KL loss (KL balancing / Free nats) 
        # pour éviter d'ignorer totalement l'information (ex: torch.clamp(kl_loss, min=1.0))
        kl_loss = torch.clamp(kl_loss, min=1.0)
        
        # Somme pondérée
        total_loss = recon_loss + reward_loss + kl_loss
        
        logs = {
            'loss': total_loss.item(),
            'recon_loss': recon_loss.item(),
            'reward_loss': reward_loss.item(),
            'kl_loss': kl_loss.item()
        }
        
        return total_loss, logs

    def train_step(self, obs_seq, action_seq, reward_seq):
        """Exécute une étape d'optimisation."""
        self.optimizer.zero_grad()
        loss, logs = self.compute_loss(obs_seq, action_seq, reward_seq)
        loss.backward()
        # Gradient clipping pour la stabilité (très important avec les RNN)
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=100.0)
        self.optimizer.step()
        return logs
