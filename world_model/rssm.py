import torch
import torch.nn as nn
import torch.nn.functional as F

class RSSM(nn.Module):
    """
    Recurrent State-Space Model (RSSM) simplifié.
    Sépare la représentation de l'état en deux parties :
    - Déterministe (deter) : Mémoire RNN pour conserver l'historique temporel.
    - Stochastique (stoch) : Espace latent échantillonné pour modéliser l'incertitude.
    """
    def __init__(self, action_dim, deter_dim=200, stoch_dim=30, embed_dim=128):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim

        # RNN (GRUCell) : calcule le nouvel état déterministe à partir de l'état stochastique et de l'action précédents
        # Entrée = concat(stoch_{t-1}, action_{t-1})
        self.rnn = nn.GRUCell(stoch_dim + action_dim, deter_dim)

        # Modèle de transition (Prior) : p(z_t | h_t)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2 * stoch_dim) # mean and log variance
        )

        # Modèle de représentation (Posterior) : q(z_t | h_t, o_t)
        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2 * stoch_dim) # mean and log variance
        )

    def init_state(self, batch_size, device):
        """Initialise les états (déterministe et stochastique) à zéro pour le début d'une trajectoire."""
        deter = torch.zeros(batch_size, self.deter_dim, device=device)
        stoch = torch.zeros(batch_size, self.stoch_dim, device=device)
        return deter, stoch

    def get_stoch_state(self, stats):
        """Echantillonne z_t via le reparameterization trick : z = mu + sigma * epsilon"""
        mean, logvar = stats['mean'], stats['logvar']
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + std * eps

    def step_prior(self, prev_deter, prev_stoch, prev_action):
        """
        Transition 'imaginaire' (Prior) : Prédit l'état latent suivant sans observation (utilisé pendant la planification).
        """
        x = torch.cat([prev_stoch, prev_action], dim=-1)
        deter = self.rnn(x, prev_deter)
        
        prior_out = self.prior_net(deter)
        prior_mean, prior_logvar = torch.chunk(prior_out, 2, dim=-1)
        prior_stats = {'mean': prior_mean, 'logvar': prior_logvar}
        stoch = self.get_stoch_state(prior_stats)
        
        return deter, stoch, prior_stats

    def step_posterior(self, prev_deter, prev_stoch, prev_action, embed):
        """
        Transition observée (Posterior) : Prédit l'état latent en intégrant la nouvelle observation (utilisé pendant l'entraînement).
        """
        # 1. Calcul de l'état déterministe (idem que prior)
        x = torch.cat([prev_stoch, prev_action], dim=-1)
        deter = self.rnn(x, prev_deter)

        # 2. Calcul du prior pour la régularisation KL (on a quand même besoin de savoir ce que le prior aurait dit)
        prior_out = self.prior_net(deter)
        prior_mean, prior_logvar = torch.chunk(prior_out, 2, dim=-1)
        prior_stats = {'mean': prior_mean, 'logvar': prior_logvar}

        # 3. Calcul du posterior en combinant l'historique (deter) et la nouvelle observation encodée (embed)
        post_in = torch.cat([deter, embed], dim=-1)
        post_out = self.post_net(post_in)
        post_mean, post_logvar = torch.chunk(post_out, 2, dim=-1)
        post_stats = {'mean': post_mean, 'logvar': post_logvar}
        
        # On échantillonne l'état stochastique à partir du posterior
        stoch = self.get_stoch_state(post_stats)

        return deter, stoch, prior_stats, post_stats
