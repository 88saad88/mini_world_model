import torch
import torch.nn as nn

class Encoder(nn.Module):
    """
    Encode une observation vectorielle en une représentation intermédiaire.
    Pour Pendulum ou CartPole, un simple MLP suffit.
    """
    def __init__(self, obs_dim, embed_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
            nn.ReLU()
        )

    def forward(self, obs):
        return self.net(obs)


class Decoder(nn.Module):
    """
    Reconstruit l'observation à partir de l'état latent (déterministe + stochastique).
    Utile pour fournir un signal d'apprentissage via la loss de reconstruction (MSE).
    """
    def __init__(self, deter_dim, stoch_dim, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, obs_dim)
        )

    def forward(self, deter, stoch):
        """
        Concatène l'état déterministe (RNN) et stochastique pour décoder.
        """
        x = torch.cat([deter, stoch], dim=-1)
        return self.net(x)


class RewardModel(nn.Module):
    """
    Prédit la récompense attendue à partir de l'état latent.
    """
    def __init__(self, deter_dim, stoch_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, deter, stoch):
        x = torch.cat([deter, stoch], dim=-1)
        return self.net(x)
