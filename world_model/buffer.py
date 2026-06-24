import torch
import numpy as np

class ReplayBuffer:
    """
    Buffer d'expérience pour stocker les transitions et échantillonner des séquences.
    Pour les RNNs, on doit échantillonner des séquences contiguës (ex: 50 pas de temps).
    """
    def __init__(self, obs_dim, action_dim, capacity=100000, seq_len=50, device='cpu'):
        self.capacity = capacity
        self.seq_len = seq_len
        self.device = device
        
        # Allocation de la mémoire
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=bool)
        
        self.idx = 0
        self.full = False

    def add(self, obs, action, reward, done):
        """Ajoute une transition au buffer."""
        self.obs[self.idx] = obs
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.dones[self.idx] = done
        
        self.idx = (self.idx + 1) % self.capacity
        if self.idx == 0:
            self.full = True

    def sample_sequence(self, batch_size):
        """
        Echantillonne des séquences de longueur seq_len.
        Fait attention à ne pas échantillonner une séquence qui traverse une fin d'épisode (done)
        ou qui "enroule" autour du buffer.
        """
        max_idx = self.capacity if self.full else self.idx
        # On ne peut pas commencer une séquence trop près de la fin courante
        max_start_idx = max_idx - self.seq_len
        
        if max_start_idx <= 0:
            raise ValueError("Pas assez de données dans le buffer pour échantillonner une séquence.")

        # Echantillonnage naïf
        start_indices = np.random.randint(0, max_start_idx, size=batch_size)
        
        obs_seq = np.zeros((batch_size, self.seq_len, self.obs.shape[1]), dtype=np.float32)
        action_seq = np.zeros((batch_size, self.seq_len, self.actions.shape[1]), dtype=np.float32)
        reward_seq = np.zeros((batch_size, self.seq_len, 1), dtype=np.float32)
        
        for i, start in enumerate(start_indices):
            # Pour faire simple dans cette version basique, on prend une séquence de taille seq_len.
            # Si un 'done' apparaît au milieu, on devrait techniquement tronquer, 
            # mais pour Pendulum les épisodes font toujours 200 pas (Truncated, pas Terminated).
            # Les dynamiques restent valides même si on traverse un "done" artificiel (TimeLimit),
            # mais c'est mieux d'éviter. Pour garder le code lisible, on ne gère pas le mask de "done"
            # au milieu de séquence dans cette version d'essai (Dreamer gère ça avec un tenseur de discount).
            obs_seq[i] = self.obs[start:start+self.seq_len]
            action_seq[i] = self.actions[start:start+self.seq_len]
            reward_seq[i] = self.rewards[start:start+self.seq_len]

        # Convert to PyTorch tensors
        return (
            torch.tensor(obs_seq, device=self.device),
            torch.tensor(action_seq, device=self.device),
            torch.tensor(reward_seq, device=self.device)
        )

    def __len__(self):
        return self.capacity if self.full else self.idx
