import torch
from world_model import WorldModel

def test_world_model():
    batch_size = 8
    seq_len = 50
    obs_dim = 3    # Pendulum
    action_dim = 1 # Pendulum
    
    # Fake data
    obs_seq = torch.randn(batch_size, seq_len, obs_dim)
    action_seq = torch.randn(batch_size, seq_len, action_dim)
    reward_seq = torch.randn(batch_size, seq_len, 1)
    
    # Init model
    print("Initialisation du World Model...")
    model = WorldModel(obs_dim=obs_dim, action_dim=action_dim)
    
    # Test forward and loss computation
    print("Test du forward pass et calcul de la loss...")
    loss, logs = model.compute_loss(obs_seq, action_seq, reward_seq)
    
    print(f"Loss calculée : {loss.item():.4f}")
    for k, v in logs.items():
        print(f"  {k}: {v:.4f}")
        
    # Test backward
    print("Test du backward pass (optimisation)...")
    logs_train = model.train_step(obs_seq, action_seq, reward_seq)
    print("Train step OK!")
    
if __name__ == "__main__":
    test_world_model()
