import torch

# Each simulated rank already has its own worker thread.
torch.set_num_threads(1)
