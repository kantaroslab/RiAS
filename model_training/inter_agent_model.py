import torch.nn as nn

class InterAgentNet(nn.Module):
    def __init__(self, input_dim=12):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # probability output
        )
    def forward(self, x):
        return self.model(x)
