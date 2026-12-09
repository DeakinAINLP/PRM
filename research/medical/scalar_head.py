"""Single scalar readout used by the six discriminative PRM channels."""

from torch import nn

class MLPHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, use_sigmoid=True):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)]
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, hidden_state):
        return self.net(hidden_state)
