import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_mean_pool


class CheckpointGIN(nn.Module):
    """
    Matches checkpoint keys:
      convs.k.eps
      convs.k.nn.0.*
      convs.k.nn.2.*
      bns.k.*
      head.0.*
      head.3.*
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.2
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),   # head.0
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),            # head.3
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = torch.relu(x)
            x = self.dropout(x)

        x = global_mean_pool(x, batch)
        logits = self.head(x).view(-1)
        return logits
