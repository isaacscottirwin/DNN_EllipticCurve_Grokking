"""Transformer and MLP architectures."""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, num_points, seq_length, embedding_dim,
                 hidden_dim, num_classes, num_hidden_layers=2):
        super().__init__()

        self.embedding = nn.Embedding(num_points, embedding_dim)
        layers = []
        input_dim = seq_length * embedding_dim

        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = self.embedding(x)
        x = torch.flatten(x, start_dim=1)
        return self.network(x)

class Transformer(nn.Module):
    def __init__(self, num_points, embedding_dim, hidden_dim,
                 num_classes, num_heads=4, num_layers=2,
                 dropout=0.0):
        if embedding_dim % num_heads != 0:
            raise ValueError(f"embedding_dim: {embedding_dim} must be divisible by numheads: {num_heads}.")
        
        super().__init__()
        self.embedding = nn.Embedding(num_points, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = self.encoder(x)
        x = torch.mean(x, dim=1)
        z = self.fc(x)
        return z


        