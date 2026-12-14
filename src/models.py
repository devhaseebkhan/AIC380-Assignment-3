"""Neural network architectures used in the assignment."""
import torch
import torch.nn as nn


class StandardMLP(nn.Module):
    def __init__(self, input_dim=13):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


class ResidualBlock(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return self.relu(x + residual)


class ResidualMLP(nn.Module):
    def __init__(self, input_dim=13):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, 128)
        self.block = ResidualBlock(128)
        self.output_layer = nn.Linear(128, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.input_layer(x))
        x = self.block(x)
        return self.output_layer(x).squeeze(1)


class CNN1D(nn.Module):
    def __init__(self, input_dim=13):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_layer = nn.Linear(64, 1)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.output_layer(x).squeeze(1)
