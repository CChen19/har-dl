"""Model definitions. Every model maps (batch, 128, 9) -> (batch, 6) logits."""
import torch
import torch.nn as nn

import config


class MLP(nn.Module):
    """Fully connected network on the flattened window (no notion of time)."""

    def __init__(self, hidden=(512, 256), dropout=0.3):
        super().__init__()
        layers, d = [nn.Flatten()], config.SEQ_LEN * config.N_CHANNELS
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, config.N_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResBlock1D(nn.Module):
    """Two conv-BN-ReLU layers with an identity (or 1x1 conv) shortcut."""

    def __init__(self, c_in, c_out, kernel, stride):
        super().__init__()
        pad = kernel // 2
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, stride, pad, bias=False),
            nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, kernel, 1, pad, bias=False),
            nn.BatchNorm1d(c_out),
        )
        self.skip = (
            nn.Identity() if stride == 1 and c_in == c_out
            else nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))
        )
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ResCNN1D(nn.Module):
    """1D residual CNN: learns local motion patterns along the time axis."""

    def __init__(self, channels=(64, 128, 128), kernel=7, dropout=0.3):
        super().__init__()
        c0 = channels[0]
        self.stem = nn.Sequential(
            nn.Conv1d(config.N_CHANNELS, c0, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(c0), nn.ReLU(),
        )
        blocks, c_in = [], c0
        for i, c in enumerate(channels):
            blocks.append(ResBlock1D(c_in, c, kernel, stride=1 if i == 0 else 2))
            c_in = c
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(c_in, config.N_CLASSES))

    def forward(self, x):                 # x: (B, T, C)
        x = x.transpose(1, 2)              # Conv1d wants (B, C, T)
        return self.head(self.blocks(self.stem(x)))


class GRUNet(nn.Module):
    """Recurrent model: a (bi)GRU reads the window step by step."""

    def __init__(self, hidden=64, layers=2, dropout=0.3, bidirectional=True):
        super().__init__()
        self.rnn = nn.GRU(config.N_CHANNELS, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0,
                          bidirectional=bidirectional)
        self.n_dirs = 2 if bidirectional else 1
        d = hidden * self.n_dirs
        # Concatenate the mean over time and the final hidden state of each direction.
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, config.N_CLASSES))

    def forward(self, x):
        out, h_n = self.rnn(x)             # out: (B, T, d); h_n: (layers*dirs, B, hidden)
        # Use h_n rather than out[:, -1]: in a bidirectional GRU the backward half
        # of out[:, -1] has seen only the last time step, while its final state
        # (h_n) has read the whole window from the end back to the start.
        last = h_n[-self.n_dirs:].transpose(0, 1).reshape(x.size(0), -1)   # (B, d)
        feat = torch.cat([out.mean(1), last], dim=1)
        return self.head(feat)


MODEL_CLASSES = {"mlp": MLP, "cnn": ResCNN1D, "gru": GRUNet}


def build_model(name, **overrides):
    """Create a model by name with the hyperparameters in config.MODELS."""
    kwargs = {**config.MODELS[name], **overrides}
    return MODEL_CLASSES[name](**kwargs)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
