"""PyTorch models for raw signal windows (the deep learning stage).

Needs the optional requirements:  pip install -r requirements-deep.txt
"""
import numpy as np
import torch
from torch import nn

ARCHS = ("cnn", "cnn_lstm")


class StressNet(nn.Module):
    """Four conv blocks shrink 1920 samples to 60 steps, then either average-pool them ("cnn")
    or let an LSTM read them in order ("cnn_lstm")."""

    def __init__(self, n_channels, n_classes, arch="cnn", width=16, dropout=0.3):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"arch must be one of {ARCHS}")
        self.arch = arch
        layers, c_in = [], n_channels
        for i, c_out in enumerate([width, 2 * width, 4 * width, 4 * width]):
            layers += [nn.Conv1d(c_in, c_out, kernel_size=7, padding=3), nn.BatchNorm1d(c_out),
                       nn.ReLU(), nn.MaxPool1d(4 if i == 0 else 2)]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        if arch == "cnn_lstm":
            self.lstm = nn.LSTM(c_in, 64, batch_first=True)
            c_in = 64
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def encode(self, x):  # x: (batch, channels, samples)
        return self.conv(x)  # (batch, channels, steps): the feature maps Grad-CAM looks at

    def classify(self, h):  # h: (batch, channels, steps)
        if self.arch == "cnn_lstm":
            h, _ = self.lstm(h.transpose(1, 2))  # (batch, steps, 64)
            h = h[:, -1]  # state after the last step
        else:
            h = h.mean(dim=2)  # global average pooling over time
        return self.head(h)

    def forward(self, x):
        return self.classify(self.encode(x))


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def preprocess(X):
    """Pulse amplitude varies by wearer and fit, so z-score the BVP channel inside each window.
    Other channels keep their absolute level (a high skin conductance level is informative)."""
    X = np.array(X, dtype=np.float32)
    b = X[:, 0]
    X[:, 0] = (b - b.mean(axis=1, keepdims=True)) / (b.std(axis=1, keepdims=True) + 1e-6)
    return X


def fit_normalizer(X):
    return X.mean(axis=(0, 2)), X.std(axis=(0, 2)) + 1e-6


def normalize(X, mean, std):
    return ((X - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def train_model(X, y, n_classes, arch="cnn", epochs=20, lr=2e-3, batch_size=64, seed=0, device="cpu"):
    """Train from scratch on preprocessed windows. Returns (model, channel mean, channel std)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = fit_normalizer(X)
    Xt = torch.from_numpy(normalize(X, mean, std)).to(device)
    y = np.array(y, dtype=np.int64)  # a writable copy (pandas can hand us read-only arrays)
    yt = torch.from_numpy(y).to(device)

    model = StressNet(X.shape[1], n_classes, arch).to(device)
    counts = np.bincount(y, minlength=n_classes)
    weights = torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)  # classes are imbalanced, so weight them
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n_batches = max(1, len(y) // batch_size)  # drop the ragged last batch (BatchNorm needs > 1 sample)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * n_batches)

    for _ in range(epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(len(y))).to(device)
        for b in range(n_batches):
            idx = order[b * batch_size: (b + 1) * batch_size]
            xb = Xt[idx] + 0.05 * torch.randn_like(Xt[idx])  # light noise augmentation
            opt.zero_grad()
            loss_fn(model(xb), yt[idx]).backward()
            opt.step()
            sched.step()
    return model, mean, std


@torch.no_grad()
def predict_proba(model, X_norm, device="cpu", batch_size=128):
    model.eval()
    model.to(device)
    out = []
    for i in range(0, len(X_norm), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X_norm[i: i + batch_size])).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def save_bundle(path, model, mean, std, n_classes, class_names):
    torch.save({"state_dict": model.state_dict(), "arch": model.arch, "n_channels": len(mean),
                "n_classes": n_classes, "class_names": list(class_names),
                "mean": torch.as_tensor(mean), "std": torch.as_tensor(std)}, path)


def load_bundle(path):
    """Returns (model in eval mode, channel mean, channel std, info dict)."""
    b = torch.load(path, map_location="cpu", weights_only=True)
    model = StressNet(b["n_channels"], b["n_classes"], b["arch"])
    model.load_state_dict(b["state_dict"])
    model.eval()
    info = {k: b[k] for k in ("arch", "n_classes", "class_names")}
    return model, b["mean"].numpy(), b["std"].numpy(), info
