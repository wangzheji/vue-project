import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
from ..utils.paths import PROCESSED_DIR, FIGS_DIR


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DenoisingAutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 64, p_drop: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


class FusionHead(nn.Module):
    def __init__(self, latent_dim: int, input_dim: int):
        super().__init__()
        # Late fusion: combine latent z and raw input x
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim + input_dim, 128), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, z: torch.Tensor, x: torch.Tensor):
        fused = torch.cat([z, x], dim=1)
        logits = self.classifier(fused)
        return logits


def load_arrays():
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_dae_tabfusion(epochs: int = 20, batch_size: int = 512, latent_dim: int = 64):
    X_train, X_val, X_test, y_train, y_val, y_test = load_arrays()
    Xtr = torch.tensor(np.vstack([X_train, X_val]), dtype=torch.float32, device=device())
    ytr = torch.tensor(np.concatenate([y_train, y_val]), dtype=torch.float32, device=device()).view(-1, 1)
    Xte = torch.tensor(X_test, dtype=torch.float32, device=device())
    yte = torch.tensor(y_test, dtype=torch.float32, device=device()).view(-1, 1)

    input_dim = Xtr.shape[1]
    dae = DenoisingAutoEncoder(input_dim=input_dim, latent_dim=latent_dim).to(device())
    head = FusionHead(latent_dim=latent_dim, input_dim=input_dim).to(device())

    recon_loss = nn.MSELoss()
    bce_logits = nn.BCEWithLogitsLoss()
    opt = optim.Adam(list(dae.parameters()) + list(head.parameters()), lr=1e-3)

    num_batches = int(np.ceil(Xtr.shape[0] / batch_size))
    for ep in range(epochs):
        perm = torch.randperm(Xtr.shape[0], device=device())
        dae.train(); head.train()
        epoch_loss = 0.0
        for bi in range(num_batches):
            idx = perm[bi*batch_size:(bi+1)*batch_size]
            xb = Xtr[idx]
            yb = ytr[idx]
            noise = torch.randn_like(xb) * 0.05
            x_noisy = xb + noise

            x_hat, z = dae(x_noisy)
            logits = head(z, xb)
            loss = recon_loss(x_hat, xb) + bce_logits(logits, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        # simple schedule
        if (ep+1) % 10 == 0:
            for g in opt.param_groups:
                g["lr"] *= 0.5

    # eval
    dae.eval(); head.eval()
    with torch.no_grad():
        _, z_te = dae(Xte)
        logits = head(z_te, Xte)
        proba = torch.sigmoid(logits).cpu().numpy().ravel()
        y_true = yte.cpu().numpy().ravel()

    auc = roc_auc_score(y_true, proba)
    ap = average_precision_score(y_true, proba)

    fpr, tpr, _ = roc_curve(y_true, proba)
    prec, rec, _ = precision_recall_curve(y_true, proba)

    plt.figure()
    plt.plot(fpr, tpr, label=f"DAE-TabFusion AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "roc_dae_tabfusion.png"))
    plt.close()

    plt.figure()
    plt.plot(rec, prec, label=f"DAE-TabFusion AP={ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "pr_dae_tabfusion.png"))
    plt.close()

    return "dae_tabfusion", {"auc": float(auc), "ap": float(ap)}