"""
CNN classifier module.
"""

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import pandas as pd
from config import DEVICE, SEED, CNN_GRID, CNN_MIN_PRECISION_TARGET, PATCH_SIZE


class DropletCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.10),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout2d(0.20),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.net(x).view(x.size(0), -1)
        return self.fc(x)


class PatchDataset(Dataset):
    def __init__(self, samples, augment=True):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        x = torch.tensor(img).permute(2, 0, 1).float() / 255.0
        if self.augment:
            if torch.rand(1).item() > 0.5:
                x = torch.flip(x, dims=[2])
            if torch.rand(1).item() > 0.5:
                x = torch.flip(x, dims=[1])
        y = torch.tensor(label, dtype=torch.long)
        return x, y


def cnn_predict_with_tta(model, ten):
    """Predict with test-time augmentation."""
    variants = [
        ten,
        torch.flip(ten, dims=[3]),  # horizontal
        torch.flip(ten, dims=[2]),  # vertical
    ]
    probs = []
    with torch.no_grad():
        for v in variants:
            p = float(torch.softmax(model(v), dim=1)[0, 1].item())
            probs.append(p)
    return float(np.mean(probs))


def f1_score_binary(y_true, y_pred):
    """Calculate binary F1 score."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall + 1e-12)


def binary_stats(y_true, y_pred):
    """Calculate binary classification stats."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return precision, recall, f1


def train_and_tune_cnn(samples, out_dir):
    """Train and tune CNN classifier."""
    if len(samples) < 20:
        raise RuntimeError(f"Not enough training patches: {len(samples)}")

    history = []
    best_score = -1.0
    best_cfg = None
    best_state = None

    if len(samples) < 100:
        cfg = {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": min(32, len(samples)), "epochs": 8}
        ds = PatchDataset(samples, augment=True)
        n_train = max(1, int(0.8 * len(ds)))
        n_val = max(1, len(ds) - n_train)
        if n_train + n_val > len(ds):
            n_train = len(ds) - 1
            n_val = 1
        train_ds, val_ds = random_split(ds, [n_train, n_val])
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

        model = DropletCNN().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        local_best = -1.0
        local_state = None
        for epoch in range(cfg["epochs"]):
            model.train()
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                loss = loss_fn(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    probs = torch.softmax(model(x.to(DEVICE)), dim=1)[:, 1].detach().cpu().numpy()
                    preds = (probs >= 0.5).astype(int)
                    y_true.extend(y.numpy().tolist())
                    y_pred.extend(preds.tolist())
            f1 = f1_score_binary(y_true, y_pred)
            history.append({"cfg": str(cfg), "epoch": epoch + 1, "val_f1": f1})
            if f1 > local_best:
                local_best = f1
                local_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        best_score = local_best
        best_cfg = cfg
        best_state = local_state

    else:
        for cfg in CNN_GRID:
            ds = PatchDataset(samples, augment=True)
            n_train = int(0.8 * len(ds))
            n_val = len(ds) - n_train
            train_ds, val_ds = random_split(ds, [n_train, n_val])
            train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

            model = DropletCNN().to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

            local_best = -1.0
            local_state = None

            for epoch in range(cfg["epochs"]):
                model.train()
                for x, y in train_loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    loss = loss_fn(model(x), y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                model.eval()
                y_true, y_pred = [], []
                with torch.no_grad():
                    for x, y in val_loader:
                        x = x.to(DEVICE)
                        logits = model(x)
                        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                        preds = (probs >= 0.5).astype(int)
                        y_true.extend(y.numpy().tolist())
                        y_pred.extend(preds.tolist())
                f1 = f1_score_binary(y_true, y_pred)
                history.append({"cfg": str(cfg), "epoch": epoch + 1, "val_f1": f1})

                if f1 > local_best:
                    local_best = f1
                    local_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if local_best > best_score:
                best_score = local_best
                best_cfg = cfg
                best_state = local_state

    best_model = DropletCNN().to(DEVICE)
    best_model.load_state_dict(best_state)
    best_model.eval()

    # Tune probability threshold
    ds = PatchDataset(samples, augment=False)
    n_train = int(0.8 * len(ds))
    n_val = len(ds) - n_train
    _, val_ds = random_split(ds, [n_train, n_val])
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    y_true, y_prob = [], []
    with torch.no_grad():
        for x, y in val_loader:
            logits = best_model(x.to(DEVICE))
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            y_true.extend(y.numpy().tolist())
            y_prob.extend(probs.tolist())

    best_thr = 0.50
    best_thr_f1 = -1.0
    best_thr_precision = 0.0
    best_thr_recall = 0.0
    for thr in np.arange(0.35, 0.91, 0.05):
        y_pred = [1 if p >= thr else 0 for p in y_prob]
        precision, recall, f1 = binary_stats(y_true, y_pred)
        if precision >= CNN_MIN_PRECISION_TARGET:
            if f1 > best_thr_f1:
                best_thr_f1 = f1
                best_thr_precision = precision
                best_thr_recall = recall
                best_thr = float(thr)
        else:
            score = 0.70 * precision + 0.30 * f1
            current_score = 0.70 * best_thr_precision + 0.30 * best_thr_f1
            if best_thr_f1 < 0 or score > current_score:
                best_thr_f1 = f1
                best_thr_precision = precision
                best_thr_recall = recall
                best_thr = float(thr)

    pd.DataFrame(history).to_csv(out_dir / "cnn_tuning_history.csv", index=False)
    torch.save(best_model.state_dict(), out_dir / "droplet_cnn_best.pth")
    with open(out_dir / "cnn_selected_config.json", "w", encoding="utf-8") as f:
        import json
        json.dump(
            {
                "best_cfg": best_cfg,
                "best_val_f1": best_score,
                "best_prob_threshold": best_thr,
                "thr_f1": best_thr_f1,
                "thr_precision": best_thr_precision,
                "thr_recall": best_thr_recall,
                "precision_target": CNN_MIN_PRECISION_TARGET,
            },
            f,
            indent=2,
        )

    return best_model, best_thr
