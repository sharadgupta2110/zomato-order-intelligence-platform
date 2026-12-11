"""CPU cancellation challenger with validation-based early stopping."""

import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8


class CancelMLP(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_features, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def parameter_counts(model, input_features):
    linear = (input_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batch_norm = 2 * (64 + 32)
    manual = linear + batch_norm
    actual = sum(parameter.numel() for parameter in model.parameters())
    assert manual == actual
    return manual, actual


@torch.inference_mode()
def predict_logits(model, features):
    model.eval()
    return model(features)


def train_challenger(x_fit, y_fit, x_val, y_val):
    """Fit on the 80% partition and retain the epoch with highest validation AP."""
    torch.manual_seed(SEED)
    model = CancelMLP(x_fit.shape[1])
    counts = parameter_counts(model, x_fit.shape[1])
    weight = (y_fit == 0).sum() / (y_fit == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, threshold=0,
    )
    batches = DataLoader(
        TensorDataset(x_fit, y_fit), batch_size=BATCH_SIZE, shuffle=True,
        drop_last=len(y_fit) % BATCH_SIZE == 1,
        generator=torch.Generator().manual_seed(SEED),
    )
    history = []
    best_ap = -1.0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        total_loss = 0.0
        seen = 0
        for features, labels in batches:
            optimizer.zero_grad()
            logits = model(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
        logits = predict_logits(model, x_val)
        val_loss = loss_fn(logits, y_val).item()
        ap = average_precision_score(y_val.numpy(), logits.sigmoid().numpy())
        scheduler.step(ap)
        train_loss = total_loss / seen
        history.append((epoch, train_loss, val_loss, ap, lr))
        print(f"Epoch {epoch:02d}: train loss {train_loss:.6f}, validation loss {val_loss:.6f}, "
              f"validation PR-AUC {ap:.6f}, LR {lr:.6g}.")
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
            best_logits = logits.clone()
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    return model, history, best_epoch, best_logits, counts, weight.item()
