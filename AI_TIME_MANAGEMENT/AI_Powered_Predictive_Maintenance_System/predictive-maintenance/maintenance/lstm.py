"""PyTorch multivariate next-cycle forecasting model."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from .config import SENSORS, WINDOW

class SensorLSTM(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(len(SENSORS), hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(SENSORS))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])

def sequences(df, scaler, window=WINDOW):
    """For target cycle t, input only t-window through t-1 of SAME machine."""
    xs, ys, keys = [], [], []
    for machine, sub in df.groupby("machine_id", sort=True):
        sub = sub.sort_values("cycle")
        a = scaler.transform(sub[SENSORS]).astype(np.float32)
        for i in range(window, len(a)):
            xs.append(a[i-window:i])
            ys.append(a[i])
            keys.append((machine, int(sub.cycle.iloc[i])))
    if not xs:
        raise ValueError(f"At least {window+1} consecutive readings per machine are required.")
    return np.asarray(xs), np.asarray(ys), keys

def fit_lstm(train, val, scaler, epochs=8, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    x, y, _ = sequences(train, scaler)
    vx, vy, _ = sequences(val, scaler)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = SensorLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    criterion = nn.MSELoss()
    best, best_loss, history = None, float("inf"), []
    for epoch in range(epochs):
        model.train()
        losses = []
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            loss = float(criterion(model(torch.from_numpy(vx)), torch.from_numpy(vy)))
        history.append({"epoch": epoch+1, "train_mse": float(np.mean(losses)), "validation_mse": loss})
        if loss < best_loss:
            best_loss = loss
            best = {k: v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    return model.eval(), history

def forecast(model, x):
    model.eval()
    with torch.no_grad():
        batches = [model(torch.from_numpy(part.astype(np.float32))).numpy()
                   for part in np.array_split(x, max(1, (len(x)+511)//512))]
    return np.concatenate(batches)

def residual_scores(model, x, y):
    return np.sqrt(np.mean((forecast(model, x) - y)**2, axis=1))

def latest_windows(df, scaler):
    xs, keys = [], []
    for machine, sub in df.groupby("machine_id", sort=True):
        a = scaler.transform(sub[SENSORS]).astype(np.float32)
        for i in range(WINDOW-1, len(a)):
            xs.append(a[i-WINDOW+1:i+1])
            keys.append((machine, int(sub.cycle.iloc[i])))
    return np.asarray(xs), keys
