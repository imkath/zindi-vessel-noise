"""M3: small temporal CNN over the 15 minutes, bands as channels, hurdle-style output.

Input encoding is relative to each window (absolute calibration differs between recorders):
level minus the window's median broadband level, level minus the band's own window median,
and an observed-minute mask. Missing minutes are zero-filled and flagged by the mask.
"""
import numpy as np
import torch
from torch import nn

from zvn.fastnan import nanmedian_ax1


def encode(X):
    obs = np.isfinite(X).all(axis=2)
    L = 10 ** (X / 10)
    E = np.where(obs, np.nansum(np.where(np.isfinite(L), L, 0), 2), np.nan)
    ref = nanmedian_ax1(10 * np.log10(np.maximum(E, 1e-30))[..., None])   # (n, 1); guard log(0)
    rel = X - ref[:, :, None]
    rel_b = X - nanmedian_ax1(X)[:, None, :]
    rel = np.where(obs[..., None], rel, 0.0) / 10.0
    rel_b = np.where(obs[..., None], rel_b, 0.0) / 10.0
    Z = np.concatenate([rel, rel_b, obs[..., None].astype(float)], axis=2)  # (n, 15, 51)
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).transpose(0, 2, 1).astype(np.float32)  # (n, 51, 15)


class TemporalCNN(nn.Module):
    def __init__(self, c_in=51, h=96):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, h, 3, padding=1), nn.GELU(), nn.BatchNorm1d(h),
            nn.Conv1d(h, h, 3, padding=2, dilation=2), nn.GELU(), nn.BatchNorm1d(h),
            nn.Conv1d(h, h, 3, padding=4, dilation=4), nn.GELU(), nn.BatchNorm1d(h),
        )
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 2))

    def forward(self, z):
        mask = z[:, -1:, :]
        f = self.body(z)
        mean = (f * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        mx = (f + (mask - 1) * 1e4).amax(-1)
        o = self.head(torch.cat([mean, mx], 1))
        p_pos = torch.sigmoid(o[:, 0]); share_pos = torch.sigmoid(o[:, 1])
        return p_pos, share_pos


def train_cnn(Z, Y, epochs=8, bs=512, lr=2e-3, seed=0, device=None):
    """CPU by default: deterministic across machines (MPS is seeded but not guaranteed bit-exact)."""
    import os
    torch.manual_seed(seed); np.random.seed(seed)
    device = device or os.environ.get("ZVN_DEVICE", "cpu")
    if device == "cpu":
        torch.use_deterministic_algorithms(True)
    m = TemporalCNN(Z.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (len(Y) // bs + 1))
    Zt = torch.from_numpy(Z); Yt = torch.from_numpy(Y.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(len(Yt), generator=g).split(bs):
            z, y = Zt[idx].to(device), Yt[idx].to(device)
            p, s = m(z)
            pos = (y > 0).float()
            loss = ((p * s - y) ** 2).mean() + 0.3 * nn.functional.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), pos)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m.eval()


@torch.no_grad()
def predict_cnn(m, Z, bs=4096):
    device = next(m.parameters()).device
    out_s, out_p = [], []
    for i in range(0, len(Z), bs):
        p, s = m(torch.from_numpy(Z[i : i + bs]).to(device))
        out_s.append((p * s).cpu().numpy()); out_p.append(p.cpu().numpy())
    return np.concatenate(out_s), np.concatenate(out_p)
