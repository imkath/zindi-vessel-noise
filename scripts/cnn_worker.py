"""Train the temporal CNN in its own process (torch and LightGBM OpenMP runtimes clash in one process).

Usage: python scripts/cnn_worker.py <in.npz> <out.npz> [epochs] [seed]
in.npz: Xtr, Ytr and any number of eval arrays named E_<key>. out.npz: P_<key> (share) and Q_<key> (P(y>0)).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.cnn import encode, predict_cnn, train_cnn  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 10
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
d = np.load(src)
m = train_cnn(encode(d["Xtr"]), d["Ytr"], epochs=epochs, seed=seed)
out = {}
for k in d.files:
    if k.startswith("E_"):
        s, p = predict_cnn(m, encode(d[k])); out["P_" + k[2:]] = s; out["Q_" + k[2:]] = p
np.savez(dst, **out)
if len(sys.argv) > 5:
    import torch
    torch.save(m.state_dict(), sys.argv[5])
print("cnn worker done", flush=True)
