"""Convert downloaded SoundCoop HMD files into 15-minute background windows per external station."""
import glob
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.hmd import hmd_file_to_minutes  # noqa: E402

station_of = {Path(l.strip()).name: l.split("/")[1] for l in open(Path(__file__).resolve().parents[1] / "data/ext_hmd/files.txt") if l.strip()}
out = {}
for f in sorted(glob.glob(str(Path(__file__).resolve().parents[1] / "data/ext_hmd/*.nc"))):
    if f.endswith("probe.nc"):
        continue
    name = Path(f).name
    st = station_of.get(name)
    if st is None:
        continue
    t, db = hmd_file_to_minutes(f)
    for s in range(0, len(db) - 14, 15):                       # non-overlapping windows
        w = db[s : s + 15]
        if np.isfinite(w).all(axis=1).sum() >= 10:
            out.setdefault(st, []).append(w)
for st, ws in out.items():
    np.save(Path(__file__).resolve().parents[1] / f"data/cache_ext/ext_{st}_win.npy", np.stack(ws).astype(np.float32))
    print(st, len(ws), "ventanas | mediana dB por banda (cada 6):", np.round(np.nanmedian(np.stack(ws), axis=(0, 1))[::6], 1))
