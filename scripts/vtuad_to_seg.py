"""Convert VTUAD strict-interval WAV clips to 2 s segment band power (one array per clip).

Same maths as the challenge reference conversion before the per-minute average (zvn.tol.segment_band_power).
Keys match registry paths ("vessel/<n>.wav"). Reads members straight from the zip.

Usage:
    python scripts/vtuad_to_seg.py data/vtuad_wav/vtuad_strict_wav_vessel.zip data/vtuad/seg_vessel.npz
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.tol import segment_band_power  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vtuad_to_tol import wav_to_float  # noqa: E402

out = {}
with zipfile.ZipFile(sys.argv[1]) as zf:
    members = sorted(m for m in zf.namelist() if m.lower().endswith(".wav"))
    for i, name in enumerate(members):
        fs, data = wavfile.read(io.BytesIO(zf.read(name)))
        x = wav_to_float(data)
        if x.size < 2 * fs:
            continue
        out["/".join(name.split("/")[-2:])] = segment_band_power(x, fs).astype(np.float32)
        if i % 50 == 0:
            print(f"{i + 1}/{len(members)} {name}", flush=True)
np.savez(sys.argv[2], **out)
print(f"wrote {sys.argv[2]}: {len(out)} clips")
