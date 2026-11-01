"""Convert VTUAD strict-interval WAV clips to minute-level deci-decade band power.

Reads WAV members straight from the zip (no extraction), applies the challenge
reference conversion and writes one long table: one row per clip-minute.

Usage:
    python scripts/vtuad_to_tol.py data/vtuad/vtuad_strict_wav_vessel.zip data/vtuad/tol_vessel.parquet
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zvn.tol import BAND_NAMES, minute_band_power  # noqa: E402


def wav_to_float(data):
    if data.ndim > 1:
        data = data[:, 0]
    if np.issubdtype(data.dtype, np.integer):
        return data.astype(np.float64) / np.iinfo(data.dtype).max
    return data.astype(np.float64)


def convert(zip_path, out_path):
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(m for m in zf.namelist() if m.lower().endswith(".wav"))
        for i, name in enumerate(members):
            fs, data = wavfile.read(io.BytesIO(zf.read(name)))
            x = wav_to_float(data)
            n_min = x.size // (60 * fs)
            if n_min == 0:
                print(f"skip {name}: shorter than one minute", flush=True)
                continue
            power = minute_band_power(x, fs)
            for m in range(power.shape[0]):
                rows.append({"member": name, "minute": m, "sample_rate": fs,
                             "clip_seconds": x.size / fs,
                             **dict(zip(BAND_NAMES, power[m]))})
            if i % 50 == 0:
                print(f"{i + 1}/{len(members)} {name}", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print(f"wrote {out_path}: {df['member'].nunique()} clips, {len(df)} clip-minutes")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
