"""Equal-weight average of already built submissions (no training, Test.csv is not read).

Members are fixed by rule, not by public score: every three-seed model submitted with the same global scale.
Usage: ensemble.py OUT_NAME MEMBER [MEMBER ...]   (names without .csv, inside submissions/)
Prints the ambiguity term: MSE(average) = mean member MSE - mean squared distance of members to the average.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SUB = Path(__file__).resolve().parents[1] / "submissions"
COLS = ["share_added_vessel", "score_added_vessel"]
out, members = sys.argv[1], sys.argv[2:]
assert len(members) >= 2 and len(set(members)) == len(members)

frames = [pd.read_csv(SUB / f"{m}.csv") for m in members]
ids = frames[0]["ID"]
for m, f in zip(members, frames):
    assert list(f.columns) == ["ID"] + COLS, m
    assert f["ID"].equals(ids), f"{m}: IDs or order differ"
    assert f[COLS].notna().all().all() and f[COLS].apply(lambda c: c.between(0, 1).all()).all(), m

stack = np.stack([f[COLS].to_numpy() for f in frames])          # members x rows x 2
mean = stack.mean(axis=0)
sub = pd.DataFrame({"ID": ids, COLS[0]: mean[:, 0], COLS[1]: mean[:, 1]})
sub.to_csv(SUB / f"{out}.csv", index=False)
ambiguity = float(((stack[:, :, 0] - mean[:, 0]) ** 2).mean())
(SUB / f"{out}.json").write_text(json.dumps({"members": members, "weights": "equal", "ambiguity_mse": ambiguity}, indent=1))
print(f"{out}: {len(sub)} filas, {len(members)} miembros, ambigüedad {ambiguity:.5f}, "
      f"rango share {sub[COLS[0]].min():.4f} a {sub[COLS[0]].max():.4f}")
