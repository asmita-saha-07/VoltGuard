from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

BASE = Path(__file__).resolve().parent.parent 
DATA = BASE / "data" / "raw"
rows = []
for name in ["B0005", "B0006", "B0007", "B0018"]:
    m = loadmat(DATA / f"{name}.mat", simplify_cells=True)
    ops = m[name]["cycle"]

    n = 0
    for op in ops:
        if op["type"] != "discharge":
            continue
        n += 1
        d = op["data"]
        rows.append({
            "battery_id": name,
            "cycle": n,
            "capacity": float(np.atleast_1d(d["Capacity"])[0]),
            "discharge_time": float(d["Time"][-1]),
            "v_mean": float(np.mean(d["Voltage_measured"])),
            "v_min": float(np.min(d["Voltage_measured"])),
            "temp_mean": float(np.mean(d["Temperature_measured"])),
            "temp_max": float(np.max(d["Temperature_measured"])),
            "ambient_temp": op["ambient_temperature"],
        })

df = pd.DataFrame(rows)

out_dir = BASE / "data" / "cleaned"
out_dir.mkdir(parents=True, exist_ok=True) 
out = out_dir / "cleaned.csv"
df.to_csv(out, index=False)
