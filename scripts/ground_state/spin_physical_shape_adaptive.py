"""Screen even-even-neighbor deformation variants in the adaptive spin kernel."""
import numpy as np

from spin_error_coverage import read
from spin_physical_screen import key, numeric

FIELDS = ("deformation_removed", "deformation_added", "deformation_mean")


def measurements(rows):
    ground = {key(r): r for r in read("master_ground_state")}
    raw = []
    for row in rows:
        z, n = key(row)
        if row["category"] == "EO":  # odd neutron: even-even neighbors at N +/- 1
            removed, added = ground.get((z, n - 1), {}), ground.get((z, n + 1), {})
        else:  # odd proton: even-even neighbors at Z +/- 1
            removed, added = ground.get((z - 1, n), {}), ground.get((z + 1, n), {})
        values = []
        for neighbor in (removed, added):
            value = numeric(neighbor, "quadrupoleDeformation")
            uncertainty = numeric(neighbor, "quadrupoleDeformation_uncertainty")
            values.append(value if np.isfinite(value) and np.isfinite(uncertainty) else np.nan)
        available = [v for v in values if np.isfinite(v)]
        mean = float(np.mean(available)) if available else np.nan
        raw.append((values[0], values[1], mean))
    return np.asarray(raw, dtype=float)


def scales(raw, fit):
    columns = raw[fit].T
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.
                    for c in columns])
    iqr = np.array([np.diff(np.percentile(c[np.isfinite(c)], [25, 75]))[0]
                    if np.isfinite(c).any() else 1. for c in columns])
    return np.clip((raw - med) / np.where(iqr > 0, iqr, 1.), -8, 8)


if __name__ == "__main__":
    raise SystemExit("Run spin_physical_shape_screen.py")
