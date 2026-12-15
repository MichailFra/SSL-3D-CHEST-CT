import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def fake_processed(tmp_path):
    """A tiny folder shaped like the output of prepare_data.py (random patches)."""
    rng = np.random.default_rng(0)
    (tmp_path / "patients").mkdir()
    patients, nodules = [], []
    for i, split in enumerate(["train"] * 6 + ["val"] * 2 + ["test"] * 2):
        pid = f"LIDC-IDRI-{i:04d}"
        n_nod = 4
        np.savez_compressed(
            tmp_path / "patients" / f"{pid}.npz",
            nodules=rng.integers(0, 255, (n_nod, 64, 64, 64), dtype=np.uint8),
            crops=rng.integers(0, 255, (4, 64, 64, 64), dtype=np.uint8),
            nodule_meta=np.array([{}] * n_nod, dtype=object),
        )
        patients.append({"patient_id": pid, "n_nodules": n_nod, "n_crops": 4, "split": split})
        nodules += [{"patient_id": pid, "index": k, "label": k % 2, "split": split} for k in range(n_nod)]
    pd.DataFrame(patients).to_csv(tmp_path / "patients.csv", index=False)
    pd.DataFrame(nodules).to_csv(tmp_path / "nodules.csv", index=False)
    return tmp_path
