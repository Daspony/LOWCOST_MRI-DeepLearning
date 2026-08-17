"""Datos:

Split y stats NO vienen de un `.npz` congelado: `make_split` es una
función pura de `(N, seed, val_frac, holdout_frac)`, así que el mismo `.h5` con el
mismo `seed` (default fijo, 42) siempre da el
mismo split, sin importar cuántas veces se corra o en qué arquitectura — `compute_stats` sí
cachea a un `.npz` local (evita releer/recalcular sobre datasets grandes en cada run),
pero es un cache, no una fuente de verdad.
"""
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


# --------------------------------------------------------------------------- #
# Metadata — se infiere del .h5
# --------------------------------------------------------------------------- #
def load_metadata(h5_path):
    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        N = int(f["geometria/grid/B"].shape[0])
        J = int(f["geometria/grid/B"].shape[1])
        I = int(f["geometria/sens/B"].shape[1])
        R_grid = f["geometria/grid/R"][:].astype(np.float32)      # (J,3) mm
        sens_xyz = f["geometria/sens/R"][:].astype(np.float32)    # (I,3) mm
        grid_meta = {}
        if "meta" in f["geometria/grid"]:
            for k in ("x", "y", "z"):
                if k in f["geometria/grid/meta"]:
                    grid_meta[k] = f[f"geometria/grid/meta/{k}"][:].astype(np.float32)
        attrs = dict(f.attrs)

    Nx = Ny = Nz = step_mm = None
    if all(k in grid_meta for k in ("x", "y", "z")):
        Nx, Ny, Nz = len(grid_meta["x"]), len(grid_meta["y"]), len(grid_meta["z"])
        assert J == Nx * Ny * Nz, f"J={J} no coincide con {Nx}*{Ny}*{Nz}={Nx*Ny*Nz}"
        step_mm = float(grid_meta["x"][1] - grid_meta["x"][0]) if Nx > 1 else None

    return {"h5_path": str(h5_path), "N": N, "I": I, "J": J,
            "R_grid": R_grid, "sens_xyz": sens_xyz, "grid_meta": grid_meta,
            "Nx": Nx, "Ny": Ny, "Nz": Nz, "step_mm": step_mm, "attrs": attrs}


# --------------------------------------------------------------------------- #
# Split 
# --------------------------------------------------------------------------- #
def make_split(N, *, seed=42, val_frac=0.15, holdout_frac=0.15):
    """Función pura de (N, seed, val_frac, holdout_frac) -> mismo split siempre.

    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    n_holdout = int(round(N * holdout_frac))
    n_val = int(round(N * val_frac))
    holdout = perm[:n_holdout]
    val = perm[n_holdout:n_holdout + n_val]
    train = perm[n_holdout + n_val:]
    return {"train": np.sort(train), "val": np.sort(val), "holdout": np.sort(holdout)}


# --------------------------------------------------------------------------- #
# Stats de normalización — calculadas SOLO del split de train
# --------------------------------------------------------------------------- #
def _read_sensors(f, idx_sorted):
    """`(n,I,3)` mT — las 3 componentes `(Bx,By,Bz)` de cada sensor, crudas."""
    return f["geometria/sens/B"][idx_sorted].astype(np.float32)


def compute_stats(h5_path, split, *, cache_path=None):
    """b_mean/b_std (target) + feat_mean/feat_std (features del encoder DeepSets).

    Cachea a `cache_path` (.npz) si se pasa y no existe todavía — evita releer/
    recalcular en cada run sobre datasets grandes.
    """
    if cache_path is not None and Path(cache_path).exists():
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    meta = load_metadata(h5_path)
    train_idx = split["train"]
    with h5py.File(h5_path, "r") as f:
        sens_train = _read_sensors(f, train_idx)                         # (n_train, I, 3)
        B_train = f["geometria/grid/B"][train_idx].astype(np.float32)    # (n_train, J, 3)

    b_mean = B_train.reshape(-1, 3).mean(axis=0).astype(np.float32)
    b_std = B_train.reshape(-1, 3).std(axis=0).astype(np.float32)
    b_std = np.where(b_std < 1e-8, 1.0, b_std).astype(np.float32)

    # Features del encoder por-sensor: [dx, dy, dz, r, Bx, By, Bz] entre cada (sensor,
    # punto de grilla). La parte geométrica (dx,dy,dz,r) es fija, no depende de las
    # muestras — se calcula una sola vez a partir de las posiciones.
    R_grid, sens_xyz = meta["R_grid"], meta["sens_xyz"]                  # (J,3),(I,3)
    diff = sens_xyz[:, None, :] - R_grid[None, :, :]                    # (I,J,3)
    r = np.linalg.norm(diff, axis=-1, keepdims=True)                    # (I,J,1)
    feat_mean = np.concatenate([diff.reshape(-1, 3).mean(0),
                                 r.reshape(-1, 1).mean(0),
                                 sens_train.reshape(-1, 3).mean(0)]).astype(np.float32)
    feat_std = np.concatenate([diff.reshape(-1, 3).std(0),
                                r.reshape(-1, 1).std(0),
                                sens_train.reshape(-1, 3).std(0)]).astype(np.float32)
    feat_std = np.where(feat_std < 1e-8, 1.0, feat_std).astype(np.float32)

    stats = dict(b_mean=b_mean, b_std=b_std, feat_mean=feat_mean, feat_std=feat_std,
                 sens_xyz=sens_xyz.astype(np.float32))
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **stats)
    return stats


# --------------------------------------------------------------------------- #
# Dataset pointwise
# --------------------------------------------------------------------------- #
class PointSampleDataset(Dataset):
    """Yields `(sensors (BK,I,3), query_xyz (BK,3) mm crudo, target_n (BK,3) normalizado)`.

    `query_xyz` queda crudo (mm) para que la física por autograd derive sobre
    coordenadas físicas. Cada `__getitem__` arma un batch de `batch_size` muestras ×
    `points_per_sample` puntos elegidos al azar de la grilla — puntos y muestras
    distintos en cada llamada (el `Generator` interno tiene su propio seed).
    """

    def __init__(self, h5_path, indices, *, stats, points_per_sample, batch_size=1,
                 data_device="cpu", seed=0):
        self.K = int(points_per_sample)
        self.batch_size = int(batch_size)
        self.device = torch.device(data_device)
        self._gen = torch.Generator(device=self.device).manual_seed(int(seed))

        b_mean = np.asarray(stats["b_mean"], dtype=np.float32).reshape(3)
        b_std = np.asarray(stats["b_std"], dtype=np.float32).reshape(3)
        idx = np.sort(np.asarray(indices, dtype=np.int64))
        with h5py.File(h5_path, "r") as f:
            sens = _read_sensors(f, idx)                                # (n,I,3)
            grid = f["geometria/grid/B"][idx].astype(np.float32)        # (n,J,3)
            R_grid = f["geometria/grid/R"][:].astype(np.float32)        # (J,3)

        grid = np.ascontiguousarray(grid, dtype=np.float32)
        grid -= b_mean
        grid /= b_std

        self.sensors = torch.from_numpy(sens).to(self.device)           # (n,I,3)
        self.grid_n = torch.from_numpy(grid).to(self.device)            # (n,J,3)
        self.R_grid = torch.from_numpy(R_grid).to(self.device)          # (J,3)
        self.N = self.sensors.shape[0]
        self.I = self.sensors.shape[1]
        self.J = self.R_grid.shape[0]

    def __len__(self):
        return (self.N + self.batch_size - 1) // self.batch_size

    def __getitem__(self, b):
        s = b * self.batch_size
        e = min(s + self.batch_size, self.N)
        B = e - s
        K = min(self.K, self.J)
        sample_idx = torch.arange(s, e, device=self.device)
        point_idx = torch.stack([
            torch.randperm(self.J, generator=self._gen, device=self.device)[:K]
            for _ in range(B)
        ])                                                              # (B,K)
        sensors = self.sensors[sample_idx]                              # (B,I,3)
        query = self.R_grid[point_idx]                                  # (B,K,3)
        grid_sel = self.grid_n[sample_idx]                              # (B,J,3)
        b_ar = torch.arange(B, device=self.device).unsqueeze(1).expand(B, K)
        target = grid_sel[b_ar, point_idx]                              # (B,K,3)
        sensors_rep = sensors.unsqueeze(1).expand(-1, K, -1, -1)        # (B,K,I,3)
        BK = B * K
        return (sensors_rep.reshape(BK, self.I, 3).contiguous(),
                query.reshape(BK, 3),
                target.reshape(BK, 3))


def make_loader(h5_path, indices, *, stats, shuffle, points_per_sample, batch_size=1,
                 data_device="cpu", seed=0):
    ds = PointSampleDataset(h5_path, indices, stats=stats, points_per_sample=points_per_sample,
                             batch_size=batch_size, data_device=data_device, seed=seed)
    gen = torch.Generator(device=torch.empty(0).device) if shuffle else None
    return DataLoader(ds, batch_size=None, shuffle=shuffle, generator=gen)


def load_full_grid_for_sample(h5_path, sample_idx):
    """`(sensors (I,3), R_grid (J,3), B_true (J,3))` crudos, para evaluación/plots."""
    i = int(sample_idx)
    with h5py.File(h5_path, "r") as f:
        sensors = _read_sensors(f, np.array([i]))[0]                    # (I,3)
        R_grid = f["geometria/grid/R"][:].astype(np.float32)
        B_true = f["geometria/grid/B"][i].astype(np.float32)
    return torch.from_numpy(sensors), torch.from_numpy(R_grid), torch.from_numpy(B_true)


def load_samples(h5_path, idx):
    """`(sensors (n,I,3), B_true (n,J,3))` crudos para un array de índices — usado por
    `evaluate.py` para evaluar el holdout completo de una sola vez."""
    idx = np.asarray(idx, dtype=np.int64)
    with h5py.File(h5_path, "r") as f:
        sensors = _read_sensors(f, idx)                                 # (n,I,3)
        B_true = f["geometria/grid/B"][idx].astype(np.float32)          # (n,J,3)
    return sensors, B_true
