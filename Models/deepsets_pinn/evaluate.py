"""Evaluación de un `DeepSetsPINN` ya entrenado.

Sin `--indices`, evalúa el holdout completo — reconstruido con `data.make_split` sobre
el mismo `.h5` (seed fija, ver `data.py`), así que da el mismo conjunto que usó
`train.py` al final del entrenamiento, sin necesidad de guardar los índices aparte.

"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import data, metrics
from .model import DeepSetsPINN


# --------------------------------------------------------------------------- #
# Cargar un checkpoint ya entrenado
# --------------------------------------------------------------------------- #
def load_trained(ckpt_path, stats_path):
    """`(ckpt_path, stats_path) -> DeepSetsPINN` en modo eval.

    El bundle para compartir el modelo final con otra persona es exactamente estos
    dos archivos — ambos ya quedan en `logs/<run_tag>/` al entrenar
    (`<run_tag>.ckpt`/`last.ckpt` + `stats.npz`).
    """
    stats = dict(np.load(stats_path))
    model = DeepSetsPINN.load_from_checkpoint(str(ckpt_path), stats=stats)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Métricas sobre un conjunto de índices
# --------------------------------------------------------------------------- #
def run_eval(model, h5_path, indices, names=None):
    """Corre `predict_field_mT` + `metrics.run_metrics` sobre `indices` del `.h5`.

    Sin `roi_mask` por default. `names=None` corre RMSE +
    ppm siempre, y además el diagnóstico de física por diferencias finitas si el `.h5`
    trae una grilla regular (`grid_shape`/`step_mm` disponibles).
    """
    meta = data.load_metadata(h5_path)
    sensors, B_true = data.load_samples(h5_path, indices)
    B_pred = model.predict_field_mT(sensors, meta["R_grid"]).cpu().numpy()

    grid_shape = (meta["Nx"], meta["Ny"], meta["Nz"])
    has_grid = all(v is not None for v in grid_shape) and meta["step_mm"] is not None
    if names is None:
        names = ["rmse_mt", "ppm_mae"] + (["div_fd_mean", "curl_fd_mean"] if has_grid else [])

    return metrics.run_metrics(B_true, B_pred, meta["R_grid"], roi_mask=None,
                                grid_shape=grid_shape if has_grid else None,
                                step_mm=meta["step_mm"] if has_grid else None, names=names)


# --------------------------------------------------------------------------- #
# Muestras fijas de comparación — train visto vs. holdout nunca visto
# --------------------------------------------------------------------------- #
def dump_fixed_samples(model, h5_path, split, out_path):
    """Guarda predicción para `split["train"][0]` y `split["holdout"][0]` en
    `<run_tag>_pred.npz` — las mismas dos muestras para cualquier modelo entrenado
    contra el mismo `.h5` (split determinístico, ver `data.make_split`), así que dos
    modelos son directamente comparables en `analisis.ipynb` sin coordinación manual.
    """
    meta = data.load_metadata(h5_path)
    R_grid = meta["R_grid"]
    out = {"R_grid": R_grid}

    if len(split["train"]) > 0:
        idx = int(split["train"][0])
        sensors, _, B_true = data.load_full_grid_for_sample(h5_path, idx)
        B_pred = model.predict_field_mT(sensors, R_grid).cpu().numpy()[0]
        out.update(train_seen_idx=idx, train_seen_true=B_true.numpy(), train_seen_pred=B_pred)

    if len(split["holdout"]) > 0:
        idx = int(split["holdout"][0])
        sensors, _, B_true = data.load_full_grid_for_sample(h5_path, idx)
        B_pred = model.predict_field_mT(sensors, R_grid).cpu().numpy()[0]
        out.update(holdout_idx=idx, holdout_true=B_true.numpy(), holdout_pred=B_pred)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    return Path(out_path)


# --------------------------------------------------------------------------- #
# Plots.
# --------------------------------------------------------------------------- #
def plot_comet_metric(run_tag_or_key, metric_names, *, workspace=None, project_name=None,
                       figsize=(8, 4)):
    """Serie de tiempo de una o más métricas de Comet para un experimento, por
    `run_tag` (se deriva `experiment_key = sha1(run_tag)`, igual que `train.py`) o
    directamente por `experiment_key`. Devuelve una `Figure`."""
    import comet_ml
    import matplotlib.pyplot as plt

    # Mismo truncado que `train.py`: experiment_key = sha1(run_tag)[:32] (Comet exige
    # experiment_key de a lo sumo 32 caracteres hex).
    is_key = len(run_tag_or_key) == 32 and all(c in "0123456789abcdef" for c in run_tag_or_key)
    key = run_tag_or_key if is_key else hashlib.sha1(run_tag_or_key.encode()).hexdigest()[:32]

    api = comet_ml.API()
    exp = api.get_experiment_by_key(key)
    if exp is None:
        raise ValueError(f"No se encontró un experimento de Comet con key {key} "
                          f"(run_tag={run_tag_or_key!r})")

    fig, ax = plt.subplots(figsize=figsize)
    for name in metric_names:
        pts = exp.get_metrics(name)
        if not pts:
            continue
        pts = sorted(pts, key=lambda p: p["step"] or 0)
        steps = [p["step"] for p in pts]
        vals = [float(p["metricValue"]) for p in pts]
        ax.plot(steps, vals, marker="o", ms=3, label=name)
    ax.set_xlabel("step")
    ax.set_title(f"Comet — {run_tag_or_key}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_field_comparison(B_true, B_pred, R_grid, *, grid_shape, component="By",
                           axis="z", idx=None, figsize=(13, 4)):
    """Campo real / predicho / error absoluto lado a lado, en un slice 2D de una
    muestra: `B_true`/`B_pred` `(J,3)` mT, `R_grid` `(J,3)` mm, `grid_shape=(Nx,Ny,Nz)`
    (grilla regular x-outer/z-inner, ver `Simulador/README.md`). Devuelve una `Figure`.
    """
    import matplotlib.pyplot as plt

    comp_idx = {"Bx": 0, "By": 1, "Bz": 2}.get(component)
    axis_names = ["x", "y", "z"]
    dim = axis_names.index(axis)
    nx, ny, nz = grid_shape

    def comp_of(B):
        vals = np.linalg.norm(B, axis=-1) if comp_idx is None else np.asarray(B)[:, comp_idx]
        return vals.reshape(nx, ny, nz)

    true_full, pred_full = comp_of(B_true), comp_of(B_pred)
    n_along = true_full.shape[dim]
    if idx is None:
        idx = n_along // 2
    sl = [slice(None)] * 3
    sl[dim] = idx
    sl = tuple(sl)
    true_2d, pred_2d = true_full[sl].T, pred_full[sl].T
    err_2d = np.abs(true_2d - pred_2d)

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    panels = [(true_2d, "real", "viridis"), (pred_2d, "predicho", "viridis"),
              (err_2d, "|error|", "magma")]
    for ax, (img, title, cmap) in zip(axes, panels):
        pcm = ax.imshow(img, origin="lower", cmap=cmap, aspect="equal")
        fig.colorbar(pcm, ax=ax, label=f"{component} [mT]")
        ax.set_title(title)
    fig.suptitle(f"{component} — slice {axis}[{idx}]")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# CLI standalone
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--stats", required=True)
    p.add_argument("--h5", required=True)
    p.add_argument("--indices", type=int, nargs="*", default=None,
                    help="default: holdout completo (split determinístico, seed=42)")
    return p


def main():
    args = build_parser().parse_args()
    model = load_trained(args.ckpt, args.stats)

    if args.indices:
        idx = np.asarray(args.indices, dtype=np.int64)
        label = "índices dados"
    else:
        meta = data.load_metadata(args.h5)
        idx = data.make_split(meta["N"])["holdout"]
        label = "holdout"

    m = run_eval(model, args.h5, idx)
    print(f"=== métricas ({label}, n={len(idx)}) ===")
    metrics.print_metrics(m)


if __name__ == "__main__":
    main()
