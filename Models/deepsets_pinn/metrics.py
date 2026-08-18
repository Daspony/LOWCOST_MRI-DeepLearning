"""Métricas — registro simple y editable, no un panel cerrado.


## Cómo agregar una métrica nueva

Cualquier función `fn(B_true, B_pred, R_grid, roi_mask=None, **ctx) -> float`, más una
línea `register("nombre")(fn)` (o el decorador `@register("nombre")` si se define aquí
mismo). `run_metrics(...)` la corre junto con las demás y listo — no hace falta tocar
nada más.

`ctx` lleva `grid_shape`/`step_mm` (para las métricas que necesitan reconstruir el
volumen 3D, como el diagnóstico de física) — las métricas que no los necesitan
simplemente los ignoran vía `**_`.
"""
import numpy as np

REGISTRY = {}


def register(name):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


def run_metrics(B_true, B_pred, R_grid, *, roi_mask=None, grid_shape=None, step_mm=None,
                 names=None):
    """Corre todas las métricas del registro (o solo `names`) y devuelve `{nombre: valor}`.

    `B_true`/`B_pred`: `(N, J, 3)` mT. `roi_mask`: `(J,)` bool opcional — si se pasa,
    cada métrica decide si la usa (todas las de aquí sí).
    """
    names = names or list(REGISTRY)
    ctx = dict(grid_shape=grid_shape, step_mm=step_mm)
    out = {}
    for name in names:
        out[name] = REGISTRY[name](B_true, B_pred, R_grid, roi_mask=roi_mask, **ctx)
    return out


def print_metrics(metrics):
    width = max(len(k) for k in metrics) + 2
    for k, v in metrics.items():
        print(f"  {k:<{width}} {v:,.4f}")


# --------------------------------------------------------------------------- #
# Máscaras de ROI — cilíndrica y esférica, ninguna es el default: quien arma el
# análisis (`analisis.ipynb`) elige cuál pasar (o ninguna) a `run_metrics(...)`.
# --------------------------------------------------------------------------- #
def roi_mask_cyl(R_grid, *, r_mm, z_mm):
    """`(J,)` bool del cilindro `r_xy <= r_mm` y `|z| <= z_mm` (bore a lo largo de Z)."""
    R = np.asarray(R_grid, dtype=np.float64)
    r_xy = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
    return (r_xy <= r_mm) & (np.abs(R[:, 2]) <= z_mm)


def roi_mask_sphere(R_grid, *, r_mm):
    """`(J,)` bool de la esfera `|R| <= r_mm` centrada en el isocentro."""
    R = np.asarray(R_grid, dtype=np.float64)
    return np.linalg.norm(R, axis=-1) <= r_mm


# --------------------------------------------------------------------------- #
# Métricas básicas
# --------------------------------------------------------------------------- #
@register("rmse_mt")
def rmse_mt(B_true, B_pred, R_grid, roi_mask=None, **_):
    """RMSE en mT sobre las 3 componentes (y la ROI, si se pasa máscara). `B_true`/
    `B_pred` aceptan tanto `(N,J,3)` (varias muestras) como `(J,3)` (una sola, ver
    `evaluate.dump_fixed_samples`) — `roi_mask` siempre indexa el eje de puntos
    (penúltimo), no el primero."""
    if roi_mask is not None:
        B_true, B_pred = B_true[..., roi_mask, :], B_pred[..., roi_mask, :]
    return float(np.sqrt(np.mean((np.asarray(B_true) - np.asarray(B_pred)) ** 2)))


def _ppm(By):
    """`(max-min)/mean * 1e6` de `|By|`, por muestra. `By`: `(N, n)` -> `(N,)`."""
    By = np.abs(By)
    return (By.max(axis=-1) - By.min(axis=-1)) / By.mean(axis=-1) * 1e6


@register("ppm_mae")
def ppm_mae(B_true, B_pred, R_grid, roi_mask=None, **_):
    """Error absoluto medio del ppm de inhomogeneidad de |By| (pred vs true), por
    muestra. Ojo: sin `roi_mask` (o con una grilla que se sale de la ROI física, ver
    el caso `-200:200` documentado en el README) esto se satura con puntos cerca de
    los imanes o casi-cero lejos del centro y deja de ser informativo."""
    By_true = B_true[..., 1] if roi_mask is None else B_true[..., roi_mask, 1]
    By_pred = B_pred[..., 1] if roi_mask is None else B_pred[..., roi_mask, 1]
    return float(np.mean(np.abs(_ppm(By_true) - _ppm(By_pred))))


# --------------------------------------------------------------------------- #
# Diagnóstico de física por diferencias finitas (adaptado de
# python/final/physics_fd.py) — mismo cálculo para ground truth y predicción, para
# que la métrica sea "pred vs true", no "pred vs 0" (un campo real, ya discretizado,
# no es exactamente libre de divergencia).
# --------------------------------------------------------------------------- #
def reshape_to_grid(B, grid_shape):
    """`(N, J, 3) -> (N, Nx, Ny, Nz, 3)`. Acepta también `(J, 3)`."""
    B = np.asarray(B)
    nx, ny, nz = grid_shape
    if B.ndim == 2:
        B = B[None]
    N = B.shape[0]
    if B.shape[1] != nx * ny * nz:
        raise ValueError(f"J={B.shape[1]} no coincide con {nx}*{ny}*{nz}={nx*ny*nz}")
    return B.reshape(N, nx, ny, nz, 3)


def div_curl_fd(B, *, grid_shape, step_mm):
    """`(N,J,3)` mT -> `(div (N,J), curl (N,J,3))` en T/m. Requiere grilla regular con
    el aplanado x-outer/z-inner (`geom_grilla_xyz`: `for xi in x, yi in y, zi in z`)."""
    vol = reshape_to_grid(B, grid_shape).astype(np.float64)   # (N,Nx,Ny,Nz,3)
    N = vol.shape[0]
    h = float(step_mm)
    dBx_dx = np.gradient(vol[..., 0], h, axis=1)
    dBx_dy = np.gradient(vol[..., 0], h, axis=2)
    dBx_dz = np.gradient(vol[..., 0], h, axis=3)
    dBy_dx = np.gradient(vol[..., 1], h, axis=1)
    dBy_dy = np.gradient(vol[..., 1], h, axis=2)
    dBy_dz = np.gradient(vol[..., 1], h, axis=3)
    dBz_dx = np.gradient(vol[..., 2], h, axis=1)
    dBz_dy = np.gradient(vol[..., 2], h, axis=2)
    dBz_dz = np.gradient(vol[..., 2], h, axis=3)

    div = dBx_dx + dBy_dy + dBz_dz
    curl_x = dBz_dy - dBy_dz
    curl_y = dBx_dz - dBz_dx
    curl_z = dBy_dx - dBx_dy

    div = div.reshape(N, -1)
    curl = np.stack([curl_x, curl_y, curl_z], axis=-1).reshape(N, -1, 3)
    return div, curl


@register("div_fd_mean")
def div_fd_mean(B_true, B_pred, R_grid, roi_mask=None, grid_shape=None, step_mm=None, **_):
    """`mean(|div B_pred|)` en T/m, por diferencias finitas. Necesita `grid_shape`/
    `step_mm` (grilla regular) — se los pasa `run_metrics` si se los diste."""
    if grid_shape is None or step_mm is None:
        raise ValueError("div_fd_mean necesita grid_shape/step_mm — pasalos a run_metrics(...)")
    div_pred, _ = div_curl_fd(B_pred, grid_shape=grid_shape, step_mm=step_mm)
    if roi_mask is not None:
        div_pred = div_pred[:, roi_mask]
    return float(np.mean(np.abs(div_pred)))


@register("curl_fd_mean")
def curl_fd_mean(B_true, B_pred, R_grid, roi_mask=None, grid_shape=None, step_mm=None, **_):
    """`mean(|curl B_pred|)` en T/m, por diferencias finitas."""
    if grid_shape is None or step_mm is None:
        raise ValueError("curl_fd_mean necesita grid_shape/step_mm — pasalos a run_metrics(...)")
    _, curl_pred = div_curl_fd(B_pred, grid_shape=grid_shape, step_mm=step_mm)
    curl_mag = np.linalg.norm(curl_pred, axis=-1)
    if roi_mask is not None:
        curl_mag = curl_mag[:, roi_mask]
    return float(np.mean(curl_mag))
