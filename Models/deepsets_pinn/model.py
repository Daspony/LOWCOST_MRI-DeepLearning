"""DeepSets + física (∇·B=0, ∇×B=0) — arquitectura de referencia.


## Arquitectura (DeepSets)

Por cada punto de consulta `query_xyz`, se arma una feature de 7 valores por sensor
`[dx, dy, dz, r, Bx, By, Bz]` (posición relativa sensor→punto + las 3 componentes de
ese sensor). Un encoder `phi` (MLP) mapea cada sensor a un embedding; el **promedio**
sobre los I sensores agrega esos embeddings en un solo vector — el promedio es
invariante a permutación, así que el modelo no depende del orden en que vienen los
sensores. Un decoder `rho` (MLP) mapea ese vector agregado a `(Bx, By, Bz)` normalizado.

## Física vía autograd

`∇·B = 0` y `∇×B = 0` (ecuaciones de Maxwell en una región sin corrientes) se imponen
como término de regularización: se deriva la salida del modelo respecto a `query_xyz`
con `torch.autograd.grad` y se penaliza la divergencia/rotacional resultante. El modelo
predice `B_norm = (B - b_mean) / b_std`, así que la derivada física correcta es
`∂B_real/∂x = b_std · ∂B_norm/∂x` — el factor `b_std[i]` por componente importa porque
las 3 componentes tienen escalas muy distintas en este Halbach (By ≫ Bx, Bz).

## Loss = suma pesada simple

`python/final/models/m5_deepsets_pinn.py` balancea el gradiente de la loss de datos vs.
la de física por separado (optimización manual, 4 modos). En la corrida real de
producción (`Python/notebooks/FINAL/gen_notebooks.py`, run `m5`) ese balanceo se corre
siempre en modo `"off"` — es decir, en la práctica nunca se usó, y es equivalente a la
suma pesada de siempre. Aquí se usa esa versión simple:

    loss = loss_data + lambda_div * loss_div + lambda_curl * loss_curl

con optimización automática de Lightning (un solo `backward`).
"""
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

_ACTIVATIONS = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}

# Configuración fina que no cambia entre corridas — constantes de módulo, no kwargs
# del constructor (ver `train.py` para los hiperparámetros que sí varían).
_PREDICT_CHUNK = 4096
_LR_SCHEDULER, _LR_FACTOR, _LR_PATIENCE, _LR_MIN = True, 0.5, 6, 1e-6


def mlp(sizes, activation="silu"):
    if activation not in _ACTIVATIONS:
        raise ValueError(f"activation debe ser uno de {list(_ACTIVATIONS)}; dado {activation!r}")
    Act = _ACTIVATIONS[activation]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(Act())
    return nn.Sequential(*layers)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class DeepSetsPINN(pl.LightningModule):
    def __init__(self, *, stats,
                 encoder_hidden=(64, 64), embed_dim=128, decoder_hidden=(128, 64),
                 activation="silu", lr=1e-3, weight_decay=1e-5,
                 lambda_div=1e-3, lambda_curl=1e-3):
        super().__init__()
        self.save_hyperparameters(ignore=["stats"])

        self.phi = mlp([7, *encoder_hidden, embed_dim], activation)
        self.rho = mlp([embed_dim, *decoder_hidden, 3], activation)

        def _t(a):
            return torch.as_tensor(a, dtype=torch.float32)

        self.register_buffer("b_mean", _t(stats["b_mean"]).reshape(3))
        self.register_buffer("b_std", _t(stats["b_std"]).reshape(3))
        self.register_buffer("feat_mean", _t(stats["feat_mean"]).reshape(7))
        self.register_buffer("feat_std", _t(stats["feat_std"]).reshape(7))
        self.register_buffer("sens_xyz", _t(stats["sens_xyz"]))   # (I,3)

    # ---- normalización / de-normalización ---------------------------------
    def _build_features(self, sensors, query_xyz):
        """`(M,I,3)`, `(M,3)` mm crudo -> `(M,I,7)` normalizado."""
        diff = self.sens_xyz.unsqueeze(0) - query_xyz.unsqueeze(1)     # (M,I,3)
        r = torch.linalg.norm(diff, dim=-1, keepdim=True)               # (M,I,1)
        feats = torch.cat([diff, r, sensors], dim=-1)                   # (M,I,7)
        return (feats - self.feat_mean) / self.feat_std

    def denorm_field(self, out_norm):
        return out_norm * self.b_std + self.b_mean

    # ---- forward pointwise --------------------------------------------------
    def _forward_points(self, sensors, query_xyz):
        """`(M,I,3)` crudo, `(M,3)` mm crudo -> `(M,3)` normalizado."""
        feats = self._build_features(sensors, query_xyz)                # (M,I,7)
        h = self.phi(feats).mean(dim=1)                                  # pool invariante a permutación
        return self.rho(h)                                               # (M,3) normalizado

    # ---- costura única de inferencia ----------------------------------------
    @torch.no_grad()
    def predict_field_mT(self, sensors, R_grid):
        """`sensors (N,I,3)` crudo mT, `R_grid (J,3)` mm -> `(N,J,3)` mT.

        Mismo camino que el training (`_forward_points` + de-normalización) — es la
        única función que hay que llamar para inferencia, tanto en `evaluate.py` como
        en cualquier script/notebook que evalúe el modelo después.
        """
        self.eval()
        dev = self.b_mean.device
        sensors = torch.as_tensor(sensors, dtype=torch.float32, device=dev)
        R_grid = torch.as_tensor(R_grid, dtype=torch.float32, device=dev)
        if sensors.ndim == 2:
            sensors = sensors[None]
        N, J = sensors.shape[0], R_grid.shape[0]
        out = torch.empty(N, J, 3, device=dev)
        for n in range(N):
            srow = sensors[n:n + 1]
            for s in range(0, J, _PREDICT_CHUNK):
                e = min(s + _PREDICT_CHUNK, J)
                q = R_grid[s:e]
                sens = srow.expand(e - s, -1, -1)
                out[n, s:e] = self._forward_points(sens, q)
        return self.denorm_field(out)

    # ---- física vía autograd ------------------------------------------------
    def physics_residuals(self, sensors, query_xyz):
        """`query_xyz` debe tener `requires_grad_(True)`. Devuelve div/curl en mT/mm = T/m."""
        b_norm = self._forward_points(sensors, query_xyz)               # (M,3)
        gx = torch.autograd.grad(b_norm[:, 0].sum(), query_xyz, create_graph=True)[0]
        gy = torch.autograd.grad(b_norm[:, 1].sum(), query_xyz, create_graph=True)[0]
        gz = torch.autograd.grad(b_norm[:, 2].sum(), query_xyz, create_graph=True)[0]
        s = self.b_std                                                    # (3,)
        div = s[0] * gx[:, 0] + s[1] * gy[:, 1] + s[2] * gz[:, 2]
        curl_x = s[2] * gz[:, 1] - s[1] * gy[:, 2]
        curl_y = s[0] * gx[:, 2] - s[2] * gz[:, 0]
        curl_z = s[1] * gy[:, 0] - s[0] * gx[:, 1]
        return b_norm, div, curl_x, curl_y, curl_z

    def _compute_losses(self, batch):
        """Envuelto en `enable_grad`: Lightning desactiva grad en validation_step, pero
        la física necesita autograd incluso para loguear el val_loss."""
        sensors, query, target = batch
        with torch.enable_grad():
            q = query.detach().clone().requires_grad_(True)
            b_norm, div, cx, cy, cz = self.physics_residuals(sensors, q)
            loss_data = F.mse_loss(b_norm, target)
            loss_div = (div ** 2).mean()
            loss_curl = (cx ** 2 + cy ** 2 + cz ** 2).mean()
        return loss_data, loss_div, loss_curl

    def _step(self, batch, stage):
        loss_data, loss_div, loss_curl = self._compute_losses(batch)
        loss = loss_data + self.hparams.lambda_div * loss_div + self.hparams.lambda_curl * loss_curl
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=(stage == "train"))
        self.log(f"{stage}_loss_data", loss_data, on_step=False, on_epoch=True)
        self.log(f"{stage}_loss_div", loss_div, on_step=False, on_epoch=True)
        self.log(f"{stage}_loss_curl", loss_curl, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, _):
        return self._step(batch, "train")

    def validation_step(self, batch, _):
        return self._step(batch, "val")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                 weight_decay=self.hparams.weight_decay)
        if not _LR_SCHEDULER:
            return opt
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=_LR_FACTOR, patience=_LR_PATIENCE, min_lr=_LR_MIN)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "monitor": "val_loss",
                                 "interval": "epoch", "frequency": 1}}
