"""CLI de entrenamiento — mismo comando en local, Colab (clonando el repo) o cluster
headless (SLURM):

    python -m Models.deepsets_pinn.train --h5 data/mi_dataset.h5 --run-tag prueba1 \\
        --no-progress
# smoke test: agregar --quick (pocas épocas, subset chico)

Los hiperparámetros (arquitectura, optimizador, física, split) NO son flags — son
constantes editables al tope de este archivo (bloque de abajo). La CLI solo cubre lo
que varía por invocación/entorno.

`--experiment-name` (default: `--run-tag`) es la etiqueta humana que se ve en el
dashboard de Comet; `--run-tag` es el identificador técnico (nombra `logs/<run_tag>/`,
los archivos, y deriva `experiment_key = sha1(run_tag)` para que `--resume auto`
reenganche al mismo experimento) — son cosas distintas, no confundir.

El checkpoint SIEMPRE se escribe en `Models/deepsets_pinn/logs/<run_tag>/` (junto al
código, no en una ruta externa) — en los 3 entornos, incluido Colab. `--drive-mirror-dir`
(opcional, pensado para Colab) espeja `last.ckpt`/`<run_tag>.ckpt` a una carpeta de
Drive aparte después de cada validación — local + espejo, no clonar directo en Drive
(Drive FUSE no sincroniza bien escrituras frecuentes).

Comet ML: `--comet-project`/`--comet-workspace` quedan en `None` por default — sin eso,
no se loguea a Comet en absoluto. Si se pasan, las credenciales (API key) las resuelve
el propio SDK de `comet_ml` de `~/.comet.config` o de las variables de entorno
`COMET_API_KEY`/`COMET_WORKSPACE` — no hay ningún workspace hardcodeado aquí (ver
README para cómo configurarlo en cada entorno).
"""
import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint

from . import data, evaluate, metrics
from .model import DeepSetsPINN

# --------------------------------------------------------------------------- #
# Config editable — cambiar acá
# --------------------------------------------------------------------------- #
EPOCHS, PATIENCE = 100, 15
BATCH_SIZE, POINTS_PER_SAMPLE = 32, 256
LR, WEIGHT_DECAY = 1e-3, 1e-5
ENCODER_HIDDEN, DECODER_HIDDEN, EMBED_DIM, ACTIVATION = (64, 64), (128, 64), 128, "silu"
LAMBDA_DIV, LAMBDA_CURL = 1e-3, 1e-3
SEED, VAL_FRAC, HOLDOUT_FRAC = 42, 0.15, 0.15


# --------------------------------------------------------------------------- #
# CLI — solo lo que varía por invocación/entorno
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", required=True, help="ruta al dataset .h5 (contrato v2 de Simulador)")
    p.add_argument("--run-tag", required=True, help="identificador técnico: logs/<run_tag>/, archivos, experiment_key")
    p.add_argument("--experiment-name", default=None,
                    help="etiqueta humana en Comet (default: --run-tag)")
    p.add_argument("--drive-mirror-dir", default=None,
                    help="si se pasa, espeja los .ckpt de logs/<run_tag>/ acá después de cada validación (Colab)")
    p.add_argument("--resume", default="", help="'auto' (busca last.ckpt en logs/<run_tag>/) | ruta a un .ckpt | '' (no resume)")

    p.add_argument("--comet-project", default=None)
    p.add_argument("--comet-workspace", default=None)
    p.add_argument("--accelerator", default="auto", help="'auto'|'cpu'|'gpu' — forzar cpu si la GPU es chica (la física con create_graph=True pesa)")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--quick", action="store_true", help="smoke test: pocas épocas + subset chico")
    return p


def finalize_args(args):
    if args.experiment_name is None:
        args.experiment_name = args.run_tag
    return args


def parse_args(argv=None):
    return finalize_args(build_parser().parse_args(argv))


# --------------------------------------------------------------------------- #
# Resiliencia de checkpoints en Colab — Drive FUSE no siempre sincroniza bien
# --------------------------------------------------------------------------- #
class DriveMirror(Callback):
    """Copia los `.ckpt` de `src` a `dst` después de cada validación. `try/except`
    porque un mount de Drive lento/caído no debe tirar el training — reintenta solo
    en el próximo sync."""

    def __init__(self, src, dst):
        self.src, self.dst = Path(src), Path(dst)

    def _sync(self):
        try:
            self.dst.mkdir(parents=True, exist_ok=True)
            for f in self.src.glob("*.ckpt"):
                shutil.copy2(f, self.dst / f.name)
        except OSError:
            pass

    def on_validation_end(self, trainer, pl_module):
        self._sync()


def _check_lock(ckpt_dir, run_tag):
    lock = Path(ckpt_dir) / ".lock"
    if lock.exists():
        age_h = (time.time() - lock.stat().st_mtime) / 3600
        if age_h < 6:
            print(f"[aviso] {lock} existe (hace {age_h:.1f}h) — ¿otro proceso corriendo "
                  f"'{run_tag}'?", file=sys.stderr)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(f"pid={os.getpid()} tag={run_tag} ts={time.time()}")


def _resolve_resume(mode, ckpt_dir):
    if not mode:
        return None
    if mode == "auto":
        cand = Path(ckpt_dir) / "last.ckpt"
        return str(cand) if cand.exists() else None
    return mode


def build_trainer(args, ckpt_dir):
    # UN solo ModelCheckpoint, no dos: con `save_top_k=0` en una instancia separada,
    # `save_last=True` de esa instancia nunca se dispara durante el entrenamiento — PL
    # solo lo escribe como fallback en `on_train_end` (`_save_last_checkpoint` está
    # condicionado a que `_save_topk_checkpoint` haya guardado algo en ese mismo step,
    # y con `save_top_k=0` eso no pasa nunca). Un `kill -9` a mitad de entrenamiento
    # deja `<run_tag>.ckpt` pero NO `last.ckpt`, rompiendo `--resume auto` (verificado).
    # Con un solo callback (save_top_k=1, save_last=True) sí se actualiza `last.ckpt`
    # en cada validación, porque el guardado del top-k en la MISMA instancia habilita
    # el guardado de last.ckpt ese mismo step.
    ckpt_cb = ModelCheckpoint(dirpath=ckpt_dir, filename=args.run_tag,
                               monitor="val_loss", mode="min", save_top_k=1, save_last=True)
    callbacks = [EarlyStopping(monitor="val_loss", patience=PATIENCE, mode="min"), ckpt_cb]
    if args.drive_mirror_dir:
        callbacks.append(DriveMirror(ckpt_dir, args.drive_mirror_dir))

    # CSVLogger siempre activo (metrics.csv en ckpt_dir) — no depende de tener Comet
    # configurado; el notebook grafica la loss desde acá. CometLogger se suma además
    # si se pasó --comet-project.
    from pytorch_lightning.loggers import CSVLogger
    loggers = [CSVLogger(save_dir=str(ckpt_dir), name="", version="")]
    if args.comet_project:
        from pytorch_lightning.loggers import CometLogger
        experiment_key = hashlib.sha1(args.run_tag.encode()).hexdigest()[:32]
        comet_logger = CometLogger(project_name=args.comet_project, workspace=args.comet_workspace,
                                    experiment_key=experiment_key)
        comet_logger.experiment.set_name(args.experiment_name)
        loggers.append(comet_logger)

    torch.set_float32_matmul_precision("high")
    trainer = pl.Trainer(max_epochs=(3 if args.quick else EPOCHS), accelerator=args.accelerator,
                          devices="auto", callbacks=callbacks, logger=loggers,
                          enable_progress_bar=not args.no_progress, log_every_n_steps=10)
    return trainer, ckpt_cb


# --------------------------------------------------------------------------- #
# Loop principal
# --------------------------------------------------------------------------- #
def train_once(args):
    ckpt_dir = Path(__file__).parent / "logs" / args.run_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _check_lock(ckpt_dir, args.run_tag)

    meta = data.load_metadata(args.h5)
    split = data.make_split(meta["N"], seed=SEED, val_frac=VAL_FRAC, holdout_frac=HOLDOUT_FRAC)
    if args.quick:
        split = {"train": split["train"][:256], "val": split["val"][:64],
                 "holdout": split["holdout"][:64]}

    stats = data.compute_stats(args.h5, split, cache_path=ckpt_dir / "stats.npz")
    print(f"split: train={len(split['train'])} val={len(split['val'])} holdout={len(split['holdout'])} "
          f"(seed={SEED})")

    batch_size = min(BATCH_SIZE, 8) if args.quick else BATCH_SIZE
    points_per_sample = min(POINTS_PER_SAMPLE, 64) if args.quick else POINTS_PER_SAMPLE

    loader_tr = data.make_loader(args.h5, split["train"], stats=stats, shuffle=True,
                                  points_per_sample=points_per_sample, batch_size=batch_size, seed=SEED)
    loader_va = data.make_loader(args.h5, split["val"], stats=stats, shuffle=False,
                                  points_per_sample=points_per_sample, batch_size=batch_size, seed=SEED)

    model = DeepSetsPINN(stats=stats, encoder_hidden=ENCODER_HIDDEN, decoder_hidden=DECODER_HIDDEN,
                          embed_dim=EMBED_DIM, activation=ACTIVATION, lr=LR, weight_decay=WEIGHT_DECAY,
                          lambda_div=LAMBDA_DIV, lambda_curl=LAMBDA_CURL)

    trainer, best_cb = build_trainer(args, ckpt_dir)
    resume_ckpt = _resolve_resume(args.resume, ckpt_dir)
    if resume_ckpt:
        print(f"resume desde: {resume_ckpt}")
    trainer.fit(model, loader_tr, loader_va, ckpt_path=resume_ckpt)

    best_path = best_cb.best_model_path or str(ckpt_dir / "last.ckpt")
    print(f"\nmejor checkpoint: {best_path}")

    if len(split["holdout"]) == 0:
        print("holdout vacío (val_frac + holdout_frac muy chico para este N) — sin eval final.")
        return trainer

    best = DeepSetsPINN.load_from_checkpoint(best_path, stats=stats)
    m = evaluate.run_eval(best, args.h5, split["holdout"])
    print(f"\n=== métricas (holdout, n={len(split['holdout'])}) ===")
    metrics.print_metrics(m)
    for lg in trainer.loggers:
        lg.log_metrics({f"holdout_{k}": v for k, v in m.items()})

    pred_path = evaluate.dump_fixed_samples(best, args.h5, split, ckpt_dir / f"{args.run_tag}_pred.npz")
    print(f"predicciones fijas (train visto + holdout) guardadas en: {pred_path}")

    return trainer


def main():
    args = parse_args()
    train_once(args)


if __name__ == "__main__":
    main()
