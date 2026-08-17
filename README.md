# DeepLearning

Reconstrucción del campo interno del resonador OSI² OpenMRI a partir de mediciones de
sensores externos, vía redes neuronales. Problema inverso: dado `(Bx,By,Bz)` en la
cáscara de sensores (r=265 mm), predecir el campo `(Bx,By,Bz)` en la región central del
resonador — la forma y el tamaño de esa región (ROI) se eligen al analizar.

Este repo es independiente de [`Simulador`](../Simulador) — dos repos git separados. 
El único acoplamiento entre ambos es el **contrato HDF5**, documentado en
[`Simulador/README.md`](../Simulador/README.md#contrato-hdf5-v2): `Simulador` genera
datasets, `DeepLearning` los consume.


## Notebooks

- `notebooks/analisis.ipynb` — dos secciones: **1. Visualización** (carga y estructura
  del dataset, recorte de subgrilla, slices/perfiles/ppm del campo simulado) y
  **2. Análisis de modelos** (registro de checkpoints entrenados, curvas de Comet,
  comparación campo real vs. predicho).
- `notebooks/train.ipynb` — wrapper delgado y **genérico** sobre `Models/<nombre>/
  train.py` (hoy solo existe `deepsets_pinn`, ver sección siguiente): setup por
  entorno, configuración de Comet, un smoke-train y las métricas. `MODEL_NAME` en la
  celda de configuración elige qué paquete de `Models/` invocar — el resto del
  notebook no conoce detalles de una arquitectura en particular.

## `Models/deepsets_pinn/` — arquitectura de referencia (DeepSets + física)

Este paquete **no trae pesos entrenados**. Los resultados de entrenamientos anteriores
(en distintas máquinas, con distintas grillas) no son comparables entre sí, así que en
vez de arrastrar ese ruido, lo que se entrega es el tipo de **arquitectura** del proyecto, para que se
entienda el flujo completo (Comet ML, la función de pérdida con física, las métricas) y
sirva de punto de partida para entrenar modelos propios, con datos propios.


- `data.py` — carga el `.h5`, arma split train/val/holdout y stats de normalización
  (determinísticos: mismo `.h5` + mismo seed → mismo split siempre, y el `Dataset` de PyTorch. Los sensores entran con sus
  **3 componentes** `(Bx,By,Bz)` o con `By`.
- `model.py` — el modelo (`DeepSetsPINN`, `pl.LightningModule`): arquitectura DeepSets +
  la física (`∇·B=0`, `∇×B=0`) como término de la loss.
- `metrics.py` — **registro de métricas editable**, no un panel cerrado. Arranca con RMSE
  en mT, ppm de inhomogeneidad y un diagnóstico de física por diferencias finitas — pensado
  para que sea fácil agregar, sacar o cambiar métricas propias (ver el docstring del
  archivo). También trae `roi_mask_cyl`/`roi_mask_sphere` (cilíndrica y esférica, ninguna
  es el default).
- `train.py` — orquestador: entrena, y al terminar llama a `evaluate.py` para las
  métricas/predicciones.
- `evaluate.py` — carga un checkpoint (`load_trained`), corre métricas sobre un set de
  índices (`run_eval`), vuelca las muestras fijas de comparación (`dump_fixed_samples`)
  y trae los plots (`plot_comet_metric`, `plot_field_comparison`). Además de importable,
  es **CLI standalone** — re-evalúa un checkpoint compartido sin reentrenar:
  ```bash
  python -m Models.deepsets_pinn.evaluate --ckpt logs/prueba1/prueba1.ckpt \
      --stats logs/prueba1/stats.npz --h5 data/mi_dataset.h5
  ```

### Hiperparámetros: constantes, no flags

La arquitectura, el optimizador, la física y el split (`EPOCHS`, `BATCH_SIZE`,
`ENCODER_HIDDEN`, `LAMBDA_DIV`, `SEED`, ...) son constantes editables al tope de
`train.py` — no flags de CLI. 

### Entrenar

```bash
python -m Models.deepsets_pinn.train --h5 data/mi_dataset.h5 --run-tag prueba1 --no-progress
# smoke test: agregar --quick (pocas épocas, subset chico)
```

El checkpoint queda siempre en `Models/deepsets_pinn/logs/<run_tag>/` (junto al código,
no en una ruta externa) — `last.ckpt` (resumable), `<run_tag>.ckpt` (el mejor por
`val_loss`), `stats.npz` (todo lo necesario para reconstruir el modelo en otra
máquina), `metrics.csv`, y al final del fit `<run_tag>_pred.npz` (predicciones sobre
las dos muestras fijas de comparación: `train_seen_*` y `holdout_*`).

`--run-tag` es el identificador **técnico** (nombra la carpeta, los archivos, y deriva
`experiment_key = sha1(run_tag)` para que `--resume auto` reenganche el mismo
experimento de Comet); `--experiment-name` (default: igual a `--run-tag`) es la
etiqueta **humana** que se ve en el dashboard — son cosas distintas.

Los datasets `-200:200` que ya hay en `data/` **no sirven para entrenar tal cual** — llegan
hasta cerca de los imanes y saturan el clamp de 60 mT (ver la sección de `analisis.ipynb`
sobre esto). Para entrenar hace falta un dataset centrado en una ROI física real (por
ejemplo `roi50_step10_n400.h5`, r_xy≤50 / |z|≤50 mm).

### GPU / CUDA — instalar el `torch` que corresponda a tu máquina

`requirements.txt` pide `torch` a secas, **sin pinnear versión ni build de CUDA** — a
propósito, porque eso depende de la GPU/drivers de cada máquina y no hay forma de que un
`requirements.txt` único lo acierte para todos. `pip install -r requirements.txt` te da
la build que `pip` resuelva por default (normalmente CPU-only si no hay más contexto).

- **Sin GPU, o sin necesidad de velocidad**: la build por default alcanza — `train.py`
  detecta que no hay CUDA (`--accelerator auto`, el default) y corre en CPU. Para un
  dataset chico como el de este README, es rápido igual.
- **Con GPU NVIDIA y se quiere usar**: reinstalar `torch` siguiendo el selector oficial
  ([pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)), eligiendo
  el SO y la versión de CUDA que indique `nvidia-smi`. Por ejemplo, para CUDA 12.1:
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  ```
  Instalar el índice de CUDA equivocado (o uno que los drivers no soporten) normalmente no
  rompe nada — `torch.cuda.is_available()` da `False` y el entrenamiento corre en CPU.
- **Si `import torch` tira `DLL load failed` (Windows)**: pasó durante el desarrollo de
  este repo con el wheel genérico de PyPI — no fue un tema de GPU/drivers, el wheel vino
  roto. Se arregla desinstalando y reinstalando explícitamente contra el índice de PyTorch
  (`pip uninstall torch` y después el comando de arriba, con la versión de CUDA que
  corresponda, o `.../whl/cpu` si no hay GPU).
- **GPU chica (4 GB o menos)**: la física (`torch.autograd.grad` con `create_graph=True`)
  pesa memoria. Si se queda sin memoria CUDA, `--quick` ya achica `batch_size`/
  `points_per_sample` automáticamente; en un run real, bajar esas constantes al tope de
  `train.py` o usar `--accelerator cpu`.

### Configurar Comet ML

`--comet-project`/`--comet-workspace` quedan en `None` por default — sin credenciales. 
Si se pasan, el propio SDK de `comet_ml` resuelve el API key así:

- **Local / cluster**: `~/.comet.config`
  ```
  [comet]
  api_key = TU_API_KEY
  workspace = TU_WORKSPACE
  ```
- **Colab**: variable de entorno `COMET_API_KEY` (vía Colab Secrets) antes de entrenar.


## Convención de ejes en los plots

Igual que en `Simulador`/`Ipre/PMDKernel`: