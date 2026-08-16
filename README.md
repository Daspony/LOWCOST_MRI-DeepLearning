# DeepLearning

Reconstrucción del campo interno del resonador OSI² OpenMRI a partir de mediciones de
sensores externos, vía redes neuronales. Problema inverso: dado `By` en la cáscara de
sensores (r=265 mm), predecir el campo `(Bx,By,Bz)` en el ROI interno (cilindro `r≤50`,
`|z|≤50` mm), para medir homogeneidad (ppm) y habilitar shimming.

Este repo es independiente de [`Simulador`](../Simulador) — dos repos git separados, sin
submodules. El único acoplamiento entre ambos es el **contrato HDF5**, documentado en
[`Simulador/README.md`](../Simulador/README.md#contrato-hdf5-v2): `Simulador` genera
datasets, `DeepLearning` los consume.

## Cómo apuntar a un dataset

No hay `config.py`: la ruta al `.h5` es una constante editable (`H5_PATH`) al tope de la
primera celda del notebook. Por defecto `data/` en este repo tiene una copia de lo que se
generó en `Simulador` (carpeta gitignoreada, cada quien la puebla localmente). Para usar
otro dataset, o apuntar directo al `data/datasets/` de `Simulador` sin copiar, basta con
editar esa ruta.

## Notebooks

- `notebooks/analisis.ipynb` — punto de partida: carga y estructura del dataset, recorte
  de subgrilla (horizontes grandes → menores) y visualización del campo simulado (slices,
  perfiles, histogramas).

## Convención de ejes en los plots

Igual que en `Simulador`/`Ipre/PMDKernel`: el eje X del proyecto crece
paciente-izquierda→paciente-derecha (anatómico, visto desde los pies mirando hacia la
cabeza), lo que en pantalla se ve invertido — **`ax.invert_xaxis()`** en cualquier plot
XY.
