# TP 2026 — Decision Transformer e IQL para recomendaciones

Trabajo práctico de Aprendizaje por Refuerzos (DiploDatos 2026, FaMAF – UNC). Integrantes: **Julieta Rios** y **Dario Benetti**. Se implementan y comparan **Decision Transformer (DT)** e **Implicit Q-Learning (IQL)**, dos métodos de RL offline, para recomendar películas en el dataset **Netflix** (752 ítems, 8 grupos), con el [protocolo común](protocolo/PROTOCOLO.md) del curso.

**Paquete autocontenido:** trae `protocolo/` y `data/` (Netflix) — no requiere clonar el repo del curso.

- **Reporte:** [REPORTE.md](REPORTE.md)
- **Bitácora de decisiones y contribuciones:** [BITACORA.md](BITACORA.md)
- **Informe de auditoría:** [docs/INFORME_AUDITORIA.md](docs/INFORME_AUDITORIA.md)
- **Cómo reproducir:** [docs/REPRODUCIR.md](docs/REPRODUCIR.md)
- **Tablas finales en test:** [outputs/eval/test/tabla_final_random.md](outputs/eval/test/tabla_final_random.md), [outputs/eval/test/tabla_final_mixto.md](outputs/eval/test/tabla_final_mixto.md)
- **Notebooks ejecutados:** [01_exploracion](notebooks/01_exploracion.ipynb) (datos y MDP) y [02_resultados](notebooks/02_resultados.ipynb) (curvas, tablas, return conditioning, calidad de logs)

## Estructura

```
protocolo/       protocolo común del curso (embebido, sin modificar)
data/            dataset Netflix (train, test, parámetros por grupo)
config_dataset.py  rutas y num_items por dataset
tprl/
  paths.py        ubica protocolo/ y data/ (autocontenido; TP_DIR opcional)
  common.py       carga, episodios → tensores, máscara de ítems vistos, ocultamiento del grupo
  dt.py           Decision Transformer: modelo, pérdida, política, entrenamiento (CLI)
  iql.py          IQL: Q, V, π, red objetivo, pérdidas, política π / máximo de Q, entrenamiento (CLI)
  batch_eval.py   evaluación por lotes, equivalente fila a fila a protocolo.evaluar.evaluate
scripts/
  01_iql_sweep.sh        barrido τ, β, γ de IQL (semilla 0)
  02_train_dt.sh         DT, 3 semillas × logs {random, mixto}
  03_train_iql_final.sh  IQL, 3 semillas de las configuraciones elegidas en val
  run.py                 baselines, selección en val, return conditioning, tabla final en test
  pipeline.sh            todo el pipeline en orden (reanudable)
tests/            no fuga del DT, pérdidas de IQL, equivalencia del evaluador por lotes
protocolo/tests/ tests del protocolo embebido
notebooks/        exploración y resultados (ejecutados)
docs/             informe de auditoría, reproducción, decisiones, verificación (auditar.py)
outputs/
  runs/<run>/     config.json, curvas.csv, checkpoint.pt
  baselines/      líneas base del protocolo (sesiones.csv, resumen.csv, resumen_por_grupo.csv)
  eval/val/       barridos en validación (selección)
  eval/test/      evaluación final, return conditioning y tablas
  eval/selection_*.json  hiperparámetros elegidos en validación
  figuras/        figuras del reporte
```

## Reproducción

Requisitos: Python 3.12 o 3.13 (probado con 3.13.2 en Windows, sólo CPU), torch 2.x. Versiones exactas en [requirements.txt](requirements.txt).

```bash
# 1. entorno
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. tests (no fuga del DT, IQL, equivalencia con el protocolo, protocolo embebido)
python -m pytest tests protocolo/tests

# 3. pipeline completo (≈ 3–4 h en una CPU de 4 núcleos)
PY=python bash scripts/pipeline.sh
```

Comandos sueltos (ver [docs/REPRODUCIR.md](docs/REPRODUCIR.md) para el detalle):

```bash
python scripts/run.py baselines
python scripts/run.py dt-val    --logs random
python scripts/run.py iql-val   --logs random
python scripts/run.py dt-rc-test --logs random
python scripts/run.py final-test --logs random
python scripts/run.py table     --logs random     # tabla final (no requiere sesiones.csv)
```

Semillas: entrenamiento 0, 1 y 2 (`set_seed` fija `random`, `numpy` y `torch`, además del generador de minibatches); evaluación con las semillas de sesión del protocolo (val: 0; test: 0, 1 y 2). La partición train/val es la de `split_by_user` (semilla 0).

Los checkpoints de los modelos finales están en `outputs/runs/*/checkpoint.pt`, entre 1 y 3 MB cada uno.
