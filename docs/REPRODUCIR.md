# Cómo reproducir

Paquete autocontenido: trae `protocolo/` y `data/` (Netflix). **No hace falta** clonar el repo del curso ni definir `TP_DIR`.

## Requisitos

- Python 3.12 o 3.13 (probado en Windows, sólo CPU)
- `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- `pip install -r requirements.txt`

## Tests (34)

```bash
python -m pytest tests protocolo/tests -q
```

- `tests/` — no-fuga del DT, pérdidas/expectil de IQL, equivalencia fila a fila del evaluador por lotes
- `protocolo/tests/` — tests del protocolo embebido

## Líneas base

```bash
python scripts/run.py baselines
```

Regenera `outputs/baselines/netflix_{random,mixto}_{val,test}/{sesiones,resumen,resumen_por_grupo}.csv`.

## Selección en validación

```bash
python scripts/run.py dt-val  --logs random   # → outputs/eval/val/dt_targets_random.csv
python scripts/run.py iql-val --logs random   # → outputs/eval/val/iql_grid_random.csv
python scripts/run.py dt-val  --logs mixto
python scripts/run.py iql-val --logs mixto
```

## Return conditioning en test

```bash
python scripts/run.py dt-rc-test --logs random   # → outputs/eval/test/dt_rc_random.csv
python scripts/run.py dt-rc-test --logs mixto
```

## Tabla final en test

```bash
python scripts/run.py final-test --logs random   # evaluate + tabla
python scripts/run.py table --logs random        # sólo reconstruye la tabla desde resumen.csv
python scripts/run.py table --logs mixto
```

`table` lee `resumen.csv` (no `sesiones.csv`): funciona aunque éstas falten por `.gitignore`.

## Pipeline completo

```bash
PY=python bash scripts/pipeline.sh
```

Reanudable: saltea lo que ya está (marcas en `outputs/eval/.*`). En Windows, Git Bash o WSL.

## Notebooks

```bash
python notebooks/make_notebooks.py
python notebooks/run_notebooks.py notebooks/01_exploracion.ipynb notebooks/02_resultados.ipynb
```

## Verificación automática

```bash
python docs/auditar.py
```

Chequea consistencia reporte↔CSV, rutas enlazadas, checkpoints y encoding.

## Entrenamiento suelto (opcional)

```bash
python -m tprl.dt  --logs random --seed 0
python -m tprl.iql --logs random --seed 0 --gamma 0.9 --tau 0.7 --beta 10
```

## Semillas

- Entrenamiento: 0, 1, 2
- Evaluación: val con semilla 0 (1.600 usuarios); test con 0, 1, 2
- Partición train/val: `split_by_user` semilla 0
