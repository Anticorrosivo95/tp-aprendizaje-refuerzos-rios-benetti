# Informe para auditoría externa - TP Decision Transformer e IQL (DiploDatos 2026)

**Fecha:** 01/12/2026 · **Dataset:** Netflix (752 ítems, 8 grupos) · **Entorno:** Windows, Python 3.12/3.13, torch CPU (sin GPU)
**Integrantes:** Julieta Rios y Dario Benetti

> **Instrucción para el auditor:** este informe está en el mismo paquete que el código. Los
> archivos contra los que hay que compararlo son `CONSIGNA.md` (qué pide), `RUBRICA.md`
> (cómo se puntúa), `GUIA.md` (qué esqueletos había que completar),
> `protocolo/PROTOCOLO.md` (reglas de evaluación) y el repo base del curso. Pedimos:
> (1) verificar que cada ítem de la rúbrica tiene evidencia real en los archivos,
> (2) buscar errores, omisiones o números inconsistentes, (3) marcar qué faltaría
> para la entrega.

---

## 1. Estado del repositorio y del código

| Ítem | Valor |
|---|---|
| Protocolo del curso | **embebido** en `protocolo/` (idéntico al repo oficial; sin modificar) |
| Datos | **embebidos** en `data/` (Netflix train/test + parámetros por grupo) |
| Trabajo agregado | `tprl/` (DT, IQL, evaluador por lotes), `scripts/`, `tests/`, `notebooks/`, `docs/` |
| Ignorado por diseño | `outputs/` sesiones de gran tamaño y CSVs regenerables (ver `.gitignore`) |
| Repositorio | Paquete autocontenido: **no requiere** clonar el repo del curso ni `TP_DIR` |

No queda ningún `TODO`/`COMPLETAR` sin resolver en el código (verificado por `docs/auditar.py`).

## 2. Mapeo rúbrica → evidencia (100 puntos)

| Componente (pts) | Qué se entrega | Dónde está la evidencia |
|---|---|---|
| Datos y formulación (15) | MDP explícito, trayectorias de 20 pasos, RTG dentro del episodio, partición train/val sin fugas | `REPORTE.md` §1; `notebooks/01_exploracion.ipynb`; `tprl/common.py` |
| Decision Transformer (15) | Tokens intercalados, máscara causal, test de no-fuga, init N(0;0,02), feature `R̂'/(H−t)` (bugs corregidos) | `tprl/dt.py`; `tests/test_dt.py` (incl. `test_prediction_at_t_ignores_current_and_future_tokens`) |
| IQL (15) | V por expectil, Q con TD + red objetivo Polyak, π con AWR; γ=0 vs γ>0; π vs argmax-Q | `tprl/iql.py`; `tests/test_iql.py`; `REPORTE.md` §4.4 |
| Baselines y evaluación (20) | Protocolo común, 5+ baselines, 4 condiciones, test reservado, 3 semillas, evaluador por lotes exacto | `protocolo/` + `tests/` (34 tests); `outputs/baselines/`; `tests/test_batch_eval.py` (`assert_frame_equal`) |
| Return conditioning (15) | 9 targets × 4 condiciones × 3 semillas, saturación en el borde del soporte, desglose por grupo, anomalía documentada | `outputs/eval/test/dt_rc_*.csv`; `REPORTE.md` §4.3; figuras `rc_*.png` |
| Calidad de los logs (10) | Ambos modelos con logs `random` y `mixto`, baselines con los mismos logs, reentrenamiento "sin cambiar nada más" | `outputs/runs/*mixto*`; `REPORTE.md` §4.5 |
| Reporte y comprensión (10) | Comparación razonada DT/IQL, limitaciones honestas, bitácora de 15 decisiones con verificación | `REPORTE.md`, `BITACORA.md` (15 decisiones, 2 bugs DT), `docs/DECISIONES.md` |

## 3. Resultados principales (retorno normalizado, test, 1.600 usuarios)

Media ± desvío entre **3 semillas de entrenamiento**; entre corchetes, semiamplitud del IC 95 % por usuario.
Fuente: `outputs/eval/test/tabla_final_{random,mixto}.csv` (regenerable con `python scripts/run.py table`).

**Logs aleatorios** (excerpt; ver tabla completa en el CSV):

| Política | visible w0 | oculto w0 | visible w5 | oculto w5 |
|---|---:|---:|---:|---:|
| DT (R̂=120) | **0,677 ± 0,003** [0,005] | 0,647 ± 0,034 [0,005] | 0,691 ± 0,004 [0,006] | 0,665 ± 0,035 [0,006] |
| IQL π (γ=0,9) | 0,706 ± 0,005 [0,006] | 0,631 ± 0,010 [0,005] | 0,707 ± 0,002 [0,006] | 0,673 ± 0,005 [0,006] |
| IQL máx Q (γ=0) | 0,721 ± 0,006 [0,005] | 0,647 ± 0,010 [0,005] | 0,730 ± 0,005 [0,005] | 0,675 ± 0,004 [0,005] |
| `group_posterior` | **0,742** [0,005] | 0,707 [0,005] | 0,749 [0,005] | 0,729 [0,005] |
| `popularity` | −0,058 [0,007] | −0,058 [0,007] | −0,117 [0,009] | −0,117 [0,009] |

Las baselines reproducen la tabla de `protocolo/PROTOCOLO.md` (`group_mean` 0,742/0,689; `group_posterior` 0,742/0,707; `popularity` −0,058).

**Return conditioning** (`outputs/eval/test/dt_rc_random.csv`): dentro del soporte el DT obedece el retorno pedido (46→48,0 … 81→80,1); se satura en el borde alto (89→85,8 … 120→88,0). Por grupo, el techo depende de la calidad de los ítems disponibles (grupo 7 se planta en 75).

## 4. Decisiones técnicas relevantes (y por qué)

1. **Bug del DT 1 — inicialización:** embedding de ítems con N(0,1) daba CE inicial ≫ uniforme. Corregido a N(0;0,02). Verificado: curva de CE arranca en ≈6,62 (uniforme: 6,6). Modelo con bug conservado en `outputs/descartado/`.
2. **Bug del DT 2 — escala de R̂':** con `R̂'/100` solo, logits independientes de R̂'. Agregada segunda entrada `R̂'_t/(H−t)` (función invertible de `(R̂'_t, t)`, sigue siendo DT condicionado por retorno). Verificado: corr(logits, R̂') ∈ [0,6; 0,86] pidiendo R̂'=90.
3. **Estado sin `r_t`:** el estado en `t` no ve el rating actual (test `test_state_at_t_does_not_include_r_t`).
4. **Máscara causal correcta:** `s_t` no ve `a_t` ni `R̂'>t` (test de no-fuga).
5. **IQL sin leakage:** `h[t]` consume solo pares `< t`; `not_done[:,-1]=0` (sin bootstrap terminal); π enmascarada con `seen_before_mask`.
6. **Evaluador por lotes** equivalente fila a fila a `protocolo.evaluar.evaluate` (test con `assert_frame_equal`); RNG por sesión `default_rng([seed, index])` en el mismo orden.
7. **Selección sólo en validación** (1 semilla, 1.600 usuarios); test con las 3 semillas del protocolo. Hiperparámetros en `outputs/eval/selection_*.json`.
8. **Config reducida del DT** (d=64, 2 capas, 4 cabezas, sin dropout, 6 épocas) por CPU; justificada con perfilado (`torch.profiler`: dropout = 47 % del tiempo).
9. **Uso de IA declarado** (opencode) para código, experimentos y redacción; qué se verificó, en `REPORTE.md`.

## 5. Cómo verificar que funciona

```powershell
# Tests (34: 15 del TP + 19 del protocolo embebido)
python -m pytest tests protocolo/tests -q          # → 34 passed

# Tabla final desde resumen.csv (no necesita sesiones.csv)
python scripts/run.py table --logs random
python scripts/run.py table --logs mixto

# Verificación automática (consistencia reporte↔CSV, rutas, checkpoints, encoding)
python docs/auditar.py
```

Los números de §3 coinciden exactamente con `outputs/eval/test/tabla_final_*.csv` (spot-check verificado).

## 6. Limitaciones conocidas (declaradas)

- Un solo dataset (Netflix); no se afirma generalización.
- Sin GPU: config reducida del DT (§4.8).
- El barrido IQL no separó γ=0 de γ=0,9 con significancia (diferencia < IC95); se reporta en test.
- Con logs mixto el DT con grupo oculto y retorno bajo no logra "recomendar mal" (anomalía hipotetizada en `REPORTE.md` §4.3).
- Reporte de ~8–10 páginas (por encima del rango 4–6 de la consigna): se señala como exceso de largo, no de contenido.
- CSVs de `sesiones.csv` y `eval/val/*.csv` van en `.gitignore` por tamaño; se regeneran con `scripts/run.py` (los comandos están en `docs/REPRODUCIR.md`).

## 7. Qué falta / puntos abiertos para el revisor

1. Compresión del `REPORTE.md` a 4–6 páginas (mover §4.3–4.5 detallados a anexo).
2. Nada más: entrenamientos, evaluaciones, tablas, figuras, tests y reporte están completos.

---

**Pedidos concretos al auditor:**

1. Contrastar §2 contra `RUBRICA.md` y `CONSIGNA.md`: ¿falta algún punto exigido? En particular, ¿la bitácora de contribuciones y el uso de IA declarado están como pide la consigna?
2. Buscar inconsistencias numéricas entre este informe, `REPORTE.md` y los CSV de `outputs/`.
3. Revisar que los tests cubren lo que `GUIA.md` marca como obligatorio (no-fuga, máscaras, expectil, TD, AWR).
4. Señalar cualquier lugar donde el trabajo afirme algo que el código no haga.
