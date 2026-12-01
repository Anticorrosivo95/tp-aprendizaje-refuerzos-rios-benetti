# Decisiones técnicas verificadas

## Protocolo (no modificar)

- Particiones: `split_by_user` 90/10 estratificado, seed 0 — ya implementado en `protocolo/datos.py`.
- RTG **dentro del episodio de 20 pasos**, no de toda la trayectoria (`Episodes.returns_to_go`).
- Evaluar con `protocolo.evaluar` / `evaluate` + `summarize` (media por usuario y IC95%).
- Test **una sola vez**; hiperparámetros (R̂, τ, β, γ) en **validación**.
- `groups/*.csv` no se usan para construir políticas (sólo análisis).
- Líneas base ajustadas con los **mismos logs** que los modelos.

## Decision Transformer

| Tema | Decisión | Fuente |
|---|---|---|
| Tokens | Intercaleados R̂_t, s_t, a_t; predicción de a_t **desde la salida de s_t** | GUIA §4.2 |
| Máscara | Causal triu(diag=1) sobre 3T tokens | GUIA §4.2 |
| Estado s_t | `group_emb` (8 grupos + desconocido=8) + `rating_proj(r_{t−1})`; **sin r_t** | GUIA §4.2 |
| R̂ | `/100` + `Linear(1, d)` | GUIA §4.2 |
| Paso t | `pos_emb[0..horizon)` sumado a los 3 tokens del paso | GUIA §4.2 |
| Tipo | `type_emb` {R̂, s, a} | GUIA §4.2 |
| Salida | Pesos compartidos con `item_emb` (`state_out @ E.T`), LayerNorm previo | GUIA §4.2 |
| Ya vistos | `seen_before_mask` (one-hot + cumshift) → −∞ en logits, train y eval | GUIA §4.3 |
| Grupo oculto | group_dropout=0.3 en train (token desconocido) | GUIA §4.4 |
| Política | R̂_i = target − Σ rating revelados antes de i; secuencia t+1 con a_t = relleno | GUIA §4.5 |
| Warm-up | Los ítems de warm-up entran en `items_seen`; se restan de R̂ | PROTOCOLO |
| No-fuga | Test obligatorio `test_prediction_at_t_ignores_current_and_future_tokens` | GUIA §4.4 |

### Hiperparámetros DT (ver `outputs/runs/dt_netflix_*/config.json`)

- d_model=64, n_layers=2, n_heads=4, dropout=0, horizon=20
- batch=256, lr=1e-3, AdamW wd=1e-2, clip=1.0, epochs=6
- group_dropout=0.3, semillas 0/1/2

## Rendimiento CPU

- Dropout 0.1 en train de TransformerEncoder es ~6× más caro que dropout=0 en esta máquina (torch 2.15 CPU).
- Se eligió dropout=0 + weight_decay + early stop; queda documentado para poder reproducir la config alternativa.

## Implicit Q-Learning

| Tema | Decisión | Fuente |
|---|---|---|
| Estado | Mismo embedding que DT: `group_emb` + `rating_proj(r_{t−1})` (sin r_t) | GUIA §5 |
| V(s) | Expectil τ sobre Q(s,a) de las acciones registradas | CONSIGNA §2.2 |
| Q(s,a) | TD con r + γ·V(s′); red objetivo con actualización Polyak (0.005) | GUIA §5 |
| π(a\|s) | AWR: regresión ponderada por ventaja A = Q − V, temperatura β | GUIA §5 |
| Último paso | bootstrapping con V(s′)=0 al final del episodio | GUIA §5 |
| Selección | Checkpoint por **val Q+V** (no por CE de π: la política depende de Q/V) | `tprl/iql.py` |
| Políticas evaluadas | `π` (muestreo AWR) y `argmax_Q` (greedy sobre Q) | CONSIGNA §2.2 |

### Hiperparámetros IQL (elegidos en val con protocolo)

- Barrido: τ ∈ {0.7, 0.9} × β ∈ {3, 10} + γ ∈ {0, 0,9} (semilla 0), evaluado en **val**
  con π, visible, wu=0 → `outputs/eval/val/iql_grid_{random,mixto}.csv`.
- γ > 0 vs γ = 0 comparados con 3 semillas de entrenamiento cada uno en test.
- Config de entrenamiento: γ=0.9, τ=0.9, β=3, polyak=0.005,
  batch=256, lr=1e-3, epochs=5 (ver `config.json` de cada run).

### Validación de la política (verificado)

La política π depende de Q/V, no de la CE de π: el checkpoint se selecciona
por **Q+V en val** (mismo split que train, mismos logs). Verificado en
`tprl/iql.py` (`val_loss`); afecta sobre todo a `--logs mixto/experto`.

## Evaluación (protocolo común)

- `eval-seeds = (0,1,2)` en **todas** las evaluaciones finales de test
  (DT e IQL), para que IC95% y medias sean comparables entre modelos.
- Selección de hiperparámetros (R̂, τ, β, γ) sólo en **val**; test se toca
  una vez por modelo final.
