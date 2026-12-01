"""Auditoría de consistencia del TP (paquete autocontenido).

Correr desde la raíz del paquete:  python docs/auditar.py
Comprueba encoding, marcadores incompletos, enlaces del reporte,
cifras clave reporte↔CSV, artefactos esperados y checkpoints.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"
errores: list[str] = []
avisos: list[str] = []

# ---------- 1. Encoding UTF-8 ----------
for pat in ("**/*.md", "**/*.py", "**/*.sh"):
    for p in ROOT.glob(pat):
        if any(x in p.parts for x in (".venv", "__pycache__", ".pytest_cache", "outputs")):
            continue
        try:
            p.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            errores.append(f"encoding: {p.relative_to(ROOT)} no es UTF-8 ({e})")

# ---------- 2. Marcadores incompletos ----------
for name in ("REPORTE.md", "BITACORA.md", "README.md"):
    p = ROOT / name
    if p.exists():
        t = p.read_text(encoding="utf-8")
        if "COMPLETAR" in t or re.search(r"\bTODO\b", t):
            errores.append(f"{name} todavía contiene COMPLETAR/TODO")

# ---------- 3. Enlaces del reporte ----------
rep_path = ROOT / "REPORTE.md"
if not rep_path.exists():
    errores.append("falta REPORTE.md")
    rep = ""
else:
    rep = rep_path.read_text(encoding="utf-8")
    for ref in re.findall(r"\]\(([^)]+)\)", rep):
        if ref.startswith(("http", "#")):
            continue
        if not (ROOT / ref).exists():
            errores.append(f"REPORTE.md enlaza a {ref} que no existe")

# ---------- 4. CIFRAS clave del reporte vs tabla_final ----------
def check(nombre: str, valor: float, texto: str, tol: float = 0.002) -> None:
    """¿Aparece `valor` (3 decimales, o 1 con coma decimal) en el texto?"""
    # normalizar menos Unicode (U+2212) y no-break spaces del reporte
    texto = (texto.replace("\u2212", "-")
                  .replace("\u00a0", " ")
                  .replace("\u202f", " "))
    candidatos = {f"{valor:.3f}", f"{valor:.3f}".replace(".", ","),
                  f"{valor:.1f}", f"{valor:.1f}".replace(".", ",")}
    if any(c in texto for c in candidatos):
        return
    cerca = [m for m in re.findall(r"\d[.,]\d{1,3}", texto)
             if abs(float(m.replace(",", ".")) - valor) <= max(tol, 0.05)]
    if not cerca:
        errores.append(f"cifra {nombre}: esperado {valor:.3f} no aparece en el reporte")


for logs in ("random", "mixto"):
    tf = OUT / "eval" / "test" / f"tabla_final_{logs}.csv"
    if not tf.exists():
        errores.append(f"falta {tf.relative_to(ROOT)}")
        continue
    df = pd.read_csv(tf)
    # DT visible w0, baselines clave
    sel = df[(df.policy.str.startswith("DT")) & (df.warmup == 0) & (df.group_visible)]
    if len(sel):
        check(f"DT w0 vis {logs}", float(sel.iloc[0]["mean"]), rep)
    gp = df[(df.policy == "group_posterior") & (df.warmup == 0) & (df.group_visible)]
    if len(gp):
        check(f"group_posterior w0 vis {logs}", float(gp.iloc[0]["mean"]), rep)
    pop = df[(df.policy == "popularity") & (df.warmup == 0) & (~df.group_visible)]
    if len(pop):
        check(f"popularity w0 {logs}", float(pop.iloc[0]["mean"]), rep)

# ---------- 5. Artefactos esenciales ----------
esperados = [
    OUT / "eval" / "val" / "dt_targets_random.csv",
    OUT / "eval" / "val" / "dt_targets_mixto.csv",
    OUT / "eval" / "val" / "iql_grid_random.csv",
    OUT / "eval" / "val" / "iql_grid_mixto.csv",
    OUT / "eval" / "selection_random.json",
    OUT / "eval" / "selection_mixto.json",
    OUT / "baselines" / "netflix_random_val" / "resumen.csv",
    OUT / "baselines" / "netflix_random_test" / "resumen.csv",
    OUT / "baselines" / "netflix_mixto_val" / "resumen.csv",
    OUT / "baselines" / "netflix_mixto_test" / "resumen.csv",
    ROOT / "protocolo" / "evaluar.py",
    ROOT / "data" / "train" / "netflix8_train.df",
    ROOT / "data" / "test_users" / "netflix8_test.json",
    DOCS / "REPRODUCIR.md",
    DOCS / "INFORME_AUDITORIA.md",
]
for p in esperados:
    if not p.exists():
        errores.append(f"falta {p.relative_to(ROOT)}")

# dt_rc (return conditioning) — puede tardar; avisar si falta
for logs in ("random", "mixto"):
    rc = OUT / "eval" / "test" / f"dt_rc_{logs}.csv"
    if not rc.exists():
        avisos.append(f"falta {rc.relative_to(ROOT)} (regenerar: run.py dt-rc-test --logs {logs})")

# ---------- 6. Checkpoints de los modelos citados en el reporte ----------
runs = list((OUT / "runs").glob("*/checkpoint.pt")) if (OUT / "runs").exists() else []
if len(runs) < 12:
    errores.append(f"sólo {len(runs)} checkpoints en outputs/runs (esperados ≥12)")

# ---------- 7. Resumen ----------
print("=" * 60)
print(f"ROOT={ROOT}")
if errores:
    print("ERRORES:")
    for e in errores:
        print("  X", e)
else:
    print("sin errores")
if avisos:
    print("AVISOS:")
    for a in avisos:
        print("  !", a)
print("=" * 60)
sys.exit(1 if errores else 0)
