"""Ubicación del protocolo común y de los datos.

Este paquete es autocontenido: trae `protocolo/` y `data/` junto al código.
Si no están (por ejemplo, corriendo sólo `tprl/`), se puede apuntar al repo
del curso con la variable de entorno TP_DIR.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

# 1) protocolo embebido en este paquete (preferido)
# 2) repo del curso vía TP_DIR
_local = REPO_ROOT / "protocolo"
if (_local / "evaluar.py").exists():
    TP_DIR = REPO_ROOT
else:
    _default = REPO_ROOT.parent / "AprendizajePorRefuerzos" / "2026" / "tp"
    TP_DIR = Path(os.environ.get("TP_DIR", _default)).resolve()
    if not (TP_DIR / "protocolo" / "evaluar.py").exists():
        raise FileNotFoundError(
            f"No encuentro el protocolo en {_local} ni en {TP_DIR}. "
            "Este paquete debe traer protocolo/ y data/, o definir TP_DIR="
            "<ruta>/AprendizajePorRefuerzos/2026/tp"
        )

if str(TP_DIR) not in sys.path:
    sys.path.insert(0, str(TP_DIR))


def logs_cache(dataset: str, logs: str, split: str) -> Path | None:
    """Caché de los logs derivados dentro de este repo."""
    return None if logs == "random" else OUTPUTS / "logs" / f"{dataset}_{logs}_{split}.npz"
