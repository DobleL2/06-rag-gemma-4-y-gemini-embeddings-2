"""Re-export de la configuración raíz para uso interno del paquete.

El archivo canónico es ``config.py`` en la raíz del proyecto (al lado de este
paquete). Lo cargamos por ruta para que ``from rag_multimodal.config import ...``
funcione sin importar desde dónde se invoque (notebooks, CLI, tests).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_root_config = Path(__file__).resolve().parent.parent / "config.py"
_spec = importlib.util.spec_from_file_location("rag_root_config", _root_config)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]

# Reexportar todo lo público del config raíz.
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("_")})
