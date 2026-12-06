"""Gemeinsame Einrichtung: der Wurzelordner der Demo steht im Importpfad (die Module liegen dort, nicht in einem Paket)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
