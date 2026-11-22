"""Make standalone Person 3 CLI imports available during repository-wide pytest."""
import sys
from pathlib import Path

MODULE_ROOT=str(Path(__file__).resolve().parent)
if MODULE_ROOT not in sys.path:
    sys.path.insert(0,MODULE_ROOT)
