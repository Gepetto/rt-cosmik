"""The paper's settings files, one per configuration, each loaded through RTCOSMIK_SETTINGS_PATH."""
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
COMFI = FOLDER / "comfi.py"
COMFI_MOCAP = FOLDER / "comfi_mocap.py"
