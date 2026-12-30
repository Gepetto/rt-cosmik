import os
from pathlib import Path

# Before any test imports the settings, for the processes they start too.
os.environ.setdefault("RTCOSMIK_SETTINGS_PATH", str(Path(__file__).with_name("body_alone.py")))
