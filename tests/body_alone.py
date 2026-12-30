"""What the tests run with, unless they say otherwise: the body without hands, at the
"standard" preset, which the reference data were made with. The defaults have their
own tests (unit/test_config_loader.py)."""
from rtcosmik.config_loader import DefaultSettings


class Settings(DefaultSettings):
    preset = "standard"
    hand_estimator = None
