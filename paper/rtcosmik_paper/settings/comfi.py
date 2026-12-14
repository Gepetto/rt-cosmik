"""The paper's configuration on COMFI, as a toolbox settings file (``RTCOSMIK_SETTINGS_PATH``).

The scripts of this folder load it themselves; it replaces the repository's
settings.py for their process only. Everything not set here is the toolbox's
default. The values are pinned, not left to the defaults, because they are the
paper's method whatever the toolbox's defaults become:

- the 35 landmarks the RTMPose + LSTM baseline also produces are tracked, and the
  7 degrees of freedom it cannot observe (thorax, wrists) are locked, so that every
  configuration of Table I is scored on the same 29 degrees of freedom;
- the views are fused with equal weights; the One-Euro filter (2 Hz, beta 15);
- moving-horizon IK on acados, 7 frames, weights 1, 1e-3, 1e-5; the shoulder re-seed;
- no IK restart after a gap (the toolbox's gap recovery came after the paper).
"""
from rtcosmik.config_loader import DefaultSettings

from rtcosmik_paper.landmarks import PARITY_DROPPED, PARITY_LOCKED_JOINTS, kept


class Settings(DefaultSettings):
    keys_to_track_list = kept(DefaultSettings().keys_to_track_list, PARITY_DROPPED)
    locked_joints = list(PARITY_LOCKED_JOINTS)
    fusion = "mean"
    filter_type = "one_euro"
    one_euro_min_cutoff = 2.0
    one_euro_beta = 15.0
    ik_type = "mhe"
    mhe_backend = "acados"
    mhe_profile = "realtime"
    N = 7
    cost_weights = [1, 1e-3, 1e-5]
    shoulder_reseed = True
    restart_residual = None
    fs = 40
