"""The reference's configuration: the paper's (``comfi.py``), tracking the 32 motion-capture markers.

Motion capture has no marker on the face but its head band (rtcosmik_paper.reference):
Nose and the eyes are not tracked. The locked degrees of freedom are the paper's 7.
"""
from rtcosmik.config_loader import DefaultSettings

from rtcosmik_paper.landmarks import MOCAP_DROPPED, kept
from rtcosmik_paper.settings.comfi import Settings as Paper


class Settings(Paper):
    keys_to_track_list = kept(DefaultSettings().keys_to_track_list, MOCAP_DROPPED)
