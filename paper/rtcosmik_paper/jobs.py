"""Running a script's trials in parallel, and the setup every script of this folder shares."""
import multiprocessing
import os
import sys

from rtcosmik_paper import REPO

#: Seconds one job may take before the run stops: a dead worker would otherwise leave it waiting forever.
JOB_TIMEOUT_S = 3600


def use_settings(path):
    """Make the toolbox load ``path`` as its settings, in this process and the workers it starts.

    Call before anything imports ``rtcosmik``.
    """
    if "rtcosmik.config_loader" in sys.modules:
        raise RuntimeError("the settings must be chosen before rtcosmik is imported")
    os.environ["RTCOSMIK_SETTINGS_PATH"] = str(path)
    for folder in (REPO / "paper", REPO / "src"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def run_all(function, jobs, workers, alone=1):
    """``function(job)`` for every job; yields the results as they come.

    The first ``alone`` jobs run one after the other: each generates and compiles a
    solver in the toolbox's solver folder, which the others then load (several
    processes generating one at once would overwrite each other's files). Give a
    job per solver the runs need: one per horizon N.
    """
    alone = max(1, alone)
    for job in jobs[:alone]:
        yield function(job)
    rest = jobs[alone:]
    if not rest:
        return
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(workers, len(rest)), maxtasksperchild=1) as pool:
        results = pool.imap_unordered(function, rest)
        for _ in rest:
            yield results.next(timeout=JOB_TIMEOUT_S)
