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


def run_all(function, jobs, workers):
    """``function(job)`` for every job; yields the results as they come.

    The first job runs alone: it generates and compiles the solver in the toolbox's
    solver folder, which the others then load (several processes generating it at
    once would overwrite each other's files).
    """
    if not jobs:
        return
    yield function(jobs[0])
    if len(jobs) == 1:
        return
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(workers, len(jobs) - 1), maxtasksperchild=1) as pool:
        results = pool.imap_unordered(function, jobs[1:])
        for _ in jobs[1:]:
            yield results.next(timeout=JOB_TIMEOUT_S)
