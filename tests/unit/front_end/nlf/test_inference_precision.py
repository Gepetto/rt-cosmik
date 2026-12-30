"""Every process that runs NLF uses the same numeric precision.

TF32 for float32 matrix products is a process-wide torch flag, off by default.
The offline scripts turned it on in their own process only, so the live
pipeline -- a spawned process -- and the ROS node ran NLF at another precision:
on the same frames their poses3d differed from offline by up to 4.4 mm. The
estimator now sets the precision itself, in whichever process builds it.
"""
import multiprocessing as mp

import pytest

import rtcosmik.front_end.estimator as base
import rtcosmik.front_end.nlf.estimator as nlf


def _flags_after_setting_precision(queue):
    import torch
    from rtcosmik.front_end.estimator import set_inference_precision
    set_inference_precision()
    queue.put((torch.backends.cuda.matmul.allow_tf32,
               torch.backends.cudnn.allow_tf32,
               torch.backends.cudnn.benchmark))


def test_a_spawned_process_gets_the_precision():
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    child = ctx.Process(target=_flags_after_setting_precision, args=(queue,))
    child.start()
    child.join(timeout=120)
    assert child.exitcode == 0
    tf32_matmul, tf32_cudnn, cudnn_autotune = queue.get(timeout=5)
    assert (tf32_matmul, tf32_cudnn, cudnn_autotune) == (True, True, False)


def test_the_estimator_sets_the_precision_before_loading_anything(monkeypatch):
    class PrecisionSet(Exception):
        pass

    def spy():
        raise PrecisionSet

    monkeypatch.setattr(base, "set_inference_precision", spy)
    monkeypatch.setattr(base.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(base.torch.cuda, "device_count", lambda: 1)
    with pytest.raises(PrecisionSet):
        nlf.NLFEstimator(yolo_path="no_detector.engine", nlf_path="no_model.torchscript",
                         cano_path="no_vertices.npy", image_size=(64, 48), cam_Ks=[], indices=[])
