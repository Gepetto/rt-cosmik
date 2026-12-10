#!/usr/bin/env python3
"""Build the NLF TensorRT engine for the landmarks of ``settings.nlf_indices``.

    python3 scripts/python/core/export_nlf_engine.py [--out ENGINE]

Writes one fp16 engine, by default at ``settings.nlf_engine_path``, beside the
NLF weights, where ``settings.nlf_backend = "tensorrt"`` loads it, and its sidecar
``<engine>.json``, which names what the engine was built from: the vertices, the
NLF weights' sha256, the TensorRT version and the GPU. An engine that no longer
matches one of them is refused when loaded: rebuild it after changing
``settings.nlf_indices`` or the NLF weights, after upgrading TensorRT, and on
another GPU. Needs the GPU, TensorRT and onnx.
"""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import time

from rtcosmik.config_loader import settings
from rtcosmik.nlf.crop_network import CropEngine, export_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(settings.nlf_engine_path),
                        help="the engine file to write (default: %(default)s)")
    args = parser.parse_args()

    started = time.perf_counter()
    export_engine(settings.nlf_path, settings.cano_path, settings.nlf_indices, args.out,
                  device=settings.device)
    # Loaded back: a built engine TensorRT cannot load must not pass for one.
    CropEngine(args.out, settings.nlf_path, settings.nlf_indices, device=settings.device)
    print(f"[OK] {args.out}: {len(settings.nlf_indices)} vertices, "
          f"built in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
