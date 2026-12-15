#!/usr/bin/env python3
"""Build the NLF TensorRT engine for the landmarks of ``settings.nlf_indices``.

    python3 scripts/python/core/export_nlf_engine.py [--out ENGINE] [--if-needed]

Writes one fp16 engine, by default at ``settings.nlf_engine_path``, beside the
NLF weights, where ``settings.nlf_backend = "tensorrt"`` loads it, and its sidecar
``<engine>.json``, which names what the engine was built from: the vertices, the
NLF weights' sha256, the TensorRT version and the GPU. An engine that no longer
matches one of them is refused when loaded: rebuild it after changing
``settings.nlf_indices`` or the NLF weights, after upgrading TensorRT, and on
another GPU. With --if-needed, an engine that still matches is kept
(scripts/bash/fetch_models.sh builds it so). Needs the GPU, TensorRT and onnx.
"""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import time

from rtcosmik.config_loader import settings
from rtcosmik.front_end.nlf.crop_network import CropEngine, checked_meta, engine_meta, export_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(settings.nlf_engine_path),
                        help="the engine file to write (default: %(default)s)")
    parser.add_argument("--if-needed", action="store_true",
                        help="keep an engine that still matches what it is built from")
    args = parser.parse_args()

    if args.if_needed and args.out.is_file():
        try:
            checked_meta(args.out, args.out.read_bytes(),
                         engine_meta(settings.nlf_path, settings.nlf_indices, settings.device))
        except RuntimeError as mismatch:
            print(f"[INFO] {mismatch}: rebuilding")
        else:
            print(f"[OK] {args.out} matches the NLF weights, the landmarks, TensorRT and this GPU")
            return

    started = time.perf_counter()
    export_engine(settings.nlf_path, settings.cano_path, settings.nlf_indices, args.out,
                  device=settings.device)
    # Loaded back: a built engine TensorRT cannot load must not pass for one.
    CropEngine(args.out, settings.nlf_path, settings.nlf_indices, device=settings.device)
    print(f"[OK] {args.out}: {len(settings.nlf_indices)} vertices, "
          f"built in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
