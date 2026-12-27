#!/usr/bin/env bash
set -euo pipefail

# The models RT-COSMIK runs, into weights/ (WEIGHTS_DIR overrides): NLF, the
# person detectors, and the TensorRT engines settings.py selects, built for
# this GPU. The NLF weights and the default detector are checked against their
# sha256 (one already checked is kept); another detector settings.py names comes
# from ultralytics, which downloads it unchecked. --instanthmr also fetches the files of settings.pose_estimator =
# "instanthmr" (scripts/bash/fetch_instanthmr.sh; its weights come under the
# SAM License).

# The repository this script belongs to, a Git checkout or not.
ROOT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)"
# shellcheck source=download.sh
source "${ROOT_DIR}/scripts/bash/download.sh"
WEIGHTS_DIR="${WEIGHTS_DIR:-${ROOT_DIR}/weights}"
NLF_DIR="${NLF_DIR:-${WEIGHTS_DIR}/nlf}"
YOLO_DIR="${YOLO_DIR:-${WEIGHTS_DIR}/yolo}"

usage () {
  echo "usage: $0 [--instanthmr]"
  echo "  NLF and the person detectors into ${WEIGHTS_DIR} (WEIGHTS_DIR overrides),"
  echo "  then the TensorRT engines settings.py selects, for this GPU."
  echo "  --instanthmr  also InstantHMR's files (scripts/bash/fetch_instanthmr.sh)"
}
INSTANTHMR=0
for arg in "$@"; do
  case "${arg}" in
    --instanthmr) INSTANTHMR=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

mkdir -p "${NLF_DIR}" "${YOLO_DIR}"

# -------- NLF --------
# The model of settings.nlf_path, from NLF's GitHub release.
fetch_checked "${NLF_DIR}" "nlf_s_multi_0.2.2.torchscript" \
  "https://github.com/isarandi/nlf/releases/download/v0.2.2/nlf_s_multi_0.2.2.torchscript" \
  "554281115fcc296816610c647c46b583fc26ec766843c82bc5a0bd1469576479"

# -------- Detector weights download --------
# All supported detectors are fetched so settings.yolo_model can be changed
# without re-running a download. Measured on real 4-camera frames (batch 4,
# imgsz 640): yolo11n 11.6 ms, yolo26n 14.8 ms, yolov10n 20.1 ms.
# Downloading a checkpoint is a few MB; exporting a TensorRT engine is minutes.
# So fetch every supported detector, but only build engines for the one actually
# selected in settings.py -- otherwise a default install pays 21 exports for
# engines it will never load. Override YOLO_EXPORT_MODELS to build more.
YOLO_MODELS="${YOLO_MODELS:-yolo11n yolo26n yolov10n}"
# What settings.py selects: the detector, the image size of the per-view
# engines (settings.yolo_imgsz) and <height>x<width> of the tiled one
# (settings.yolo_tiled_imgsz). Engines built for anything else would not be
# the ones a run looks for.
SELECTED="$(PYTHONPATH="${ROOT_DIR}/src" python3 -c '
from rtcosmik.config_loader import settings as s
print(s.yolo_model, int(s.yolo_imgsz), "%dx%d" % tuple(s.yolo_tiled_imgsz))')" || {
  echo "[ERR] cannot read settings.py (above): fix it, then run this script again" >&2
  exit 1
}
read -r YOLO_SELECTED IMGSZ TILED_IMGSZ <<< "${SELECTED}"
YOLO_EXPORT_MODELS="${YOLO_EXPORT_MODELS:-${YOLO_SELECTED}}"

for MODEL in ${YOLO_MODELS}; do
  MODEL_PT="${YOLO_DIR}/${MODEL}.pt"
  if [[ "${MODEL}" == "yolov10n" ]]; then
    # v10 is not in the ultralytics asset releases.
    fetch_checked "${YOLO_DIR}" "yolov10n.pt" \
      "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.pt" \
      "61b91ffc99b284792dca49bf40216945833cc2a515e1a742954e6e9327cfc19e"
  elif [[ -f "${MODEL_PT}" ]]; then
    echo "[OK] ${MODEL}.pt already present"
  else
    echo "[INFO] Downloading ${MODEL}.pt via ultralytics"
    ( cd "${YOLO_DIR}" && python3 -c "from ultralytics import YOLO; YOLO('${MODEL}.pt')" )
    [[ -f "${MODEL_PT}" ]] || { echo "[ERR] ${MODEL}.pt not obtained" >&2; exit 2; }
  fi
done

# -------- Export TensorRT engines, one per supported camera count --------
# TensorRT engines are built non-dynamic, so an engine's batch size must equal
# the number of cameras fed to it in one call. Rather than tie the install to a
# single rig, build one engine per supported camera count and let the pipeline
# pick the matching one at runtime (see rtcosmik.model_weights); each is built
# for images of settings.yolo_imgsz, rebuilt when that changes. Tiled
# detection has one more engine, for a single image of settings.yolo_tiled_imgsz,
# built whatever settings.detection_mode says, so the mode can be switched
# without building anything.
DEVICE="${DEVICE:-0}"
BATCHES="${BATCHES:-1 2 3 4 5 6}"

if ! command -v yolo >/dev/null 2>&1; then
  echo "[ERR] 'yolo' CLI not found. Install ultralytics in this environment." >&2
  echo "      pip install ultralytics" >&2
  exit 1
fi

# Quick sanity: exporting to engine typically needs onnx + tensorrt python packages available.
python3 - <<'PY' || true
import importlib
for m in ("onnx","tensorrt"):
    try:
        importlib.import_module(m)
        print("[OK] import", m)
    except Exception as e:
        print("[WARN] cannot import", m, "->", e)
PY

echo "[INFO] Exporting engines for '${YOLO_EXPORT_MODELS}' (settings.yolo_model), camera counts: ${BATCHES} at ${IMGSZ} px, tiled detection at ${TILED_IMGSZ}"
echo "[INFO]   other checkpoints are downloaded but not exported; to build them:"
echo "[INFO]   YOLO_EXPORT_MODELS=\"yolo11n yolo26n\" BATCHES=\"4\" bash scripts/bash/fetch_models.sh"

# An engine loads only in the TensorRT that built it, and is built for one GPU
# model: with another of either, every engine is built again.
BUILT_FOR="$(python3 -c 'import tensorrt, torch; print(f"{tensorrt.__version__},{torch.cuda.get_device_name(0)}")' 2> /dev/null)" || {
  echo "[ERR] the engines are built on the GPU: run this script with it (docker/run.sh, without --cpu)" >&2
  exit 1
}
if [[ "$(cat "${YOLO_DIR}/engines.built_for" 2> /dev/null)" != "${BUILT_FOR}" ]]; then
  rm -f "${YOLO_DIR}"/*.engine "${YOLO_DIR}"/*.engine.meta
  echo "${BUILT_FOR}" > "${YOLO_DIR}/engines.built_for"
fi

for MODEL in ${YOLO_EXPORT_MODELS}; do
YOLO_PT="${YOLO_DIR}/${MODEL}.pt"
YOLO_ENGINE="${YOLO_DIR}/${MODEL}.engine"
for BATCH in ${BATCHES}; do
  ENGINE="${YOLO_DIR}/${MODEL}_b${BATCH}.engine"
  META_PATH="${ENGINE}.meta"

  # An existing engine is only reusable if it was built for the same batch and
  # image size; the sidecar records what it was built with.
  if [[ -f "${ENGINE}" ]]; then
    EXISTING_META=""
    [[ -f "${META_PATH}" ]] && EXISTING_META="$(cat "${META_PATH}")"
    if [[ "${EXISTING_META}" == "${BATCH},${IMGSZ}" ]]; then
      echo "[OK] ${MODEL} engine for ${BATCH} camera(s) already present"
      continue
    fi
    echo "[INFO] engine for ${BATCH} camera(s) was built for '${EXISTING_META:-unknown}'; re-exporting."
    rm -f "${ENGINE}" "${META_PATH}"
  fi

  echo "[INFO] Exporting ${MODEL} TensorRT engine for ${BATCH} camera(s) on device=${DEVICE}"
  yolo export \
    model="${YOLO_PT}" \
    format=engine \
    device="${DEVICE}" \
    imgsz=${IMGSZ} \
    batch=${BATCH} \
    dynamic=False \
    simplify=False \
    nms=False

  # 'yolo export' writes next to the .pt, so move it to its per-batch name.
  if [[ ! -f "${YOLO_ENGINE}" ]]; then
    echo "[ERR] Export for batch=${BATCH} produced no artifact at ${YOLO_ENGINE}" >&2
    exit 2
  fi
  mv -f "${YOLO_ENGINE}" "${ENGINE}"
  echo "${BATCH},${IMGSZ}" > "${META_PATH}"
  echo "[OK] ${MODEL} engine for ${BATCH} camera(s) saved to: ${ENGINE}"
done

TILED_ENGINE="${YOLO_DIR}/${MODEL}_tiled_${TILED_IMGSZ}.engine"
if [[ -f "${TILED_ENGINE}" && "$(cat "${TILED_ENGINE}.meta" 2>/dev/null)" == "1,${TILED_IMGSZ}" ]]; then
  echo "[OK] ${MODEL} engine for tiled detection at ${TILED_IMGSZ} already present"
else
  echo "[INFO] Exporting ${MODEL} TensorRT engine for tiled detection at ${TILED_IMGSZ} on device=${DEVICE}"
  rm -f "${TILED_ENGINE}" "${TILED_ENGINE}.meta"
  yolo export \
    model="${YOLO_PT}" \
    format=engine \
    device="${DEVICE}" \
    imgsz="${TILED_IMGSZ/x/,}" \
    batch=1 \
    dynamic=False \
    simplify=False \
    nms=False
  if [[ ! -f "${YOLO_ENGINE}" ]]; then
    echo "[ERR] Export for tiled detection produced no artifact at ${YOLO_ENGINE}" >&2
    exit 2
  fi
  mv -f "${YOLO_ENGINE}" "${TILED_ENGINE}"
  echo "1,${TILED_IMGSZ}" > "${TILED_ENGINE}.meta"
  echo "[OK] ${MODEL} engine for tiled detection saved to: ${TILED_ENGINE}"
fi
done

echo "[OK] All engines ready in ${YOLO_DIR}"

# -------- NLF engine --------
# The TensorRT engine of NLF's crop network (settings.nlf_backend = "tensorrt",
# the default), for the landmarks of settings.nlf_indices on this GPU, at
# settings.nlf_engine_path; kept when it still matches the NLF weights, the
# landmarks, TensorRT and the GPU.
echo "[INFO] NLF engine for the landmarks of settings.nlf_indices"
python3 "${ROOT_DIR}/scripts/python/core/export_nlf_engine.py" --if-needed

# -------- InstantHMR, on request --------
if [[ "${INSTANTHMR}" == "1" ]]; then
  WEIGHTS_DIR="${WEIGHTS_DIR}" bash "${ROOT_DIR}/scripts/bash/fetch_instanthmr.sh"
fi
