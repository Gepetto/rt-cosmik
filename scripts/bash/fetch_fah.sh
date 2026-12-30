#!/usr/bin/env bash
# The files of settings.hand_estimator = "fah", into weights/fah/ (WEIGHTS_DIR
# overrides weights/), laid out as FAH's home:
#   weights/   FAH-S, its contact head, its hand detector and its hand verifier, from a pinned
#              revision of FAH's Hugging Face repository, each checked against
#              its sha256 (one already checked is kept);
#   sam-3d-body-dinov3/
#              SAM 3D Body's model configuration, from this repository
#              (src/rtcosmik/hands/third_party/, facebook/sam-3d-body-dinov3
#              at 11aaa34), and MHR's body model, from MHR's v1.0.1 release,
#              checked by FAH;
#   weights/trt/
#              FAH's two TensorRT engines, built for this GPU by FAH's
#              fah-build-trt, kept while they match the weights, TensorRT and
#              the GPU.
# Runs in the RT-COSMIK image, with the GPU (docker/run.sh): it holds FAH and
# the environment its engine builder needs. The engines' fp16 conversion is
# calibrated on images with hands: frames of the COMFI sample
# (scripts/bash/fetch_sample.sh), or those of --calib-images DIR.
#
# Licences: the FAH weights, and the engines built from them, are for research
# and non-commercial use only (FAH's weights licence,
# https://github.com/noahcao/FAH/blob/4c0902aab99edc3d2d20f0faa95b255783dd3913/WEIGHTS_LICENSE).
# SAM 3D Body's configuration comes under the SAM License
# (src/rtcosmik/hands/third_party/LICENSE.sam), MHR under the Apache License 2.0.
set -euo pipefail

# The repository this script belongs to, a Git checkout or not.
ROOT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)"
# shellcheck source=download.sh
source "${ROOT_DIR}/scripts/bash/download.sh"
WEIGHTS_DIR="${WEIGHTS_DIR:-${ROOT_DIR}/weights}"
DIR="$(realpath -m "${WEIGHTS_DIR}/fah")"

usage () {
  echo "usage: $0 [--calib-images DIR]"
  echo "  FAH's files into ${DIR} (WEIGHTS_DIR overrides ${ROOT_DIR}/weights), then"
  echo "  its TensorRT engines for this GPU, calibrated on frames of the COMFI sample"
  echo "  (scripts/bash/fetch_sample.sh) or on the images with hands in DIR"
}
CALIB=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --calib-images) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; CALIB="$(realpath -m "$2")"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

# FAH's engine builder, and the environment its build steps run in (docker/Dockerfile).
TRT_PYTHON="/opt/fah-build/bin/python"
if ! command -v fah-build-trt > /dev/null 2>&1 || [[ ! -x "${TRT_PYTHON}" ]]; then
  echo "[ERR] FAH and its engine builder are in the RT-COSMIK image: run" >&2
  echo "      docker/run.sh bash scripts/bash/fetch_fah.sh" >&2
  exit 1
fi
HF_REV="351b27d1c181c0fe12a7986034b1f3510837a271"
HF="https://huggingface.co/noahcao/FAH/resolve/${HF_REV}"
SAMPLE="${ROOT_DIR}/data/comfi_sample/videos/2112/RobotWelding"
TRT_DIR="${DIR}/weights/trt"
CONTACT_BLOCK=8   # of FAH-S's contact.pt
ENGINES=("${TRT_DIR}/fah-s-pose-fp16.engine" "${TRT_DIR}/detector-640-fp16.engine")

# What the engines are built from and for: an engine loads only in the
# TensorRT that built it, and is built for one GPU model.
BUILT_FOR="$(python3 -c 'import tensorrt, torch; print(f"{tensorrt.__version__},{torch.cuda.get_device_name(0)}")' 2> /dev/null)" || {
  echo "[ERR] FAH's engines are built on the GPU: run this script with it (docker/run.sh, without --cpu)" >&2
  exit 1
}
META="${HF_REV},${BUILT_FOR},contact"
BUILD=1
if [[ -f "${ENGINES[0]}" && -f "${ENGINES[1]}" && "$(cat "${TRT_DIR}/engines.meta" 2> /dev/null)" == "${META}" ]]; then
  BUILD=0
elif [[ -z "${CALIB}" && ! -f "${SAMPLE}/camera_0.mp4" ]]; then
  echo "[ERR] FAH's engines are calibrated on images with hands: fetch the COMFI sample" >&2
  echo "      (scripts/bash/fetch_sample.sh), or pass --calib-images DIR" >&2
  exit 1
fi

# -------- FAH's weights --------
FILES=(
  "fah-s/config.json 89a3887ea903f25bf8a47dc831df880f85fdd5978f353ab009729b8f7b3fab21"
  "fah-s/model.pt f469c80356391c2993c58b4421ef3ee81c36549af932cffed1824a038147484c"
  "fah-s/contact.pt b41528d1ffdb8eb00847138dba7577e04055bb670bdd459f4a10cfe65cca4931"
  "shared/detector.pt 6924e002703c7b3951bb8c19f9f75dcbfaf395b7ca28490f19bb30aab8561627"
  "shared/hand_verifier.pt d5b26dec3f904120e3a510bf16c75faa92d70ae333257804ff4d2728ace22e07"
)
for entry in "${FILES[@]}"; do
  read -r path sha <<< "${entry}"
  fetch_checked "${DIR}/weights/$(dirname "${path}")" "$(basename "${path}")" "${HF}/${path}" "${sha}"
done

# -------- SAM 3D Body's configuration and MHR's body model --------
SAM3D="${DIR}/sam-3d-body-dinov3"
mkdir -p "${SAM3D}"
cp "${ROOT_DIR}/src/rtcosmik/hands/third_party/model_config.yaml" \
  "${ROOT_DIR}/src/rtcosmik/hands/third_party/LICENSE.sam" "${SAM3D}/"
echo "[INFO] mhr_model.pt, from MHR's v1.0.1 release (kept if already checked)"
python3 -c 'import sys; from fah.api import fetch_mhr_model; fetch_mhr_model(sys.argv[1])' \
  "${SAM3D}/assets/mhr_model.pt"
echo "[OK] mhr_model.pt"

# -------- FAH's TensorRT engines --------
if [[ "${BUILD}" == 0 ]]; then
  echo "[OK] FAH's engines already built for TensorRT and this GPU (${BUILT_FOR})"
else
  rm -f "${ENGINES[@]}" "${TRT_DIR}/engines.meta"
  WORK="$(mktemp -d)"
  trap 'rm -rf "${WORK}" "${SAMPLED:-}"' EXIT
  if [[ -z "${CALIB}" ]]; then
    SAMPLED="$(mktemp -d)"
    CALIB="${SAMPLED}"
    # Ten frames of two cameras of the sample, the person's hands in each.
    python3 - "${SAMPLE}" "${CALIB}" <<'PY'
import sys
import cv2
sample, out = sys.argv[1:]
for camera in (0, 2):
    video = cv2.VideoCapture(f"{sample}/camera_{camera}.mp4")
    for frame in (100, 250, 400, 550, 700):
        video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = video.read()
        assert ok, f"{sample}/camera_{camera}.mp4: no frame {frame}"
        cv2.imwrite(f"{out}/camera{camera}_{frame:04d}.jpg", image)
PY
  fi
  echo "[INFO] Building FAH's TensorRT engines for this GPU (${BUILT_FOR}), a few minutes"
  # The pose engine also gives what the contact head reads, the state entering the
  # encoder's block CONTACT_BLOCK. fah-build-trt does so by running that head, which opens
  # MANO; so its two steps for that engine are run here, and it builds the detector's.
  FAH_ROOT="$(python3 -c 'from fah.api import REPO; print(REPO)')"
  (
    cd "${FAH_ROOT}"
    export PYTHONPATH="${FAH_ROOT}"
    python3 scripts/build_pose_engine.py export --finetune_ckpt "${DIR}/weights/fah-s/model.pt" \
      --detector "${DIR}/weights/shared/detector.pt" --sam3d "${SAM3D}" --calib_frames "${CALIB}" \
      --hidden_block "${CONTACT_BLOCK}" --work "${WORK}"
    "${TRT_PYTHON}" scripts/build_pose_engine.py build --work "${WORK}" --out "${ENGINES[0]}"
  )
  fah-build-trt --backbone s --weights "${DIR}/weights" --sam3d "${SAM3D}" --calib_images "${CALIB}" \
    --out "${TRT_DIR}" --no_contact_branch --trt_python "${TRT_PYTHON}"
  for engine in "${ENGINES[@]}"; do
    [[ -f "${engine}" ]] || { echo "[ERR] fah-build-trt produced no ${engine}" >&2; exit 2; }
  done
  echo "${META}" > "${TRT_DIR}/engines.meta"
  echo "[OK] FAH's engines built in ${TRT_DIR}"
fi
echo "[INFO] FAH's files are in ${DIR}, for hand_estimator = \"fah\". The FAH weights,"
echo "       and the engines built from them, are for research and non-commercial use only."
