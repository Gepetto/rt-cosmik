#!/usr/bin/env bash
# The files of settings.pose_estimator = "instanthmr", into weights/instanthmr/
# (WEIGHTS_DIR overrides weights/): InstantHMR's two models with the 2-crop
# kinematic fit and its MHR body model, from a pinned revision of its Hugging
# Face repository, and MHR's SMPL-X mapping, from a pinned commit of MHR. Each
# file is checked against its sha256; one already checked is kept.
#
# Licences: the InstantHMR weights come under the SAM License
# (https://github.com/Naturalpad-studio/InstantHMR/blob/main/LICENSE-SAM);
# "medium" is for non-commercial use only, "medium-commercial" has no such
# restriction. The MHR mapping comes under the Apache License 2.0.
set -euo pipefail

# The repository this script belongs to, a Git checkout or not.
ROOT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)"
# shellcheck source=download.sh
source "${ROOT_DIR}/scripts/bash/download.sh"
WEIGHTS_DIR="${WEIGHTS_DIR:-${ROOT_DIR}/weights}"
DIR="${WEIGHTS_DIR}/instanthmr"

usage () {
  echo "usage: $0"
  echo "  InstantHMR's files into ${DIR} (WEIGHTS_DIR overrides ${ROOT_DIR}/weights)"
}
for arg in "$@"; do
  case "${arg}" in
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
HF="https://huggingface.co/momolesang/InstantHMR/resolve/fcde80ffe1181c946ef99251484c80083e8faede"
MHR="https://raw.githubusercontent.com/facebookresearch/MHR/eaa6b64da221e15cded4d0141bd85870beb5969d/tools/mhr_smpl_conversion/assets"

FILES=(
  "instanthmr-medium-commercial-fit2.onnx ${HF} b57bfb83201f6c1a1607abd5a4f747bad5de104d7c9fcfe5c99a9266e9878459"
  "instanthmr-medium-fit2.onnx ${HF} 47bc5b64616bb5993f579be6f92a8ed37b79ee0b0dcf4848d4922f4be43d33f3"
  "mhr-body.onnx ${HF} eca2224d724f91b9e4f4bd7c86f6eafc74ab59ff0494bfb462e375cd04dac0fb"
  "mhr2smplx_mapping.npz ${MHR} d6d023f9f483be73cd4491d0ddf217450627263405c9bc6bf43795dfff809af1"
)

for entry in "${FILES[@]}"; do
  read -r name base sha <<< "${entry}"
  fetch_checked "${DIR}" "${name}" "${base}/${name}" "${sha}"
done
echo "[INFO] InstantHMR's files are in ${DIR}. The weights come under the SAM License;"
echo "       instanthmr_model = \"medium\" is for non-commercial use only."
