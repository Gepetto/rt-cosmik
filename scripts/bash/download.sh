# shellcheck shell=bash
# Downloads checked against a pinned sha256, for the fetch scripts, which
# source this file.

# fetch_checked DIR NAME URL SHA256
#
# DIR/NAME from URL. A file already there and matching SHA256 is kept. The
# download goes to DIR/NAME.part, renamed once it matches: a failed, cut or
# wrong download never leaves a file that looks complete. Returns 2 when the
# download fails or does not match.
fetch_checked () {
  local dir="$1" name="$2" url="$3" sha="$4"
  local out="${dir}/${name}"
  if [[ -f "${out}" ]] && echo "${sha}  ${out}" | sha256sum --check --status; then
    echo "[OK] ${name} already present"
    return 0
  fi
  mkdir -p "${dir}"
  echo "[DL] ${name}"
  if ! curl -L --fail --retry 5 --retry-delay 2 -o "${out}.part" "${url}"; then
    rm -f "${out}.part"
    echo "[ERR] ${name}: download failed (${url})" >&2
    return 2
  fi
  if ! echo "${sha}  ${out}.part" | sha256sum --check --status; then
    rm -f "${out}.part"
    echo "[ERR] ${name}: not the file this script expects (sha256); run it again" >&2
    return 2
  fi
  mv -f "${out}.part" "${out}"
}
