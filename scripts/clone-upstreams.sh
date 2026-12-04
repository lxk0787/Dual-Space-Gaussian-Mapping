#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-core}"
DEST="$ROOT_DIR/third_party"
mkdir -p "$DEST"

clone_pinned() {
  local name="$1" url="$2" sha="$3"
  local path="$DEST/$name"
  if [[ ! -d "$path/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none "$url" "$path"
  fi
  git -C "$path" fetch origin "$sha" --depth 1
  git -C "$path" checkout --detach "$sha"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$path" submodule update --init --recursive --depth 1
  printf '%-16s %s\n' "$name" "$(git -C "$path" rev-parse HEAD)"
}

clone_pinned GMMap https://github.com/mit-lean/GMMap.git \
  4b82c5b159b49e82df1eb2ac58b777e236796df0
clone_pinned OVI-MAP https://github.com/OVI-MAP/OVI-MAP.git \
  58a804e2d7c82ba05a489eb071aba3367301fed8

if [[ "$MODE" == "baselines" ]]; then
  clone_pinned OVO https://github.com/tberriel/OVO.git \
    e0d16f7a459ea5451540c50ac264b00aca3aeb85
  clone_pinned HOV-SG https://github.com/hovsg/HOV-SG.git \
    d6e65a53c8be6faec3f01f00d1644d967f89e605
  clone_pinned ConceptGraphs https://github.com/concept-graphs/concept-graphs.git \
    93277a02bd89171f8121e84203121cf7af9ebb5d
  clone_pinned GLMap https://github.com/sx-zhang/GLMap.git \
    0916bc6f88241e03364371600acd13ad5bb9caf2
fi

