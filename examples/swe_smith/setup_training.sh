#!/usr/bin/env bash
set -euo pipefail

if [ "$(uname -sm)" != "Linux x86_64" ]; then
  echo 'The training wheels require Linux x86_64 with CUDA 12.9 support.' >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [ "${1:-}" = --verified ]; then
  uv venv --managed-python --python 3.12 --allow-existing .venv-verified
  uv pip sync --require-hashes --python .venv-verified/bin/python "$SCRIPT_DIR/verified-requirements.txt"
  uv pip check --python .venv-verified/bin/python
  exit
fi

uv venv --managed-python --python 3.12 --allow-existing .venv
python=.venv/bin/python

python_include=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [ ! -r "$python_include/Python.h" ]; then
  echo "Python headers required by Triton are missing: $python_include/Python.h" >&2
  exit 1
fi

patch_hash=$(sha256sum "$SCRIPT_DIR/verl.patch" | cut -c1-12)
wheel_cache="${XDG_CACHE_HOME:-$HOME/.cache}/arbas/wheels/verl-0.9.1-${patch_hash}"

if ! compgen -G "$wheel_cache/verl-*.whl" >/dev/null; then
  build_dir=$(mktemp -d)
  trap 'rm -rf -- "$build_dir"' EXIT

  curl -fsSL https://files.pythonhosted.org/packages/f7/3d/f00b75ea9666b18c7ca103bbd26cfd3cfdfcbbf0ddda5debd7c3466b77f1/verl-0.9.1.tar.gz \
    -o "$build_dir/verl-0.9.1.tar.gz"
  (cd "$build_dir" && sha256sum -c - <<'SHA256'
3e03d8816b2546b2c5580705671b8d0bb3f79b8364e7b5c56dbfc1245536ba22  verl-0.9.1.tar.gz
SHA256
  )
  tar -xzf "$build_dir/verl-0.9.1.tar.gz" -C "$build_dir"
  patch -d "$build_dir/verl-0.9.1" -p1 < "$SCRIPT_DIR/verl.patch"
  mkdir -p "$build_dir/out" "$(dirname "$wheel_cache")"
  uv build --quiet --python "$python" --wheel --out-dir "$build_dir/out" "$build_dir/verl-0.9.1"
  rm -rf -- "$wheel_cache"
  mv "$build_dir/out" "$wheel_cache"
fi

if [ "${1:-}" = --lock ]; then
  uv --config-file "$SCRIPT_DIR/training-uv.toml" pip compile --python "$python" --torch-backend cu129 \
    --find-links "$wheel_cache" --no-annotate \
    --custom-compile-command 'bash examples/swe_smith/setup_training.sh --lock' \
    --output-file "$SCRIPT_DIR/requirements.txt" "$SCRIPT_DIR/requirements.in"
else
  uv --config-file "$SCRIPT_DIR/training-uv.toml" pip sync --python "$python" --torch-backend cu129 \
    --find-links "$wheel_cache" "$SCRIPT_DIR/requirements.txt"
  uv pip check --python "$python"
fi
