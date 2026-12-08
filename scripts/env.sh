# Shared job environment, sourced by every script in scripts/ from the repository root.
#   PYTHON   interpreter of your environment (default: python on PATH)
#   HF_HOME  Hugging Face / timm cache with the pretrained weights (see docs/models.md)
[ -d analysis ] && [ -d src ] || { echo "run from the repository root (sbatch: submit from it)" >&2; exit 2; }
ROOT="$(pwd)"
PY="${PYTHON:-python}"
export PYTHONPATH="$ROOT/src:$ROOT/analysis${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export NO_ALBUMENTATIONS_UPDATE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

require_gpu () {
  [ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "no GPU allocated: submit with --gres=gpu:1" >&2; exit 2; }
}
