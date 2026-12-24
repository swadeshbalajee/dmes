# sourced by every job script
source ~/.dmes_secrets 2>/dev/null || true      # HF_TOKEN / WANDB_API_KEY live outside the repo
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src"
export PY=/mnt/storage/ic43674/conda/envs/dmes/bin/python
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export WANDB_PROJECT=dmes
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
