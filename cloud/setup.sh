#!/bin/bash
# Use Colab's installed CUDA and PyTorch, pin the Python interfaces in the project.
set -euo pipefail
mkdir -p tmp/logs
bash native/build.sh
export USE_TF=0 USE_FLAX=0
export PYTHONPATH="$PWD/.deps:$PWD"
python -m pip install --disable-pip-version-check --no-deps -q --upgrade --target .deps 'transformers==4.57.6' 'huggingface_hub==0.36.2' 'tokenizers==0.22.2' 'bitsandbytes==0.50.2'
python - <<'PY'
from importlib import metadata
import torch, json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM
meta={s:metadata.version(s) for s in ['torch','transformers','huggingface_hub','accelerate','zstandard','numpy','pyarrow','safetensors','tokenizers','bitsandbytes']}
meta['gpu']=torch.cuda.get_device_name()
meta['cuda']=torch.version.cuda
print(meta)
Path('tmp/environment.json').write_text(json.dumps(meta,indent=2)+'\n')
PY
python -u scripts/fetch_data.py code gsm chat multi instruct
python -u scripts/fetch_models.py --workers 8 "$@"
