# Looped Qwen4-35B-A3B on Ascend

This recipe tracks the Stage 1 integration and Stage 2 eager validation setup
for `sliderforthewin/Looped-Qwen4-35B-A3B` on vLLM-Ascend. The adapter uses
Prelude layers `0..11`, Core layers `12..27`, and Coda layers `28..39` with
three fixed Core passes by default.

## Local artifacts

The base checkpoint and recurrence adapter are stored outside the repository.

```bash
export MODEL=/data/disk/lh/models/Qwen4-35B-A3B
export LOOP_ADAPTER=/data/disk/lh/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors
```

The adapter metadata has `core_start=12`, `core_end=28`, `num_passes=3`, and
QSA boundary mixers at layers `15`, `19`, `23`, and `27`.

## Environment

The current development environment is `rlt-qwen4-ascend`. It was cloned from
the local `rlt` environment and uses Python 3.11, PyTorch 2.9.0, and
torch-npu 2.9.0. The vLLM-Ascend source checkout is the Qwen4 compatibility
branch based on PR #24674. The validated Qwen4 Ascend container uses a newer
PyTorch, torch-npu, and CANN combination, so the local stack remains an
integration environment until those versions are installed together.

## Stage 1 registration smoke test

```bash
source /data/disk/lh/conda_env.sh
conda activate rlt-qwen4-ascend
export PYTHONPATH=/tmp/vllm-ascend.uKn6oS:$PYTHONPATH
export COMPILE_CUSTOM_KERNELS=0
export SOC_VERSION=ascend910b3
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-8.5.2

python - <<'PY'
from vllm_rlt import plugin
plugin.register()

from vllm.transformers_utils.config import get_config

config = get_config("/data/disk/lh/models/Qwen4-35B-A3B", trust_remote_code=True)
print(type(config).__name__, config.model_type, config.text_config.model_type)
PY
```

The expected configuration result is `Qwen4ExpConfig`, `qwen4_exp`, and
`qwen4_exp_text`. This release-vLLM bridge is required because the checkpoint
still declares `model_type=qwen4_moe`.

## Eager validation command

After installing a matching vLLM, vLLM-Ascend, torch-npu, and CANN stack, use
two free 910B3 devices for the first fixed-loop run.

```bash
export ASCEND_RT_VISIBLE_DEVICES=1,2
export VLLM_LOOPED_CKPT="$LOOP_ADAPTER"

vllm-rlt serve "$MODEL" \
  --served-model-name looped-qwen4 \
  --trust-remote-code \
  --language-model-only \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --enforce-eager \
  --no-async-scheduling \
  --max-model-len 4096 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 512
```

The initial correctness matrix covers T=1, T=2, and T=3 with prefill,
chunked prefill, decode, and batch state routing before enabling ACLGraph or
async scheduling.

## Current validation status

- Plugin registration, release-vLLM Qwen4 config conversion, loop geometry, and
  adapter metadata tests pass locally.
- Native NPU execution is pending a compatible Qwen4 Ascend software stack.
  The host currently provides CANN 8.5.2 with torch-npu 2.9.0, while the
  Qwen4 Ascend reference environment requires a newer matched stack.
