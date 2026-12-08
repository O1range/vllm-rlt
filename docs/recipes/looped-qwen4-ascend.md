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

The runnable compatibility environment is `rlt-qwen4-ascend210`. It uses
PyTorch 2.10.0, `torch-npu 2.10.0.post4`, vLLM 0.34.0, vLLM-Ascend PR #24674,
Triton-Ascend 3.6.0.post2, FLA NPU A3 26.11.0.dev20261126, and CANN 8.5.2.
The host does not provide an NVIDIA `libcuda.so.1`, so the RLT Ascend worker
keeps vLLM's CUDA allocator optional and uses the vLLM-Ascend NPU worker.

For this host, initialize CANN and the extracted NNAL/ATB package before
serving. The NNAL installer rejects the host's CANN ownership metadata, so the
ATB package is extracted into a user-owned directory and its environment is
sourced directly.

## Stage 1 registration smoke test

```bash
source /data/disk/lh/conda_env.sh
conda activate rlt-qwen4-ascend210
source /usr/local/Ascend/cann-8.5.2/set_env.sh
source /data/disk/lh/ascend/atb-extract-20261208/atb/set_env.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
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
export VLLM_ENGINE_READY_TIMEOUT_S=1200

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
- The NPU worker loads both TP2 shards and completes Qwen4 hybrid KV-cache
  planning in eager mode. The observed run used 52.78 GiB per NPU for weights,
  2.80 GiB for KV cache, and a 6-group Qwen4 cache layout.
- CANN 8.5.2 lacks the `mm(out_dtype=...)` router behavior and the
  `npu_moe_gating_top_k(renorm=1)` behavior used by the vLLM-Ascend fast path.
  The plugin keeps both fallbacks on NPU tensors. These paths must be removed
  or rechecked against the target vLLM-Ascend container before performance work.
- The local run reached vLLM-Ascend compile/warmup after model loading and KV
  allocation, but did not become ready within the 600-second default engine
  timeout. No fixed-loop generation, HF parity, ACLGraph, async scheduling, or
  W1-W7 benchmark result is claimed yet.
