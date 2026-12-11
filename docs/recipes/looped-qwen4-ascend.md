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

The host has eight Ascend 910B3 devices and CANN 8.5.2. The original
`rlt-qwen4-ascend` environment uses Python 3.11, PyTorch 2.9.0, and
torch-npu 2.9.0. The executable host environment is `rlt-qwen4-ascend210`,
with PyTorch 2.10.0, `torch-npu 2.10.0.post4`, vLLM 0.34.0, vLLM-Ascend PR
#24674, Triton-Ascend 3.6.0.post2, and FLA NPU A3 26.11.0.dev20261126.

The validated Qwen4 software stack is available in
`quay.io/ascend/vllm-ascend:qwen4-35b-a3b`. It contains CANN 9.3.0.P253,
torch-npu 2.10.0.post7, vLLM commit `65ada0c40`, vLLM-Ascend commit
`1557e5b95`, and FLA NPU A2 26.11.0.dev20261126. This is the A2 image used for
the host's 910B3 product line. The host Docker daemon has no registered
Ascend runtime, so the working invocation uses a privileged container with
the NPU device nodes and host driver directory mounted explicitly.

The vLLM-Ascend Qwen4 recipe classifies 910B and 910B3 as the A2 lane. The
host's standalone FLA NPU A3 wheel is therefore not the validated Qwen4
combination. The container supplies the matching FLA NPU A2 wheel.

The host does not provide an NVIDIA `libcuda.so.1`, so the RLT Ascend worker
keeps vLLM's CUDA allocator optional and uses the vLLM-Ascend NPU worker.

For this host, initialize CANN and the extracted NNAL/ATB package before
serving. The NNAL installer rejects the host's CANN ownership metadata, so the
ATB package is extracted into a user-owned directory and its environment is
sourced directly.

### Persistent compilation cache

The CANN 9.3.0 image compiles the Qwen4 custom operators, Triton kernels, and
the vLLM-Ascend ACLGraph on first startup. Keep these artifacts across
container restarts by mounting a host-owned cache directory and exporting the
following paths inside the container.

```bash
export QWEN4_CACHE=/data/disk/lh/rlt-cache/qwen4-cann930
mkdir -p "$QWEN4_CACHE"

export VLLM_CACHE_ROOT=/cache/vllm
export TRITON_HOME=/cache/triton-home
export TRITON_CACHE_DIR=/cache/triton
export TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor
export TORCH_EXTENSIONS_DIR=/cache/torch-extensions
export ASCEND_WORK_PATH=/cache/ascend/work
export ASCEND_CACHE_PATH=/cache/ascend/cache
export VLLM_ASCEND_BUILD_CACHE_DIR=/cache/vllm-ascend/csrc-build-cache
```

Add `-v "$QWEN4_CACHE":/cache` to the Docker command. vLLM stores
`torch_compile_cache` and AOT artifacts below `VLLM_CACHE_ROOT`. CANN stores
runtime compilation artifacts below `ASCEND_CACHE_PATH`, while
`VLLM_ASCEND_BUILD_CACHE_DIR` covers the vLLM-Ascend custom C++ build cache.
The same cache must be used with the same container software, model, SOC
version, and tensor-parallel configuration. `TORCH_EXTENSIONS_DIR` keeps
PyTorch C++ extensions such as LightningIndexer in the same persistent volume.

## Stage 1 registration smoke test

```bash
source /data/disk/lh/conda_env.sh
conda activate rlt-qwen4-ascend210
source /usr/local/Ascend/cann-8.5.2/set_env.sh
source /data/disk/lh/ascend/atb-extract-20261208/atb/set_env.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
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

The fixed-loop run below uses the validated Qwen4 container. It uses the
default Docker bridge network because the host HCCL setup does not provide a
working host-network interface configuration.

```bash
docker run --rm --name rlt-looped-qwen4-cann930 --privileged --shm-size=128g \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v "$MODEL":/models/Qwen4-35B-A3B:ro \
  -v "$(dirname "$LOOP_ADAPTER")":/models/Looped-Qwen4-35B-A3B:ro \
  -v "$QWEN4_CACHE":/cache \
  -v "$PWD":/workspace/vllm-rlt \
  -e ASCEND_RT_VISIBLE_DEVICES=4,5 \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TRITON_HOME=/cache/triton-home \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
  -e TORCH_EXTENSIONS_DIR=/cache/torch-extensions \
  -e ASCEND_WORK_PATH=/cache/ascend/work \
  -e ASCEND_CACHE_PATH=/cache/ascend/cache \
  -e VLLM_ASCEND_BUILD_CACHE_DIR=/cache/vllm-ascend/csrc-build-cache \
  -e SOC_VERSION=ascend910b3 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_LOOPED_CKPT=/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors \
  quay.io/ascend/vllm-ascend:qwen4-35b-a3b bash -lc '
    git config --global --add safe.directory /workspace/vllm-rlt
    pip install --no-deps --no-build-isolation -e /workspace/vllm-rlt
    vllm-rlt serve /models/Qwen4-35B-A3B \
      --served-model-name looped-qwen4 \
      --trust-remote-code \
      --language-model-only \
      --dtype bfloat16 \
      --tensor-parallel-size 2 \
      --enforce-eager \
      --no-async-scheduling \
      --max-model-len 64 \
      --max-num-seqs 1 \
      --max-num-batched-tokens 64
  '
```

The container starts with two free devices, loads the 35B checkpoint, and
finishes eager engine initialization in about 128 seconds after model load.
The first request compiles QSA/GBSA and related CANN extensions. Subsequent
requests reuse those compiled extensions.

The native router operators in the container were also called directly with
BF16 inputs. `torch.mm(..., out_dtype=torch.float32)` returned an FP32 tensor,
and `npu_moe_gating_top_k(..., renorm=1)` returned the expected top-k tensors.

## Current validation status

- Plugin registration, release-vLLM Qwen4 config conversion, loop geometry, and
  adapter metadata tests pass locally.
- The NPU worker loads both TP2 shards and completes Qwen4 hybrid KV-cache
  planning in eager mode. The container run uses 36 main/compressed owners,
  18 raw circular owners, and 6 total cache groups.
- The router compatibility patches first call the vLLM-Ascend native
  `mm(out_dtype=torch.float32)` and `npu_moe_gating_top_k(renorm=1)` paths.
  They switch to the local NPU fallbacks only after a recognized capability
  error. The host CANN 8.5.2 path remains covered while the CANN 9.3.0 image
  keeps the native fast paths available.
- The first fixed-loop Eager request completed on TP2 and returned four streamed
  tokens with `finish_reason=length`. A second request completed through the
  already compiled QSA/GBSA path.
- The native vLLM-Ascend control with the same container, TP2, Eager, and
  request limits also reached engine ready and returned four streamed tokens.
- The `query_start_loc` bridge hides vLLM-Ascend's extra FIA padding element
  when the loop runner uses the upstream eager input builder. The Coda path
  preserves the final block output and injection and calls Ascend's native
  `combine_and_mix` interface.

### Ascend stateful-attention execution

Qwen4's GDN and QSA state must be updated by one native model forward. The
Ascend adapter therefore executes the complete fixed loop in one scheduler
CORE step. This preserves the native vLLM-Ascend metadata, KV cache, PLE, and
Mamba state path without issuing empty Core/Coda receipts. The mode is selected
automatically by both `vllm-rlt serve` and offline `LLM(...)` on NPU. Set
`VLLM_LOOPED_ASCEND_PHYSICAL_STAGED=1` only to run the experimental split path.

Single-request `T=1` checks are greedy-identical to the native vLLM-Ascend
server. At `T=3`, zero-adapter recurrence and the real adapter can change the
continuation while preserving finite, coherent logits. The split path is kept
for comparison and currently fails the T=1 identity check because its
stateful GDN updates occur across separate physical forwards. Mixed-batch
`T=1` exact identity remains an open gate after the current prompt-tail fix.
Dynamic loop requests remain rejected while the scheduler uses the collapsed
fixed-loop layout.

- The CANN 9.3.0 container has been validated with `enforce_eager=False`,
  `async_scheduling=True`, native `FULL_AND_PIECEWISE` ACLGraph capture, and
  active ACLGraph replay. The native GDN, QSA, LightningIndexerV2, GBSA, and
  BLNHC paths are visible in the worker logs.
- The native Eager long-context control completes the 2212-token chunked
  prompt and four-request concurrent matrix. The RLT T=1 failure was traced to
  the final prompt chunk being submitted as a regular prefill row, which makes
  Ascend suppress its logits row. The collapsed scheduler now emits a native
  one-token prefill-as-decode tail.
- The collapsed RLT path now splits a chunked prompt's final token into the
  native Ascend prefill-as-decode form, advances the worker cursor before input
  preparation, and routes all collapsed rows through vLLM-Ascend's native input
  builder. A current CANN 9.3.0 Eager mixed matrix returns all three requests
  successfully. The fresh native and RLT T=1 mixed outputs still diverge after
  the first token, so the exact token gate and ACLGraph long-context matrix
  remain open. W1-W7 scripts are prepared but performance collection starts
  after that gate is green.
