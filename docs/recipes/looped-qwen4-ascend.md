# Looped Qwen4-35B-A3B on Ascend

This recipe tracks the Stage 1 integration and Stage 2 eager validation setup
for `sliderforthewin/Looped-Qwen4-35B-A3B` on vLLM-Ascend. The adapter uses
Prelude layers `0..11`, Core layers `12..27`, and Coda layers `28..39` with
three fixed Core passes by default.

## Artifacts

The base checkpoint and recurrence adapter are stored outside the repository.

```bash
export REPO_ROOT=/path/to/vllm-rlt
export MODEL=/path/to/models/Qwen4-35B-A3B
export LOOP_ADAPTER=/path/to/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors
export QWEN4_CACHE=/path/to/cache/qwen4-cann930
export CANN_ROOT=/usr/local/Ascend/cann-8.5.2
export ATB_ROOT=/path/to/atb-extract/atb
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
source /path/to/conda_env.sh
conda activate rlt-qwen4-ascend210
source "$CANN_ROOT/set_env.sh"
source "$ATB_ROOT/set_env.sh"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export SOC_VERSION=ascend910b3
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-8.5.2

python - <<'PY'
from vllm_rlt import plugin
plugin.register()

from vllm.transformers_utils.config import get_config

import os

config = get_config(os.environ["MODEL"], trust_remote_code=True)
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
  -v "$REPO_ROOT":/workspace/vllm-rlt \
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

## RFC #236 validation record

The following results were collected on 2026-12-12 with two idle 910B3
devices, TP2, `max-model-len=4096`, `max-num-batched-tokens=512`, and
`max-num-seqs=8`. Raw JSON and server logs are kept under
`artifacts/ascend-qwen4-rfc236-20261212/`.

| Gate | Mode | Serial | Concurrency 4 | Result |
| --- | --- | --- | --- | --- |
| Stage 2 | RLT T=3, Eager, real adapter | `stage2-t3-eager-final/serial.json` | `stage2-t3-eager-final/concurrency4-window4096.json` | pass, 3/3 HTTP 200, 64 tokens each |
| Stage 3 | native vLLM-Ascend, ACLGraph | `stage3-native-vllmgen/serial.json` | `stage3-native-vllmgen/concurrency4.json` | pass, replay active |
| Stage 3 | RLT T=1, ACLGraph | `/tmp/rfc236-rootcause/t1/serial.json` | `stage3-rlt-t1-acl-syncsched/concurrency4.json` | true-control parity pass; legacy zero-adapter row excluded |
| Stage 3 | RLT T=3, real adapter, ACLGraph | `stage3-rlt-t3-acl/serial.json` | `stage3-rlt-t3-acl/concurrency4-final.json` | pass, replay active |

All matrix rows were finite and replacement-free. The `chunked_long` rows
answered the 17-squared question with `289`. Native logs contain
`CUDAGraphMode.FULL_AND_PIECEWISE` and `ACL graph replay is active`.

The ACLGraph command uses the same flags for native and RLT. RLT keeps the
engine-level async switch enabled and selects the stable scheduler explicitly.

```bash
vllm-rlt serve "$MODEL" --served-model-name qwen4 \
  --trust-remote-code --language-model-only --dtype bfloat16 \
  --tensor-parallel-size 2 --generation-config vllm \
  --scheduler-cls vllm_rlt.core.scheduler.LoopScheduler \
  --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 8

python benchmarks/qwen4_ascend_matrix.py --base-url http://127.0.0.1:8000 \
  --model qwen4 --concurrency 1 --output artifacts/qwen4-serial.json
python benchmarks/qwen4_ascend_matrix.py --base-url http://127.0.0.1:8000 \
  --model qwen4 --concurrency 4 --output artifacts/qwen4-concurrency4.json
```

The mixed-batch wait was an admission-state bug, not an adapter serialization
requirement. RLT passed `has_scheduled_reqs=True` for the first KV admission,
which applied vLLM's waiting watermark even when the dispatch was empty. RLT
also failed to call `kv_cache_manager.new_step_starts()`. Qwen4's Mamba
managers consequently retained the previous dispatch's `cached_blocks_this_step`
hashes and rejected a later prefix hit forever. The scheduler now forwards the
per-dispatch watermark state and clears the per-dispatch Mamba state before
each admission. This keeps real concurrency enabled for both fixed-loop modes.

The root-cause validation used `VLLM_RLT_TRACE_STEPS=1` and the same
`LoopScheduler` and `LoopAsyncScheduler` classes used by the service. Both
completed the three-prompt ACLGraph matrix at `concurrency=4` with
`Running: 0`, `Waiting: 0`, and `Finished: 3`. The raw diagnostics are kept in
`/tmp/rfc236-rootcause` on the validation host.

For long-context ACLGraph validation, the true T=1 control is selected with
`VLLM_LOOPED_CONTROL_T1=1` and no adapter. Its `chunked_long` output and first
token top-5 logprobs match the native control exactly. The older
`stage3-rlt-t1-acl-final` row was a zero-adapter recurrence run and is not a
valid T=1 comparison. The mismatch was therefore a mode mismatch rather than
BF16 noise, prefix caching, capture size, or chunk boundaries.

Stage 4 uses the following common ACLGraph shape. The `--max-model-len=8192`
setting covers the 4096-token W3/W4 prompt and its 128-token output budget.

```bash
common=(--served-model-name qwen4 --trust-remote-code --language-model-only \
  --dtype bfloat16 --tensor-parallel-size 2 --generation-config vllm \
  --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 32)
vllm serve "$MODEL" "${common[@]}"                 # Group A
vllm-rlt serve "$MODEL" "${common[@]}"             # Group B1 or B2
```

The RLT control arm sets `VLLM_LOOPED_CONTROL_T1=1`. The real three-pass arm
sets `VLLM_LOOPED_CKPT="$LOOP_ADAPTER"`. For each server, run all workloads
with `bash benchmarks/run-serving.sh`. The script keeps three raw repetitions,
per-request detailed JSON, and TTFT/TPOT P50/P95 values.

The completed native Group A W1-W5 medians from
`bench-results/qwen4-native` are recorded below. Throughput is output tokens
per second and latency values are milliseconds.

| Workload | Output tok/s | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 | 51.325 | 292.167 | 346.697 | 17.315 | 17.535 |
| W2 | 830.289 | 564.266 | 673.984 | 34.001 | 34.048 |
| W3 | 50.743 | 300.374 | 347.077 | 17.443 | 17.686 |
| W4 | 654.168 | 1332.373 | 1914.563 | 37.077 | 41.325 |
| W5 | 299.326 | 1069.682 | 1513.866 | 24.828 | 26.061 |

The RLT T=1 control arm completed three repetitions for W1-W3 before the
ACLGraph engine failed at W4 concurrency 32. Its completed medians are below.

| Workload | Output tok/s | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 | 24.764 | 273.859 | 294.830 | 39.478 | 41.428 |
| W2 | 474.179 | 617.885 | 711.989 | 63.007 | 63.063 |
| W3 | 22.964 | 363.436 | 383.630 | 41.807 | 44.171 |

The corresponding raw files are in `bench-results/qwen4-t1`. The W4 first
repetition completed 0 of 64 requests and recorded the same Ascend device
execution failure class as the native high-concurrency path. No W4-W7 RLT
performance values are reported from that dead engine.

The RLT T=3 real-adapter arm completed three repetitions for W1-W3 and
W5-W7. Its medians are below. W4 stopped at its first repetition with 0 of 64
requests, so the W5-W7 rows here use separately restarted services where the
workload did not require the failed 4096-token/concurrency-32 path.

| Workload | Output tok/s | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 | 17.348 | 478.091 | 503.671 | 55.132 | 57.327 |
| W2 | 343.069 | 1076.594 | 1140.236 | 87.333 | 87.527 |
| W3 | 17.004 | 644.362 | 669.396 | 54.909 | 56.808 |
| W5 | 73.690 | 1176.483 | 1724.119 | 105.627 | 107.750 |
| W6 | 108.019 | 847.335 | 1261.358 | 69.331 | 72.706 |
| W7 | 201.598 | 1429.871 | 2184.564 | 153.679 | 155.883 |

The T=3 raw files are in `bench-results/qwen4-t3`. Group B1 T=1 remains an
engine-aligned control for token behavior, but its W1-W3 throughput is 48.3%,
57.1%, and 45.2% of native respectively, so it does not meet the RFC 0.95
throughput target.

Native W6 with the pinned ShareGPT data reached an Ascend AICore invalid-GM
error after 27 of 64 requests at concurrency 8. A filtered ASCII subset
reproduced the same device error after 28 requests, so this is a variable
length ACLGraph service limitation rather than a single prompt. The failed raw
JSON and server log are retained with the benchmark outputs. W6/W7 results
must not be interpreted as successful performance rows until that device path
is fixed. The T=3 real-adapter arm is recorded under
`bench-results/qwen4-t3`; its W6 and W7 runs completed all 64 requests in all
three repetitions.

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
stateful GDN updates occur across separate physical forwards. Mixed-batch T=1
outputs are finite and replacement-free in the ACLGraph matrix, and the true
control `chunked_long` first-token/top-5 row is identical to the native control.
The exact token gate passes for this true-control mode.
Dynamic loop requests remain rejected while the scheduler uses the collapsed
fixed-loop layout.

- The CANN 9.3.0 container has been validated with `enforce_eager=False`,
  `async_scheduling=True`, native `FULL_AND_PIECEWISE` ACLGraph capture, and
  active ACLGraph replay. The native GDN, QSA, LightningIndexerV2, GBSA, and
  BLNHC paths are visible in the worker logs.
- The native and RLT ACLGraph long-context matrices now return all three
  requests successfully without an admission serialization lock. The aligned
  prefill chunks for the 2212-token prompt are `512, 512, 128, 512, 512, 36`.
