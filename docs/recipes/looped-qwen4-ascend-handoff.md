# Looped Qwen4 Ascend Handoff

This is the pause-point record for RFC #236. It is intended to let a new
session resume the Ascend 910B3 work without reconstructing the previous
validation history.

## 1. Task and branch

- Goal: finish `Looped Qwen4-35B-A3B` validation on Ascend 910B3 with
  vLLM-Ascend, close the long-context ACLGraph gate, and complete RFC #236
  W1-W7 fixed-loop measurements.
- Repository: `/data/disk/lh/vllm-rlt`
- Branch: `feat/ascend-looped-qwen4`
- Baseline before this handoff commit: `310cd41`
- Persistent handoff archive: `/data/disk/lh/rfc236-looped-qwen4-handoff-20261213`
- Archive checksums: `diagnostics/SHA256SUMS` and `RAW-SHA256SUMS`

Commit path from integration to the current pause point:

1. `bb910c2` through `1baf4f3` integrated the loop model and preserved the
   native Qwen4 forward metadata.
2. `8fb2b1d`, `2b3c076`, and `eaa0fb3` fixed full-forward state advancement,
   1152-token prefill alignment, and its unit coverage.
3. `9166389` kept the collapsed prefill window open for mixed batches.
4. `068a70e` briefly serialized adapter admission. `db4f53e` removed that
   workaround.
5. `981322c` and `5331be4` recorded the ACLGraph and long-context gates.
6. `76d1a80` fixed the real concurrent admission deadlock.
7. `310cd41` recorded the Stage 4 baseline and known device limits.

The handoff document itself is the next commit after `310cd41`.

## 2. Environment and commands

The host has eight 910B3 devices on the A2 lane. Run `npu-smi info` before
every start and choose two cards with no process and no unexpected HBM usage.
Do not assume cards 4 and 5. Do not use `--net=host`. The working setup uses
Docker's default bridge network and runs the client benchmark through
`docker exec` inside the server container.

```bash
export REPO_ROOT=/data/disk/lh/vllm-rlt
export MODEL=/data/disk/lh/models/Qwen4-35B-A3B
export LOOP_ADAPTER=/data/disk/lh/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors
export QWEN4_CACHE=/data/disk/lh/rlt-cache/qwen4-cann930
export NPU_A=0
export NPU_B=1
npu-smi info
```

Use `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`. The image contains CANN
9.3.0.P253, torch-npu 2.10.0.post7, vLLM, and the matching FLA NPU A2
package. Keep all compilation paths on the persistent cache. In particular,
`TORCH_EXTENSIONS_DIR` is required for LightningIndexer and related C++
extensions.

```bash
docker run --rm --name rlt-looped-qwen4-cann930 --privileged --shm-size=128g \
  --device /dev/davinci${NPU_A} --device /dev/davinci${NPU_B} \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v "$MODEL":/models/Qwen4-35B-A3B:ro \
  -v "$(dirname "$LOOP_ADAPTER")":/models/Looped-Qwen4-35B-A3B:ro \
  -v "$QWEN4_CACHE":/cache \
  -v "$REPO_ROOT":/workspace/vllm-rlt \
  -e ASCEND_RT_VISIBLE_DEVICES=${NPU_A},${NPU_B} \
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
  quay.io/ascend/vllm-ascend:qwen4-35b-a3b bash -lc '
    git config --global --add safe.directory /workspace/vllm-rlt
    pip install --no-deps --no-build-isolation -e /workspace/vllm-rlt
    exec sleep infinity
  '
```

Run the serving process with `docker exec` inside that long-lived container.
Use native vLLM for Group A:

```bash
docker exec rlt-looped-qwen4-cann930 bash -lc '
vllm serve /models/Qwen4-35B-A3B --served-model-name qwen4 \
  --trust-remote-code --language-model-only --dtype bfloat16 \
  --tensor-parallel-size 2 --generation-config vllm \
  --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 32
'
```

Use RLT T=1 for Group B1. Leave `VLLM_LOOPED_CKPT` unset and set the control
flag before starting the process:

```bash
docker exec rlt-looped-qwen4-cann930 bash -lc '
export VLLM_LOOPED_CONTROL_T1=1
unset VLLM_LOOPED_CKPT
vllm-rlt serve /models/Qwen4-35B-A3B --served-model-name qwen4 \
  --trust-remote-code --language-model-only --dtype bfloat16 \
  --tensor-parallel-size 2 --generation-config vllm \
  --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 32
'
```

Use RLT T=3 for Group B2. Leave the control flag unset and set the real
adapter path:

```bash
docker exec rlt-looped-qwen4-cann930 bash -lc '
unset VLLM_LOOPED_CONTROL_T1
export VLLM_LOOPED_CKPT=/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors
vllm-rlt serve /models/Qwen4-35B-A3B --served-model-name qwen4 \
  --trust-remote-code --language-model-only --dtype bfloat16 \
  --tensor-parallel-size 2 --generation-config vllm \
  --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 32
'
```

For the Stage 3 gate, omit `--enforce-eager` and `--no-async-scheduling`.
The short matrix uses `--max-model-len 4096`, `--max-num-batched-tokens 512`,
and `--max-num-seqs 8`:

```bash
python benchmarks/qwen4_ascend_matrix.py --base-url http://127.0.0.1:8000 \
  --model qwen4 --concurrency 1 --output artifacts/qwen4-serial.json
python benchmarks/qwen4_ascend_matrix.py --base-url http://127.0.0.1:8000 \
  --model qwen4 --concurrency 4 --output artifacts/qwen4-concurrency4.json
```

Run Stage 4 from inside the container. The client must use the served model
name and the Qwen4 tokenizer mode:

```bash
cd /workspace/vllm-rlt
export RLT_BENCH_MODEL_NAME=qwen4
export RLT_BENCH_TOKENIZER_MODE=auto
export RLT_BENCH_OUTPUT=bench-results/qwen4-t1
for w in W1 W2 W3 W4 W5 W6 W7; do
  bash benchmarks/run-serving.sh "$w" rlt-full http://127.0.0.1:8000 /models/Qwen4-35B-A3B
done
```

For W6 and W7, also set
`RLT_SHAREGPT_PATH=/workspace/vllm-rlt/stage4-sharegpt-qwen.json`.
Use separate output directories for native, T=1, and T=3. The script runs
three repetitions and saves detailed per-request JSON.

## 3. Architecture decisions and rejected paths

- On NPU, the default is collapsed single-CORE `full_forward`. Layer 13 GDN
  state diverges when the loop is split across physical Core/Coda forwards.
  `VLLM_LOOPED_ASCEND_PHYSICAL_STAGED=1` remains available as an experimental
  comparison mode and is expected to fail the exact T=1 identity gate.
- Full-forward chunked prefill uses `cache_hit_alignment_tokens=1152`. A
  2212-token prompt must split as `512, 512, 128, 512, 512, 36`.
- The admission fix has two parts. The first selected request passes
  `has_scheduled_reqs=False`, avoiding an empty-dispatch watermark rejection.
  Each dispatch calls `kv_cache_manager.new_step_starts()`, clearing Qwen4
  Mamba `cached_blocks_this_step` state before prefix admission.
- Never restore `active_limit = 1` or `_serialize_full_forward_adapter`.
  That serialized every request, including `VLLM_LOOPED_CKPT=none`, and would
  destroy W2/W4/W5/W6/W7 throughput.
- The true T=1 control requires `VLLM_LOOPED_CONTROL_T1=1` with no adapter.
  The old zero-adapter recurrence run is not the control.
- CANN 9.3.0 exposes the native router operations
  `mm(out_dtype=torch.float32)` and `npu_moe_gating_top_k(renorm=1)`. The RLT
  compatibility layer falls back only after a recognized capability error.
  CANN 8.5.2 remains covered by the fallback path.
- If a future W3/W4 run raises `--max-num-batched-tokens` above 1152, inspect
  the `cache_alignment > self.prefill_chunk_size` condition in
  `vllm_rlt/core/scheduler.py` before trusting the result.

## 4. Completed validation and baselines

Stage 1 registration and adapter metadata checks passed. Stage 2 RLT T=3
Eager with the real adapter passed serial and concurrency 4. Stage 3 native,
RLT T=1 true control, and RLT T=3 all returned finite replacement-free output
under ACLGraph. Logs showed `FULL_AND_PIECEWISE` and active ACLGraph replay.
The true-control `chunked_long` text, first token, and top-5 logprobs matched
native exactly.

Latency values below are milliseconds. Raw JSON is in the persistent archive
under `bench-results/` and was also produced in the repository worktree during
the original run.

| Arm | W | Output tok/s | TTFT P50/P95 | TPOT P50/P95 |
| --- | --- | ---: | ---: | ---: |
| Native | W1 | 51.325 | 292.167/346.697 | 17.315/17.535 |
| Native | W2 | 830.289 | 564.266/673.984 | 34.001/34.048 |
| Native | W3 | 50.743 | 300.374/347.077 | 17.443/17.686 |
| Native | W4 | 654.168 | 1332.373/1914.563 | 37.077/41.325 |
| Native | W5 | 299.326 | 1069.682/1513.866 | 24.828/26.061 |
| RLT T=1 | W1 | 24.764 | 273.859/294.830 | 39.478/41.428 |
| RLT T=1 | W2 | 474.179 | 617.885/711.989 | 63.007/63.063 |
| RLT T=1 | W3 | 22.964 | 363.436/383.630 | 41.807/44.171 |
| RLT T=3 | W1 | 17.348 | 478.091/503.671 | 55.132/57.327 |
| RLT T=3 | W2 | 343.069 | 1076.594/1140.236 | 87.333/87.527 |
| RLT T=3 | W3 | 17.004 | 644.362/669.396 | 54.909/56.808 |
| RLT T=3 | W5 | 73.690 | 1176.483/1724.119 | 105.627/107.750 |
| RLT T=3 | W6 | 108.019 | 847.335/1261.358 | 69.331/72.706 |
| RLT T=3 | W7 | 201.598 | 1429.871/2184.564 | 153.679/155.883 |

Unfinished gates are explicit. RLT T=1 W4 failed at 0/64 on the 4096-token,
concurrency-32 path. RLT T=3 W4 also failed at 0/64. Native W6 reproduced an
Ascend AICore invalid-GM failure after 27/64 requests at concurrency 8, and
native W7 was not run after that engine exit. RLT T=3 W5, W6, and W7 were
rerun on a fresh service and completed all three repetitions.

## 5. Resume backlog

### P0: recover RLT T=1 throughput

The RLT T=1 engine is stable at concurrency 4 but only reaches 45% to 57% of
native throughput on W1-W3. Compare the decode path against native in this
order:

1. Confirm every decode step reaches ACLGraph replay and record capture size
   selection in both worker logs.
2. Profile `vllm_rlt/worker/input_batch.py` for per-step `index_copy_` and
   `async_tensor_h2d` work.
3. Profile `vllm_rlt/worker/model_runner.py` for
   `_uva_current_event.synchronize()` and any host-device synchronization that
   interrupts `async_scheduling`.
4. Compare `LoopAsyncScheduler` and upstream `AsyncScheduler` one-step
   dispatch overhead with the same capture sizes.

The target is Group B1 throughput at least 0.95 of Group A while preserving
the exact T=1 token gate.

### P1: close long-context device failures

Reproduce RLT W4 and native W6 with preserved logs. Compare ACLGraph capture
sizes, variable-length batches, and the worker input metadata around the first
failed request. Then complete three-run W1-W7 tables for all arms. Keep the
invalid-GM artifact and test the pinned ASCII ShareGPT subset separately.

### P2: RFC and recipe cleanup

Replace remaining host-local paths in `docs/recipes/looped-qwen4-ascend.md`
with variables, prepare the RFC #236 pull request, and update the RFC status
with the P0 and P1 results.

## 6. Quick resume checklist

1. `cd /data/disk/lh/vllm-rlt`, run `git log -n 8 --oneline`, and verify the
   handoff archive with `sha256sum -c` against its two checksum files.
2. Run `npu-smi info`, select two genuinely free cards, and start the official
   container with the cache and `TORCH_EXTENSIONS_DIR` mounts above.
3. Run the Stage 3 T=1 true-control serial and concurrency-4 matrix without
   eager or async-disable flags. Confirm `FULL_AND_PIECEWISE`, active replay,
   three HTTP 200 responses, and `Waiting: 0`.
4. Start the P0 profile on one W1 decode batch and inspect replay, H2D, UVA
   synchronization, and scheduler-step timing before changing model logic.

All Qwen4 validation containers from this run are stopped. NPU 0-6 were free
at handoff. NPU 7 still has an unrelated external 7.7 GB process and should
not be selected until it is released.
