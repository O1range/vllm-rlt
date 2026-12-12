from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopLayout


def test_qwen4_loop_layout_uses_fixed_three_pass_geometry(monkeypatch):
    import vllm_rlt.core.loop_types as loop_types

    monkeypatch.setattr(loop_types, "_current_platform", SimpleNamespace(device_type="cuda"))
    text = SimpleNamespace(
        model_type="qwen4_moe_text",
        num_hidden_layers=40,
    )
    layout = LoopLayout.from_model_config(SimpleNamespace(hf_text_config=text))

    assert layout.num_loops == 3
    assert layout.has_prelude and layout.has_coda
    assert not layout.variable_depth


def test_qwen4_full_forward_layout_collapses_scheduler_steps(monkeypatch):
    import vllm_rlt.core.loop_types as loop_types

    monkeypatch.setattr(loop_types, "_current_platform", SimpleNamespace(device_type="npu"))
    text = SimpleNamespace(
        model_type="qwen4_moe_text",
        num_hidden_layers=40,
    )
    layout = LoopLayout.from_model_config(SimpleNamespace(hf_text_config=text))

    assert layout.full_forward
    assert layout.num_loops == 1
    assert not layout.has_prelude and not layout.has_coda


def test_qwen4_full_forward_prompt_tail_admits_decode(monkeypatch, scheduler_factory):
    import vllm_rlt.core.loop_types as loop_types

    monkeypatch.setattr(loop_types, "_current_platform", SimpleNamespace(device_type="npu"))
    monkeypatch.delenv("VLLM_LOOPED_ASCEND_PHYSICAL_STAGED", raising=False)
    text = SimpleNamespace(model_type="qwen4_moe_text", num_hidden_layers=40)
    scheduler = scheduler_factory(
        text_config=text,
        max_num_batched_tokens=4,
        max_model_len=32,
    )
    requested = request("qwen", prompt=list(range(8)), max_tokens=2)
    scheduler.add_request(requested)

    first = scheduler.schedule()
    assert first.op.value == "core"
    assert first.spans[0].prefill and not first.spans[0].sample
    complete(scheduler, first)

    tail = scheduler.schedule()
    assert tail.op.value == "core"
    assert tail.spans[0].prefill and tail.spans[0].sample
    complete(scheduler, tail)

    decode = scheduler.schedule()
    assert decode.op.value == "core"
    assert not decode.spans[0].prefill and decode.spans[0].sample


def test_qwen4_full_forward_prefill_honors_cache_alignment(monkeypatch, scheduler_factory):
    import vllm_rlt.core.loop_types as loop_types

    monkeypatch.setattr(loop_types, "_current_platform", SimpleNamespace(device_type="npu"))
    monkeypatch.delenv("VLLM_LOOPED_ASCEND_PHYSICAL_STAGED", raising=False)
    text = SimpleNamespace(model_type="qwen4_moe_text", num_hidden_layers=40)
    scheduler = scheduler_factory(
        text_config=text,
        max_num_batched_tokens=512,
        max_model_len=4096,
        num_kv_blocks=1024,
        cache_hit_alignment_tokens=1152,
    )
    requested = request("qwen", prompt=list(range(2212)), max_tokens=1)
    scheduler.add_request(requested)

    chunks = []
    for _ in range(6):
        plan = scheduler.schedule()
        assert plan.spans
        assert len(plan.spans) == 1
        span = plan.spans[0]
        chunks.append(span.token_count)
        complete(scheduler, plan)

    assert chunks == [512, 512, 128, 512, 512, 36]
    assert scheduler.get_num_unfinished_requests() == 0


def test_looped_qwen4_adapter_metadata_matches_model_geometry():
    metadata_path = Path("/data/disk/lh/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.json")
    if not metadata_path.is_file():
        pytest.skip("Looped Qwen4 adapter is not downloaded")

    metadata = json.loads(metadata_path.read_text())
    loop_config = metadata["loop_config"]

    assert (loop_config["core_start"], loop_config["core_end"]) == (12, 28)
    assert loop_config["num_passes"] == 3
    assert loop_config["hc_count"] == 4
    assert loop_config["mixer_layers"] == [15, 19, 23, 27]
    assert metadata["num_tensors"] == 46


def test_release_vllm_qwen4_moe_config_bridge():
    pytest.importorskip("vllm")
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_rlt.plugin import _register_qwen4_moe_config_bridge

    _register_qwen4_moe_config_bridge()
    assert "Qwen4MoeForConditionalGeneration" in MODELS_CONFIG_MAP
