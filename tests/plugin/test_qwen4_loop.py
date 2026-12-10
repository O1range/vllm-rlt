from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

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
