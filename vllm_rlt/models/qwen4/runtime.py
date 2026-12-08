"""Hardware-neutral loop adapter configuration helpers for Qwen4."""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger


try:
    from vllm.forward_context import get_forward_context as _vllm_get_forward_context
except ImportError:
    _vllm_get_forward_context = None

logger = init_logger(__name__)


def _resolve_forward_context_query_start_loc() -> Optional[torch.Tensor]:
    """Read vLLM V1 ``query_start_loc`` from ``vllm.forward_context`` when active."""
    fc_mod = sys.modules.get("vllm.forward_context")
    fn = getattr(fc_mod, "get_forward_context", None) if fc_mod is not None else _vllm_get_forward_context
    if fn is None:
        return None
    try:
        ctx = fn()
    except Exception:
        return None
    if ctx is None:
        return None
    qsl = getattr(ctx, "query_start_loc", None)
    if isinstance(qsl, torch.Tensor):
        return qsl
    attn_meta = getattr(ctx, "attn_metadata", None)
    if isinstance(attn_meta, dict):
        for meta in attn_meta.values():
            qsl = getattr(meta, "query_start_loc", None)
            if isinstance(qsl, torch.Tensor):
                return qsl
    elif attn_meta is not None:
        qsl = getattr(attn_meta, "query_start_loc", None)
        if isinstance(qsl, torch.Tensor):
            return qsl
    return None


@dataclass
class LoopedRuntimeConfig:
    ckpt_path: Optional[str] = None
    num_passes: int = 3
    core_start: int = 24
    core_end: int = 40
    mode: str = "gated_workspace"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"
    coda_lora_rank: int = 16
    coda_lora_layers: int = 12
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    t_max: Optional[int] = None
    clamp_pass_idx: Optional[int] = None
    loop_cd_omega: float = 0.15
    loop_cd_ref: str = "prev"        # "prev" (m_{T-2}) | "first" (m_0)
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True
    loop_cd_outlier_thresh: float = 0.0
    riccati_rho_guard: float = 0.0
    think_start_token_id: Optional[int] = None
    think_end_token_id: Optional[int] = None
    delta_rms_match: bool = False
    control_t1: bool = False


def _effective_max_slot(loop_cfg: LoopedRuntimeConfig) -> Optional[int]:
    max_slot: Optional[int] = (
        max(0, int(loop_cfg.t_max) - 2)
        if (loop_cfg.t_max is not None and int(loop_cfg.t_max) >= 2)
        else None
    )
    if loop_cfg.clamp_pass_idx is not None:
        clamp_cap = max(0, int(loop_cfg.clamp_pass_idx))
        max_slot = clamp_cap if max_slot is None else min(max_slot, clamp_cap)
    return max_slot


def _parse_optional_int_env(name: str, fallback: Optional[int] = None) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if raw:
        return int(raw)
    return fallback


DEFAULT_HF_ADAPTER_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
_HF_VARIANT_PATHS = {
    "auto": ("ckpt_best_alesha_v3.safetensors", "ckpt_best_alesha_v3.json"),
    "v3": ("ckpt_best_alesha_v3.safetensors", "ckpt_best_alesha_v3.json"),
    "v2": ("ckpt_best.safetensors", "ckpt_best.json"),
}


def resolve_adapter_checkpoint(ckpt_spec: Optional[str]) -> Optional[str]:
    """Resolve `VLLM_LOOPED_CKPT` (local path, 'v3.1'/'v3' shorthand, 'org/repo:file',
    or None -> auto-download `v3.1/ckpt_200.safetensors` from HuggingFace Hub unless offline).
    """
    raw = (ckpt_spec or "").strip()
    if raw.lower() in ("none", "zero", "off", "false", "0"):
        return None
    if not raw:
        if (
            os.environ.get("HF_HUB_OFFLINE") == "1"
            or os.environ.get("VLLM_LOOPED_NO_AUTO_DOWNLOAD") == "1"
        ):
            return None
        raw = "auto"

    cand = Path(raw).expanduser()
    if cand.is_file():
        return str(cand.resolve())

    repo_id: Optional[str] = None
    ckpt_rel: Optional[str] = None
    meta_rel: Optional[str] = None
    if raw in _HF_VARIANT_PATHS:
        repo_id = os.environ.get("VLLM_LOOPED_HF_REPO", DEFAULT_HF_ADAPTER_REPO)
        ckpt_rel, meta_rel = _HF_VARIANT_PATHS[raw]
    elif raw == DEFAULT_HF_ADAPTER_REPO:
        repo_id = DEFAULT_HF_ADAPTER_REPO
        ckpt_rel, meta_rel = _HF_VARIANT_PATHS["v3.1"]
    elif ":" in raw and not cand.exists():
        repo_id, ckpt_rel = raw.split(":", 1)
        if ckpt_rel.endswith(".safetensors"):
            meta_rel = ckpt_rel[: -len(".safetensors")] + ".json"

    if repo_id and ckpt_rel:
        from huggingface_hub import hf_hub_download

        logger.info("Fetching Looped Qwen4 adapter %s:%s from HuggingFace Hub...", repo_id, ckpt_rel)
        local_ckpt = hf_hub_download(repo_id=repo_id, filename=ckpt_rel)
        if meta_rel:
            try:
                hf_hub_download(repo_id=repo_id, filename=meta_rel)
            except Exception:
                pass
        return local_ckpt

    return raw


def resolve_loop_config(
    vllm_config: VllmConfig,
    *,
    default_core_start: int = 24,
    default_core_end: int = 40,
    default_coda_lora_layers: int = 12,
    auto_download_default: bool = True,
) -> LoopedRuntimeConfig:
    hf_cfg = vllm_config.model_config.hf_config
    text_cfg = vllm_config.model_config.hf_text_config
    raw = (
        getattr(hf_cfg, "looped_qwen", None)
        or getattr(text_cfg, "looped_qwen", None)
        or {}
    )
    if not isinstance(raw, dict):
        raw = dict(raw)

    raw_ckpt = os.environ.get("VLLM_LOOPED_CKPT") or raw.get("ckpt_path")
    if raw_ckpt is None and not auto_download_default:
        ckpt_path = None
    else:
        ckpt_path = resolve_adapter_checkpoint(raw_ckpt)

    meta: dict = {}
    if ckpt_path:
        mp = Path(ckpt_path).with_suffix(".json")
        if mp.exists():
            meta = json.loads(mp.read_text())
    lc = dict(meta.get("loop_config", meta))
    lc.update({k: v for k, v in raw.items() if k != "ckpt_path"})

    env_ctrl = os.environ.get("VLLM_LOOPED_CONTROL_T1", "").strip()
    control_t1 = (
        (env_ctrl.lower() in ("1", "true", "yes", "on"))
        if env_ctrl
        else bool(lc.get("control_t1", False))
    )
    env_drms = os.environ.get("VLLM_LOOPED_DELTA_RMS_MATCH", "").strip()
    delta_rms_match = (
        (env_drms.lower() not in ("0", "false", "no", "off"))
        if env_drms
        else bool(lc.get("delta_rms_match", False))
    )

    env_t = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
    if control_t1:
        num_passes = 1
    elif env_t:
        num_passes = int(env_t)
    elif "num_passes" in raw:
        num_passes = int(raw["num_passes"])
    else:
        num_passes = 3

    env_omega = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
    if env_omega:
        cd_omega = float(env_omega)
    elif "loop_cd_omega" in raw:
        cd_omega = float(raw["loop_cd_omega"])
    elif "loop_cd_omega" in meta.get("loop_config", meta):
        cd_omega = float(lc["loop_cd_omega"])
    else:
        cd_omega = 0.15 if num_passes >= 3 else 0.0

    cd_ref = os.environ.get("VLLM_LOOPED_CD_REF", "").strip() or str(lc.get("loop_cd_ref", "prev"))
    env_rms = os.environ.get("VLLM_LOOPED_CD_RMS_MATCH", "").strip()
    cd_rms = (env_rms not in ("0", "false", "False")) if env_rms else bool(lc.get("loop_cd_rms_match", True))

    raw_tmax = meta.get("T_max", lc.get("T_max", lc.get("t_max")))
    t_max = int(raw_tmax) if raw_tmax is not None else None
    raw_clamp = _parse_optional_int_env(
        "VLLM_LOOPED_CLAMP_PASS_IDX",
        int(lc["clamp_pass_idx"]) if lc.get("clamp_pass_idx") is not None else None,
    )
    clamp_pass_idx = max(0, int(raw_clamp)) if raw_clamp is not None else None

    env_think = os.environ.get("VLLM_LOOPED_THINKING", "").strip()
    if env_think:
        cd_thinking = env_think.lower() not in ("0", "false", "no", "off")
    else:
        cd_thinking = bool(lc.get("loop_cd_thinking", lc.get("thinking", True)))

    env_outlier = os.environ.get("VLLM_LOOPED_CD_OUTLIER_THRESH", "").strip()
    outlier_thresh = (
        float(env_outlier)
        if env_outlier
        else float(lc.get("loop_cd_outlier_thresh", 0.0))
    )
    env_riccati = os.environ.get("VLLM_LOOPED_RICCATI_RHO_GUARD", "").strip()
    riccati_rho = (
        float(env_riccati)
        if env_riccati
        else float(lc.get("riccati_rho_guard", 0.0))
    )
    think_start_id = _parse_optional_int_env(
        "VLLM_LOOPED_THINK_START_ID",
        int(lc["think_start_token_id"]) if lc.get("think_start_token_id") is not None else None,
    )
    think_end_id = _parse_optional_int_env(
        "VLLM_LOOPED_THINK_END_ID",
        int(lc["think_end_token_id"]) if lc.get("think_end_token_id") is not None else None,
    )
    for fname, fval in (
        ("loop_cd_omega", cd_omega),
        ("loop_cd_outlier_thresh", outlier_thresh),
        ("riccati_rho_guard", riccati_rho),
    ):
        if not math.isfinite(fval):
            raise ValueError(f"{fname} must be finite, got {fval!r}")

    return LoopedRuntimeConfig(
        ckpt_path=ckpt_path,
        num_passes=num_passes,
        core_start=int(lc.get("core_start", default_core_start)),
        core_end=int(lc.get("core_end", default_core_end)),
        mode=str(lc.get("mode", "gated_workspace")),
        mixer_rank=int(lc.get("mixer_rank", 128)),
        entry_rank=int(lc.get("entry_rank", lc.get("mixer_rank", 128))),
        lora_rank=int(lc.get("lora_rank", 16)),
        lora_alpha=float(lc.get("lora_alpha", 32.0)),
        lora_targets=str(lc.get("lora_targets", "routing_and_out")),
        coda_lora_rank=int(lc.get("coda_lora_rank", 16)),
        coda_lora_layers=int(lc.get("coda_lora_layers", default_coda_lora_layers)),
        per_pass_conditioning=bool(lc.get("per_pass_conditioning", True)),
        fp32_lora_eval=bool(lc.get("fp32_lora_eval", False)),
        t_max=t_max,
        clamp_pass_idx=clamp_pass_idx,
        loop_cd_omega=cd_omega,
        loop_cd_ref=cd_ref,
        loop_cd_rms_match=cd_rms,
        loop_cd_thinking=cd_thinking,
        loop_cd_outlier_thresh=outlier_thresh,
        riccati_rho_guard=riccati_rho,
        think_start_token_id=think_start_id,
        think_end_token_id=think_end_id,
        delta_rms_match=delta_rms_match,
        control_t1=control_t1,
    )


def refresh_loop_cfg_from_ckpt_json(
    loop_cfg: LoopedRuntimeConfig,
    ckpt_path: str,
    *,
    defaults: Optional[LoopedRuntimeConfig] = None,
) -> float:
    """Reload sibling `.json` adapter metadata into `loop_cfg` atomically without retaining stale overrides."""
    base = defaults or LoopedRuntimeConfig(
        num_passes=loop_cfg.num_passes,
        loop_cd_omega=0.15 if loop_cfg.num_passes >= 3 else 0.0,
    )
    mp = Path(ckpt_path).with_suffix(".json")
    meta: dict = json.loads(mp.read_text()) if mp.is_file() else {}
    lc = dict(meta.get("loop_config", meta)) if meta else {}

    staged = replace(loop_cfg)
    staged.lora_alpha = float(lc.get("lora_alpha", base.lora_alpha))
    staged.per_pass_conditioning = bool(lc.get("per_pass_conditioning", base.per_pass_conditioning))
    staged.fp32_lora_eval = bool(lc.get("fp32_lora_eval", base.fp32_lora_eval))
    env_drms = os.environ.get("VLLM_LOOPED_DELTA_RMS_MATCH", "").strip()
    staged.delta_rms_match = (
        (env_drms.lower() not in ("0", "false", "no", "off"))
        if env_drms
        else bool(lc.get("delta_rms_match", False))
    )
    raw_tmax = meta.get("T_max", lc.get("T_max", lc.get("t_max")))
    staged.t_max = int(raw_tmax) if raw_tmax is not None else (int(base.t_max) if base.t_max is not None else None)

    raw_clamp = _parse_optional_int_env(
        "VLLM_LOOPED_CLAMP_PASS_IDX",
        int(lc["clamp_pass_idx"]) if lc.get("clamp_pass_idx") is not None else base.clamp_pass_idx,
    )
    staged.clamp_pass_idx = max(0, int(raw_clamp)) if raw_clamp is not None else None

    env_ref = os.environ.get("VLLM_LOOPED_CD_REF", "").strip()
    staged.loop_cd_ref = env_ref if env_ref else str(lc.get("loop_cd_ref", base.loop_cd_ref))

    env_rms = os.environ.get("VLLM_LOOPED_CD_RMS_MATCH", "").strip()
    staged.loop_cd_rms_match = (
        (env_rms not in ("0", "false", "False"))
        if env_rms
        else bool(lc.get("loop_cd_rms_match", base.loop_cd_rms_match))
    )

    env_omega = os.environ.get("VLLM_LOOPED_CD_OMEGA", "").strip()
    if env_omega:
        staged.loop_cd_omega = float(env_omega)
    elif "loop_cd_omega" in meta:
        staged.loop_cd_omega = float(meta["loop_cd_omega"])
    elif "loop_cd_omega" in lc:
        staged.loop_cd_omega = float(lc["loop_cd_omega"])
    else:
        staged.loop_cd_omega = float(base.loop_cd_omega)

    env_think = os.environ.get("VLLM_LOOPED_THINKING", "").strip()
    if env_think:
        staged.loop_cd_thinking = env_think.lower() not in ("0", "false", "no", "off")
    elif "loop_cd_thinking" in lc or "thinking" in lc:
        staged.loop_cd_thinking = bool(lc.get("loop_cd_thinking", lc.get("thinking")))
    elif "loop_cd_thinking" in meta:
        staged.loop_cd_thinking = bool(meta["loop_cd_thinking"])
    else:
        staged.loop_cd_thinking = bool(base.loop_cd_thinking)

    env_outlier = os.environ.get("VLLM_LOOPED_CD_OUTLIER_THRESH", "").strip()
    if env_outlier:
        staged.loop_cd_outlier_thresh = float(env_outlier)
    elif "loop_cd_outlier_thresh" in lc:
        staged.loop_cd_outlier_thresh = float(lc["loop_cd_outlier_thresh"])
    elif "loop_cd_outlier_thresh" in meta:
        staged.loop_cd_outlier_thresh = float(meta["loop_cd_outlier_thresh"])
    else:
        staged.loop_cd_outlier_thresh = float(base.loop_cd_outlier_thresh)

    env_riccati = os.environ.get("VLLM_LOOPED_RICCATI_RHO_GUARD", "").strip()
    if env_riccati:
        staged.riccati_rho_guard = float(env_riccati)
    elif "riccati_rho_guard" in lc:
        staged.riccati_rho_guard = float(lc["riccati_rho_guard"])
    elif "riccati_rho_guard" in meta:
        staged.riccati_rho_guard = float(meta["riccati_rho_guard"])
    else:
        staged.riccati_rho_guard = float(base.riccati_rho_guard)

    staged.think_start_token_id = _parse_optional_int_env(
        "VLLM_LOOPED_THINK_START_ID",
        int(lc["think_start_token_id"]) if lc.get("think_start_token_id") is not None else base.think_start_token_id,
    )
    staged.think_end_token_id = _parse_optional_int_env(
        "VLLM_LOOPED_THINK_END_ID",
        int(lc["think_end_token_id"]) if lc.get("think_end_token_id") is not None else base.think_end_token_id,
    )

    for fname, fval in (
        ("loop_cd_omega", staged.loop_cd_omega),
        ("loop_cd_outlier_thresh", staged.loop_cd_outlier_thresh),
        ("riccati_rho_guard", staged.riccati_rho_guard),
    ):
        if not math.isfinite(fval):
            raise ValueError(f"{fname} must be finite, got {fval!r}")

    for f in fields(LoopedRuntimeConfig):
        setattr(loop_cfg, f.name, getattr(staged, f.name))
    return float(loop_cfg.loop_cd_omega)


_KV_SCALE_ATTRS: Tuple[str, ...] = (
    "k_scale",
    "v_scale",
    "q_scale",
    "_k_scale",
    "_v_scale",
    "_q_scale",
    "_k_scale_float",
    "_v_scale_float",
    "_q_scale_float",
)


@torch.no_grad()
def propagate_loop_pass_kv_scales(
    base_layers: Sequence[nn.Module] | nn.ModuleList,
    loop_pass_layers: Sequence[nn.Module] | nn.ModuleList,
    core_start: int,
    core_end: int,
) -> int:
    """Copy calibrated FP8 KV-cache scales (`k_scale`/`v_scale`/`_k_scale`/`_v_scale`)
    from Pass 0's attention submodules onto every extra-pass `Attention` submodule
    before `process_weights_after_loading()` runs.
    """
    n_copied = 0
    for pass_layers in loop_pass_layers:
        for i in range(core_end - core_start):
            src_layer = base_layers[core_start + i]
            dst_layer = pass_layers[i]
            src_sa = getattr(src_layer, "self_attn", None)
            dst_sa = getattr(dst_layer, "self_attn", None)
            if src_sa is None or dst_sa is None:
                continue
            pairs = [(src_sa, dst_sa)]
            src_attn = getattr(src_sa, "attn", None)
            dst_attn = getattr(dst_sa, "attn", None)
            if src_attn is not None and dst_attn is not None:
                pairs.append((src_attn, dst_attn))
            src_idx = getattr(src_sa, "indexer", None)
            dst_idx = getattr(dst_sa, "indexer", None)
            if src_idx is not None and dst_idx is not None:
                pairs.append((src_idx, dst_idx))
            for s_obj, d_obj in pairs:
                for attr in _KV_SCALE_ATTRS:
                    if not (hasattr(s_obj, attr) and hasattr(d_obj, attr)):
                        continue
                    s_val = getattr(s_obj, attr)
                    d_val = getattr(d_obj, attr)
                    if isinstance(s_val, torch.Tensor) and isinstance(d_val, torch.Tensor):
                        if s_val.shape == d_val.shape and not s_val.is_meta and not d_val.is_meta:
                            d_val.copy_(s_val.to(device=d_val.device, dtype=d_val.dtype))
                            n_copied += 1
                    elif isinstance(s_val, (int, float)) and s_val is not None:
                        setattr(d_obj, attr, s_val)
                        n_copied += 1
    return n_copied


def check_vllm_loop_compilation_config(vllm_config: Any, model_name: str) -> None:
    """Validate vLLM compilation/CUDAGraph settings (`mode=0` + `FULL_DECODE_ONLY` recommended).

    When `VLLM_LOOPED_STRICT_CUDAGRAPH=1` is set (matching `dsv41_loop`), fails fast in `<1s`
    before weight loading if TorchDynamo (`mode != 0`) is left active without `enforce_eager`.
    """
    enforce_eager = bool(getattr(getattr(vllm_config, "model_config", None), "enforce_eager", False))
    if enforce_eager:
        return
    comp_cfg = getattr(vllm_config, "compilation_config", None)
    if comp_cfg is None:
        return
    comp_mode = getattr(comp_cfg, "mode", getattr(comp_cfg, "level", 0))
    try:
        comp_mode_int = int(comp_mode)
    except (TypeError, ValueError):
        comp_mode_int = 0
    cg_mode = str(getattr(comp_cfg, "cudagraph_mode", "NONE")).split(".")[-1].upper()
    strict = os.environ.get("VLLM_LOOPED_STRICT_CUDAGRAPH", "0").strip().lower() in ("1", "true", "yes")
    if comp_mode_int != 0 or cg_mode not in ("NONE", "0", "FULL_DECODE_ONLY", "FULL", "PIECEWISE", "FULL_AND_PIECEWISE"):
        msg = (
            f"{model_name}: for fastest startup and full decode CUDA graphs across T passes, launch with "
            f"--compilation-config '{{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}}' "
            f"(got mode={comp_mode!r}, cudagraph_mode={cg_mode!r})."
        )
        if strict and (comp_mode_int != 0 or cg_mode not in ("NONE", "0", "FULL_DECODE_ONLY", "FULL")):
            raise RuntimeError(msg)
        logger.info("%s", msg)


def validate_loop_cd_buffers(
    model: nn.Module,
    dev: torch.device,
    *,
    topology_frozen: bool,
    loop_cfg: Optional[LoopedRuntimeConfig] = None,
) -> None:
    """Validate ``cd_omega_buf`` / ``cd_thinking_buf`` device compatibility and finiteness prior to commit."""
    if loop_cfg is not None:
        omega_val = float(loop_cfg.loop_cd_omega)
        if not math.isfinite(omega_val):
            raise ValueError(f"loop_cd_omega must be finite, got {loop_cfg.loop_cd_omega!r}")
    for name in ("cd_omega_buf", "cd_thinking_buf"):
        buf = getattr(model, name)
        if (not buf.is_meta) and buf.device != dev and topology_frozen:
            raise RuntimeError(
                f"Cannot relocate {name} from {buf.device} to {dev} after topology freeze"
            )


def sync_loop_cd_buffers(
    model: nn.Module,
    loop_cfg: LoopedRuntimeConfig,
    dev: torch.device,
    *,
    topology_frozen: bool,
) -> None:
    """Sync ``cd_omega_buf`` and ``cd_thinking_buf`` onto ``dev`` in-place once allocated."""
    validate_loop_cd_buffers(model, dev, topology_frozen=topology_frozen, loop_cfg=loop_cfg)
    buf_specs = (
        ("cd_omega_buf", float(loop_cfg.loop_cd_omega)),
        ("cd_thinking_buf", 1.0 if loop_cfg.loop_cd_thinking else 0.0),
    )
    for name, val in buf_specs:
        buf = getattr(model, name)
        if buf.is_meta:
            model.register_buffer(name, torch.tensor([val], dtype=torch.float32, device=dev), persistent=False)
        elif buf.device != dev:
            model.register_buffer(name, buf.to(device=dev, dtype=torch.float32), persistent=False)
            getattr(model, name).fill_(val)
        else:
            buf.fill_(val)


