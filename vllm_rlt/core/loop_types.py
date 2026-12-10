"""Work units exchanged between the loop scheduler and the model runner."""

import os
from dataclasses import dataclass
from enum import StrEnum

try:
    from vllm.platforms import current_platform as _current_platform
except Exception:
    _current_platform = None


def ascend_full_forward_enabled() -> bool:
    """Use one native Qwen4 forward on NPU unless physical staging is requested."""
    physical_staged = os.environ.get("VLLM_LOOPED_ASCEND_PHYSICAL_STAGED", "").strip().lower()
    if physical_staged in ("1", "true", "yes", "on"):
        return False
    try:
        return _current_platform is not None and _current_platform.device_type == "npu"
    except Exception:
        return False


class LoopOp(StrEnum):
    PRELUDE = "prelude"
    CORE = "core"
    CODA = "coda"


@dataclass(frozen=True, slots=True)
class LoopLayout:
    num_loops: int
    has_prelude: bool
    has_coda: bool
    variable_depth: bool
    early_exit: bool = False
    self_speculation: bool = False
    full_forward: bool = False

    @property
    def first_op(self) -> LoopOp:
        return LoopOp.PRELUDE if self.has_prelude else LoopOp.CORE

    @classmethod
    def from_model_config(cls, model_config) -> "LoopLayout":
        text = model_config.hf_text_config
        if text.model_type in {
            "qwen4_moe",
            "qwen4_moe_text",
            "qwen4_exp",
            "qwen4_exp_text",
        } and int(getattr(text, "num_hidden_layers", 0)) == 40:
            control_t1 = os.environ.get("VLLM_LOOPED_CONTROL_T1", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            configured_passes = int(getattr(text, "rlt_num_loop_passes", 3))
            env_passes = os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip()
            num_passes = 1 if control_t1 else int(env_passes) if env_passes else configured_passes
            if ascend_full_forward_enabled():
                return cls(1, False, False, False, full_forward=True)
            return cls(num_passes, True, True, False)
        if text.model_type == "ouro":
            return cls(text.total_ut_steps, False, False, True, early_exit=True)
        if text.model_type == "dory":
            return cls(
                text.n_recurrent_loops,
                text.n_input_layers > 0,
                text.n_output_layers > 0,
                False,
            )
        loop = getattr(text, "loop_config", None)
        if loop and hasattr(text, "num_loop_passes"):
            return cls(
                text.num_loop_passes,
                True,
                True,
                loop["is_varloop"],
                self_speculation=True,
            )
        raise ValueError(f"the rlt scheduler does not support model type {text.model_type!r}")


@dataclass(frozen=True, slots=True)
class LoopSpan:
    """A contiguous range of token positions at one loop depth."""

    request_id: str
    token_start: int
    token_count: int
    depth: int
    prefill: bool = False
    last_core: bool = False
    sample: bool = False
    exit_threshold: float | None = None
    min_loops: int = 1
    propose_draft: bool = False
    draft_coda: bool = False
    input_token: int | None = None
    coda_remainder: int = 0
    chunk_id: int = 0
    explicit_position: bool = False
    block_start: int | None = None

    def __post_init__(self) -> None:
        if self.token_start < 0 or self.token_count < 1 or self.depth < 0:
            raise ValueError("loop span needs a nonnegative start and depth and positive count")
        if self.coda_remainder < 0 or (self.coda_remainder and (not self.prefill or self.sample)):
            raise ValueError("a CODA remainder requires a nonsampling prefill prefix")

    @property
    def token_end(self) -> int:
        return self.token_start + self.token_count

    @property
    def check_exit(self) -> bool:
        return self.exit_threshold is not None

    @property
    def verifies_block(self) -> bool:
        return self.block_start is not None and self.token_count > 1
