"""Looped Qwen4 model helpers shared by CUDA and Ascend backends."""

from .modeling_looped_qwen4_exp import (
    _patch_ascend_moe_router,
    _patch_ascend_router_gate,
    build_qwen4_moe_classes,
)

# vLLM worker subprocesses import the registered model module independently of
# the registry inspection process. Apply the CANN router compatibility at
# package import so every worker sees the same NPU gate path.
_patch_ascend_router_gate()
_patch_ascend_moe_router()


def __getattr__(name: str):
    if name in {
        "LoopedQwen4MoeModel",
        "LoopedQwen4MoeForCausalLM",
        "LoopedQwen4MoeForConditionalGeneration",
    }:
        model_cls, causal_cls, conditional_cls = build_qwen4_moe_classes()
        globals().update(
            {
                "LoopedQwen4MoeModel": model_cls,
                "LoopedQwen4MoeForCausalLM": causal_cls,
                "LoopedQwen4MoeForConditionalGeneration": conditional_cls,
            }
        )
        return globals()[name]
    raise AttributeError(name)

__all__ = [
    "build_qwen4_moe_classes",
    "LoopedQwen4MoeModel",
    "LoopedQwen4MoeForCausalLM",
    "LoopedQwen4MoeForConditionalGeneration",
]
