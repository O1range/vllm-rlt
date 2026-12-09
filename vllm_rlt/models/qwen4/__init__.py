"""Looped Qwen4 model helpers shared by CUDA and Ascend backends."""

from .modeling_looped_qwen4_exp import build_qwen4_moe_classes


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
