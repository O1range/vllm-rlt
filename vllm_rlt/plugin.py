"""vLLM general plugin entry point."""


def _register_qwen4_moe_config_bridge() -> None:
    """Map release vLLM's Qwen4 MoE config onto its Qwen4Exp parser.

    vLLM-Ascend carries the same bridge in its Qwen4 compatibility patch, but
    importing that platform patch also imports serving-only dependencies. Keep
    this small config registration local so model loading works before the
    optional Ascend patch package is initialized.
    """

    try:
        import transformers
        from transformers import CONFIG_MAPPING
        from vllm.model_executor.models.config import (
            MODELS_CONFIG_MAP,
            Qwen4ExpForConditionalGenerationConfig,
        )
        from vllm.transformers_utils.config import _CONFIG_REGISTRY
    except (ImportError, AttributeError):
        return

    architecture = "Qwen4MoeForConditionalGeneration"
    qwen4_model_type = "qwen4_moe"
    if architecture in MODELS_CONFIG_MAP:
        return
    qwen4_exp_config = getattr(transformers, "Qwen4ExpConfig", None)
    if qwen4_exp_config is None:
        return

    class Qwen4MoeConfigAdapter(qwen4_exp_config):
        model_type = qwen4_model_type

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            normalized = dict(config_dict)
            for section in ("text", "vision"):
                key = f"{section}_config"
                value = normalized.get(key)
                if isinstance(value, dict):
                    normalized[key] = {**value, "model_type": f"qwen4_exp_{section}"}
            normalized["model_type"] = "qwen4_exp"
            return qwen4_exp_config.from_dict(normalized, **kwargs)

    if qwen4_model_type not in CONFIG_MAPPING and qwen4_model_type not in _CONFIG_REGISTRY:
        _CONFIG_REGISTRY[qwen4_model_type] = Qwen4MoeConfigAdapter
    MODELS_CONFIG_MAP[architecture] = Qwen4ExpForConditionalGenerationConfig


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.request_patch import replace_request_class

    replace_request_class()
    _register_qwen4_moe_config_bridge()
    # Plugin registration runs independently in vLLM's model-inspection and
    # engine worker processes. Install Ascend's local router compatibility in
    # both processes before the model class is constructed.
    try:
        from vllm_rlt.models.qwen4.modeling_looped_qwen4_exp import (
            _patch_ascend_moe_router,
            _patch_ascend_router_gate,
        )

        _patch_ascend_router_gate()
        _patch_ascend_moe_router()
    except (ImportError, AttributeError, RuntimeError):
        pass
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration",
    )
    ModelRegistry.register_model("OuroForCausalLM", "vllm_rlt.models.ouro:LoopOuroForCausalLM")
    ModelRegistry.register_model("DoryForCausalLM", "vllm_rlt.models.dory:LoopDoryForCausalLM")
    ModelRegistry.register_model(
        "LoopedQwen4MoeForCausalLM",
        "vllm_rlt.models.qwen4:LoopedQwen4MoeForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen4MoeForConditionalGeneration",
        "vllm_rlt.models.qwen4:LoopedQwen4MoeForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Qwen4MoeForConditionalGeneration",
        "vllm_rlt.models.qwen4:LoopedQwen4MoeForConditionalGeneration",
    )
    # vLLM loads connector classes lazily.  Registration is best-effort so the
    # plugin remains importable with the CPU test stub and with older vLLM builds
    # that only support ``kv_connector_module_path``.
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        try:
            KVConnectorFactory.register_connector(
                "HcclConnector", "vllm_rlt.kv_transfer.hccl_connector", "HcclConnector"
            )
        except ValueError:
            pass
    except (ImportError, AttributeError):
        pass
