"""vLLM general plugin entry point."""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    from vllm_rlt.compat.request_patch import replace_request_class

    replace_request_class()
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_rlt.models.inkling2.model:LoopInklingForConditionalGeneration",
    )
    ModelRegistry.register_model("OuroForCausalLM", "vllm_rlt.models.ouro:LoopOuroForCausalLM")
    ModelRegistry.register_model("DoryForCausalLM", "vllm_rlt.models.dory:LoopDoryForCausalLM")
    try:
        # vLLM-Ascend's Qwen4 bridge is intentionally imported before class
        # construction. It patches the upstream Qwen4Exp module so cloned
        # loop-pass shells keep Ascend QSA/GDN/PLE owners.
        import vllm_ascend.patch.platform.patch_qwen4_moe_config  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        pass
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
