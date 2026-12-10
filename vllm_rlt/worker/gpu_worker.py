"""Use the upstream worker lifecycle with the loop model runner."""

from copy import copy
import sys
import types

from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu_worker import Worker


def _import_ascend_worker():
    """Import the Ascend worker on hosts without an NVIDIA driver library.

    vLLM 0.34 imports its CUDA sleep allocator while vLLM-Ascend imports the
    NPU worker.  On an NPU-only host that optional CUDA extension raises an
    ``ImportError`` for ``libcuda.so.1`` before the Ascend worker can load.
    The allocator is never selected by the NPU platform, so provide the small
    class shell needed by the Ascend CANN allocator inheritance and leave any
    accidental use explicit.
    """
    try:
        from vllm_ascend.worker.worker import NPUWorker

        return NPUWorker
    except ImportError as exc:
        if "libcuda.so" not in str(exc):
            raise
        module = types.ModuleType("vllm.device_allocator.cumem")

        class CuMemAllocator:
            def __init__(self) -> None:
                self.pointer_to_data = {}
                self.allocator_and_pools = {}

            @staticmethod
            def get_instance():
                raise RuntimeError("the CUDA memory allocator is unavailable on an Ascend host")

            def sleep(self, *args, **kwargs):
                raise RuntimeError("CUDA sleep allocator is unavailable on an Ascend host")

            def wake_up(self, *args, **kwargs):
                raise RuntimeError("CUDA sleep allocator is unavailable on an Ascend host")

            def discard(self, *args, **kwargs):
                raise RuntimeError("CUDA sleep allocator is unavailable on an Ascend host")

            def release_pools(self):
                return None

        module.CuMemAllocator = CuMemAllocator
        sys.modules[module.__name__] = module
        from vllm_ascend.worker.worker import NPUWorker

        return NPUWorker


try:
    NPUWorker = _import_ascend_worker()
except ImportError:
    NPUWorker = Worker  # type: ignore[misc,assignment]


class LoopWorker(Worker):
    def _make_model_runner(self):
        from vllm_rlt.worker.model_runner import get_loop_model_runner_cls

        parallel = self.parallel_config
        if parallel.data_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
            raise ValueError("rlt loop execution currently requires DP=1 and PP=1")

        # UniProc shares the engine config with its worker. Keep the selected
        # loop graph mode available to the scheduler when disabling native graphs.
        worker_config = copy(self.vllm_config)
        graph_config = copy(worker_config.compilation_config)
        graph_mode = graph_config.cudagraph_mode
        graph_config.cudagraph_mode = CUDAGraphMode.NONE
        worker_config.compilation_config = graph_config
        self.vllm_config = worker_config
        self.compilation_config = graph_config
        with set_current_vllm_config(worker_config):
            runner_cls = get_loop_model_runner_cls(self.device.type)
            return runner_cls(worker_config, self.device, graph_mode)


class AscendLoopWorker(NPUWorker):
    """vLLM-Ascend worker with the RLT loop model runner."""

    def __init__(self, *args, **kwargs):
        # EngineCore launches worker processes independently from the API
        # process that loads general plugins. Register the RLT architecture in
        # this process before NPUWorker constructs its model runner.
        from vllm_rlt.plugin import register

        register()
        super().__init__(*args, **kwargs)

    def _make_model_runner(self):
        from vllm_rlt.worker.model_runner import get_loop_model_runner_cls
        from vllm_rlt.core.loop_types import LoopLayout

        parallel = self.parallel_config
        if parallel.data_parallel_size > 1 or parallel.pipeline_parallel_size > 1:
            raise ValueError("rlt loop execution currently requires DP=1 and PP=1")

        worker_config = copy(self.vllm_config)
        graph_config = copy(worker_config.compilation_config)
        graph_mode = graph_config.cudagraph_mode
        # Collapsed Qwen4 executes one native forward. Keep vLLM-Ascend's
        # ACLGraph configuration for that path. Staged layouts use the RLT
        # graph manager around each physical pass.
        layout = LoopLayout.from_model_config(worker_config.model_config)
        if not layout.full_forward:
            graph_config.cudagraph_mode = CUDAGraphMode.NONE
        worker_config.compilation_config = graph_config
        self.vllm_config = worker_config
        self.compilation_config = graph_config
        with set_current_vllm_config(worker_config):
            runner_cls = get_loop_model_runner_cls(self.device.type)
            return runner_cls(worker_config, self.device, graph_mode)
