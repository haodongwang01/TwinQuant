"""SGLang custom loader, selected only for TwinQuant architecture names."""
import torch
from sglang.srt.model_loader.loader import BaseModelLoader, _initialize_model

from .checkpoint import Checkpoint
from .compat import check_device, check_runtime


class TwinQuantModelLoader(BaseModelLoader):
    def __init__(self, load_config):
        super().__init__(load_config)
        if load_config.model_loader_extra_config:
            raise ValueError("TwinQuant does not accept loader overrides")

    def download_model(self, model_config):
        # Local-only, immutable deployment; never download/re-export weights.
        self._checkpoint(model_config)

    @staticmethod
    def _checkpoint(model_config):
        c = model_config.hf_config
        path = getattr(c, "_twinquant_checkpoint", None)
        if not path or path != model_config.model_path:
            raise ValueError("TwinQuant requires its configured local checkpoint")
        checkpoint = Checkpoint(path,
            manifest_sha256=c._twinquant_manifest_sha256,
            config_sha256=c._twinquant_config_sha256)
        if list(c.architectures) != [checkpoint.architecture]:
            raise ValueError("TwinQuant architecture override mismatch")
        if model_config.dtype != getattr(torch, checkpoint.manifest["dtype"]):
            raise ValueError("Checkpoint activation dtype cannot be overridden")
        return checkpoint

    def load_model(self, *, model_config, device_config):
        from .numerics import configure_worker
        configure_worker(getattr(model_config.hf_config, "_twinquant_execution_contract", "sglang_e2e_v2"))
        check_runtime()
        check_device(device_config.device)
        from sglang.srt.runtime_context import get_parallel
        parallel = get_parallel()
        if parallel.tp_size != 1 or parallel.pp_group.world_size != 1 or parallel.attn_dp_size != 1 or parallel.dp_size != 1:
            raise ValueError("TwinQuant supports a single GPU with TP/PP/DP=1")
        checkpoint = self._checkpoint(model_config)
        # Eager stage A: compile independent integer kernels before serving.
        from twinquant.kernels.runtime import extension, extension_gs64
        groups = {spec.get("group_size", 32) for entry in checkpoint.manifest["layers"]
                  for spec in entry["modules"].values()}
        for group in groups:
            (extension if group == 32 else extension_gs64)()
        model = _initialize_model(model_config, self.load_config)
        model.install_checkpoint(checkpoint, device_config.device)
        return model.eval()
