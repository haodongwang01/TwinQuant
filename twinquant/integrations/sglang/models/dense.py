"""SGLang model entry points; weights are installed by the TwinQuant loader."""
import torch
from torch import nn

from ..metadata import BatchMetadata, DispatchStats


class TwinQuantForCausalLM(nn.Module):
    family = None

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        if quant_config is not None:
            raise ValueError("TwinQuant checkpoints cannot be requantized")
        if config.model_type != self.family:
            raise ValueError("TwinQuant architecture and checkpoint family disagree")
        self.config = config
        self.policy = getattr(config, "_twinquant_kernel_policy", "strict")
        from twinquant.kernels.policy import validate_policy
        validate_policy(self.policy)
        self.stats = DispatchStats()
        from ..scoring import WorkerScorer
        scoring = getattr(config, "_twinquant_scoring", None)
        self.scorer = WorkerScorer(scoring, config) if scoring is not None else None
        self.model = None
        self.capture_aux_hidden_states = False
        self.graph_workspace = None
        from ..logits import TwinQuantLogitsProcessor
        self.logits_processor = TwinQuantLogitsProcessor(config)
        self.logits_processor.use_fp32_lm_head = False
        self.logits_processor.use_fp32_lm_head_output = False

    def install_checkpoint(self, checkpoint, device):
        from ..model import PackedDecoder
        if self.model is not None:
            raise RuntimeError("Weights are immutable; rebuild the worker to reload")
        selection = getattr(self.config, "_twinquant_r1_fusion", None)
        adaptive_fast = getattr(self.config, "_twinquant_execution_profile", "eager") == "adaptive"
        self.model = PackedDecoder(
            checkpoint,
            device=device,
            r1_fusion=selection["effective"] if selection else "none",
            adaptive_fast=adaptive_fast,
        )
        if selection is not None:
            from ..r1_fusion import verify_loaded
            self.model.r1_identity = verify_loaded(self.model.r1_identity, selection)
        self.lm_head = self.model.lm_head
        self.eval().requires_grad_(False)

    def load_weights(self, weights):
        raise RuntimeError("TwinQuant requires its manifest loader; hot weight reload is unsupported")

    def get_input_embeddings(self):
        return self.model.embed_tokens

    @property
    def start_layer(self):
        return 0

    @property
    def end_layer(self):
        return self.config.num_hidden_layers

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None,
                get_embedding=False, pp_proxy_tensors=None):
        if get_embedding or pp_proxy_tensors is not None:
            raise ValueError("Only TP=1 causal generation/scoring is supported")
        if self.model is None:
            raise RuntimeError("TwinQuant weights were not loaded")
        from ..execution import CAPTURING
        capturing = CAPTURING.get()
        if input_ids.is_cuda and torch.cuda.is_current_stream_capturing() and not capturing:
            raise RuntimeError("Unexpected capture outside the SGLang runner")
        if capturing:
            if forward_batch.forward_mode.name != "DECODE":
                raise ValueError("Only decode Graph is implemented")
            rows = input_ids.shape[0]
            metadata = BatchMetadata("decode", rows, rows, (1,) * rows, False, "capture")
        else:
            metadata = BatchMetadata.from_forward_batch(forward_batch, input_ids.shape[0])
        if metadata.valid_rows != metadata.physical_rows:
            raise ValueError("Stage A eager execution requires unpadded packed rows")
        if metadata.phase == "idle":
            raise ValueError("Idle workers are outside the single-worker contract")
        if not capturing:
            self.stats.record(metadata, self.policy)
        from twinquant.kernels.policy import kernel_request
        from twinquant.kernels.workspace import workspace_scope
        from ..projection import scratch_scope
        from ..shared_projection import projection_scope
        retained = getattr(self, "graph_retained_bytes", 0)
        with (
            kernel_request("strict", metadata.phase, long_prefill=False),
            projection_scope(metadata),
            scratch_scope(retained),
            workspace_scope(self.graph_workspace if capturing else None),
        ):
            hidden = self.model(input_ids, positions, forward_batch, input_embeds)
        if self.scorer is not None and not capturing:
            self.scorer.finish(self, input_ids, positions, forward_batch, hidden)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def twinquant_dispatch_stats(self):
        from ..projection import SCRATCH_LIMIT, StageAIntegerLinear
        result = self.stats.snapshot()
        modules = [m for m in self.modules() if isinstance(m, StageAIntegerLinear)]
        result["generic_integer_output.calls"] = sum(m.generic_output_calls for m in modules)
        result["generic_integer_output.rows"] = sum(m.processed_rows for m in modules)
        shared = [layer.self_attn.shared_qkv for layer in self.model.layers if layer.self_attn.shared_qkv is not None]
        result["joint_qkv.calls"] = sum(getattr(group, "joint_calls", 0) for group in shared)
        result["shared_qkv.calls"] = sum(group.calls for group in shared)
        result["shared_qkv.saved_quantizations"] = sum(group.saved_quantizations for group in shared)
        result["r1_fusion"] = self.model.r1_identity
        result["persistent_expanded_s8_bytes"] = 0
        result["graph_retained_bytes"] = getattr(self, "graph_retained_bytes", 0)
        result["eager_integer_scratch_budget_bytes"] = SCRATCH_LIMIT - result["graph_retained_bytes"]
        result["graph_scratch_bound_bytes"] = getattr(self, "graph_scratch_bound", 0)
        result["execution_profile"] = getattr(self.config, "_twinquant_execution_profile", "eager")
        if self.graph_workspace is not None:
            result["graph_integer_workspace_bytes"] = self.graph_workspace.nbytes
            result["graph_integer_workspace_preparations"] = self.graph_workspace.preparations
            result["graph_integer_workspace_frozen"] = self.graph_workspace.frozen
        pairs = [l.mlp.shared_pair for l in self.model.layers if getattr(l.mlp, "shared_pair", None) is not None]
        result["shared_gate_up.calls"] = sum(p.calls for p in pairs)
        result["fused_silu_quantize.calls"] = sum(
            getattr(l.mlp, "fused_silu_quantize_calls", 0) for l in self.model.layers
        )
        result["qk_norm_rope.calls"] = sum(
            getattr(l.self_attn, "qk_norm_rope_calls", 0) for l in self.model.layers
        )
        return result


class TwinQuantQwen3ForCausalLM(TwinQuantForCausalLM):
    family = "qwen3"


class TwinQuantLlamaForCausalLM(TwinQuantForCausalLM):
    family = "llama"


EntryClass = [TwinQuantQwen3ForCausalLM, TwinQuantLlamaForCausalLM]
