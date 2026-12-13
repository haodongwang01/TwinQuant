"""TwinQuant head boundary on the pinned, otherwise official logits processor."""
from sglang.srt.layers.logits_processor import LogitsProcessor
from .model import RotatedLMHead


class TwinQuantLogitsProcessor(LogitsProcessor):
    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        # The upstream normal-linear path reads .weight directly, bypassing
        # module.forward. Apply the inverse rotation after its row pruning,
        # then retain the official casting/logits/output-buffer implementation.
        if isinstance(lm_head, RotatedLMHead):
            hidden_states = lm_head.prepare_hidden(hidden_states)
        return super()._compute_lm_head(hidden_states, lm_head, embedding_bias, out=out)
