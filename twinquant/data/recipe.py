"""Data recipe with the stable saved fingerprint schema.

Historical choice/search fields remain serialized to preserve existing run
identities. The current pipeline reads its training controls from PipelineOptions;
these metadata fields do not enable retired training or search workflows.
"""

from dataclasses import dataclass, asdict
from typing import Tuple

LAMBDA_CANDIDATES = (0.25, 0.5, 1.0)


@dataclass(frozen=True)
class DataRecipe:
    wiki_train_blocks: int = 512
    longalign_train_blocks: int = 256
    wiki_validation_blocks: int = 64
    longalign_holdout_blocks: int = 16
    ppl_selection_wiki_blocks: int = 32
    choice_selection_wiki_blocks: int = 16
    choice_audit_wiki_blocks: int = 16
    choice_selection_longalign_blocks: int = 8
    choice_audit_longalign_blocks: int = 8
    train_choice_samples: int = 8192
    selection_choice_samples: int = 1024
    audit_choice_samples: int = 1024
    choices_per_sample: int = 4
    block_size: int = 4096
    wiki_validation_block_size: int = 3840
    teacher_temperature: float = 2.0
    margin_huber_weight: float = 0.5
    decision_lambdas: Tuple[float, ...] = LAMBDA_CANDIDATES
    hard_pool_fraction: float = 0.5
    pilot_steps: int = 40
    global_steps: int = 120
    sensitive_layers: int = 4
    layer_steps: int = 24
    ppl_selection_buffer: float = 0.12
    max_grad_norm: float = 1.0
    l1_lr: float = 5e-06
    l2_lr: float = 5e-06
    residual_lr: float = 1e-06
    scale_lr: float = 3.125e-05
    smooth_lr: float = 0.000125
    global_scale_lr: float = 7.8125e-06
    wiki_per_long: int = 3

    def validate(self, *, depth=None):
        if depth is not None and depth < 1:
            raise ValueError("Model must contain decoder layers")
        for name, value in asdict(self).items():
            if isinstance(value, (int, float)) and value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.train_choice_samples < 2:
            raise ValueError("Hard-pool sampling requires at least two training choices")
        if (
            self.wiki_validation_blocks
            != self.ppl_selection_wiki_blocks
            + self.choice_selection_wiki_blocks
            + self.choice_audit_wiki_blocks
        ):
            raise ValueError("Wiki validation splits must partition the validation blocks")
        if (
            self.longalign_holdout_blocks
            != self.choice_selection_longalign_blocks + self.choice_audit_longalign_blocks
        ):
            raise ValueError("LongAlign holdout splits must partition the holdout blocks")
        return self
