"""Stage 5: Windowed teacher-fidelity QAT."""

from twinquant.training.stages.qat.checkpoint import (
    SNAPSHOT_FORMAT,
    frozen_tensor_hashes,
    load_training,
    save_training,
    tensor_hash,
    transform_movement,
)
from twinquant.training.stages.qat.config import TransformTrainingConfig
from twinquant.training.stages.qat.evaluation import (
    aggregate_nll,
    logit_probe,
    measure,
    teacher_target,
)
from twinquant.training.stages.qat.objectives import (
    gradient_alignment,
    loss_components,
    lowrank_regularizer,
    qualifying_validation,
    shifted_loss,
    teacher_record,
    transform_regularizer,
    validation_score,
)
from twinquant.training.stages.qat.prefix import (
    advance_prefix,
    capture_prefix,
    suffix_logits,
)
from twinquant.training.stages.qat.runner import (
    fit_windows,
    progress,
    sample_order,
    train_step,
)
from twinquant.training.stages.qat.transforms import (
    EffectiveTransform,
    attach_transforms,
    build_optimizer,
    configure_window,
    materialize_transforms,
    restore_transforms,
    transform_parameters,
    transform_state,
    update_transforms,
    validate_transforms,
)
