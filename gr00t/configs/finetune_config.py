# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Finetune config used for single node post-training.
from dataclasses import dataclass
import warnings


@dataclass
class FinetuneConfig:
    """
    Configuration for fine-tuning a Vision-Language-Action (VLA) model.

    This dataclass defines all parameters needed to launch a fine-tuning job
    on a pretrained base model using a custom dataset and embodiment-specific
    modality configuration. It controls model tuning options, data augmentation,
    and training hyperparameters.
    """

    # --- Data and Model Paths ---
    base_model_path: str
    """Path to the pretrained base model checkpoint (e.g., Hugging Face model hub or local directory)."""

    dataset_path: str
    """Path to one dataset root, or an os.pathsep-separated list of dataset roots."""

    embodiment_tag: str
    """Embodiment tag (name or value, case-insensitive). See EmbodimentTag for known tags."""

    dataset_mix_ratios: list[float] | None = None
    """One sampling weight per entry in dataset_path (same order). When set, each path becomes
    its own dataset spec with that mix_ratio, so the weights are the expected share of training
    samples per dataset (e.g. 0.7 0.3 -> 70 % / 30 %), independent of dataset size. When None,
    all paths share one spec and are sampled in proportion to their size."""

    modality_config_path: str | None = None
    """
    Path to a Python file defining the modality configuration for the given embodiment. 
    If None, use the pre-registered modality config in `gr00t/configs/data/embodiment_configs.py`. 
    """

    # --- Model Tuning Flags ---
    tune_llm: bool = False
    """If True, fine-tune the language model (LLM) backbone during training."""

    tune_visual: bool = False
    """If True, fine-tune the visual encoder (e.g., ViT or CNN backbone)."""

    tune_projector: bool = True
    """If True, fine-tune the multimodal projector layers that map vision/language features to a shared space."""

    tune_diffusion_model: bool = True
    """If True, fine-tune the diffusion-based action decoder (if present in the model)."""

    state_dropout_prob: float = 0.2
    """
    Dropout probability applied to state inputs for regularization during training.
    """

    # --- Pose-estimation auxiliary head ---
    predict_target_pose: bool = False
    """If True, add the pose-estimation auxiliary head (regresses the per-timestep subtask
    target pose from shared vision-language + state features). Requires the dataset to have a
    `pose_target` modality registered (see config/GR00T/dual_ur5e_config.py) and the
    `observation.target_pose` column produced by
    data_processing/pose_estimation/prepare_aux_head_dataset.py. Has no effect on inference
    (get_action never calls the head) or on served action_dim -- purely a training-time
    regularizer, unlike the folded-into-action-vector alternative."""

    lambda_pose: float = 0.1
    """Weight of the pose auxiliary loss in the combined loss: loss = action_loss + lambda_pose *
    pose_loss. Only used when predict_target_pose is True."""

    target_pose_dim: int = 12
    """Width of the target-pose label: 2 arms x [x, y, z, rx, ry, rz] rotation-vector, robot-base
    frame. Only used when predict_target_pose is True."""

    pose_head_hidden_dim: int = 512
    """Hidden dimension of the pose auxiliary head's MLP. Only used when predict_target_pose is
    True."""

    # --- Stage-prediction auxiliary head ---
    predict_stage: bool = False
    """If True, add the stage-prediction auxiliary head: a classifier over stage_num_classes task
    stages per stage group (e.g. per arm), trained with soft cross-entropy on the `stage_target`
    modality (class indices, -1 = unknown and skipped). With delta_indices=[0] the target is the
    current stage; with a chunk (e.g. range(16)) it is the stage histogram over the chunk
    ("chunk intent"). Datasets without stage labels contribute no stage loss. Training-time only:
    get_action never calls the head. Can be combined with predict_target_pose."""

    lambda_stage: float = 0.1
    """Weight of the stage loss: loss = action_loss (+ lambda_pose * pose_loss) + lambda_stage *
    stage_loss. Only used when predict_stage is True."""

    stage_num_groups: int = 2
    """Number of stage groups = keys of the `stage_target` modality (e.g. left and right arm)."""

    stage_num_classes: int = 3
    """Number of stage classes per group (e.g. approach, grasp, lift)."""

    stage_head_hidden_dim: int = 512
    """Hidden dimension of the stage head's MLP. Only used when predict_stage is True."""

    # --- Data Augmentation ---
    random_rotation_angle: int | None = None
    """Maximum rotation angle (in degrees) for random rotation augmentation of input images."""

    color_jitter_params: dict[str, float] | None = None
    """
    Parameters for color jitter augmentation on images.

    Expected keys include:
      - "brightness": float
      - "contrast": float
      - "saturation": float
      - "hue": float
    Example: {"brightness": 0.4, "contrast": 0.4, "saturation": 0.4, "hue": 0.1}

    If None, applying the default color jitter augmentation from the pretrained model.
    """

    use_percentiles: bool = True
    """
    If True, use q01/q99 percentile statistics for state/action min-max normalization.
    If False, use full min/max statistics.
    """

    shortest_image_edge: int | None = None
    """
    Resize images so the shortest edge has this size before fractional cropping.
    If set, crop_fraction must also be set and legacy image_crop_size/image_target_size
    preprocessing is disabled.
    """

    crop_fraction: float | None = None
    """
    Fraction of the resized image retained by the random/center crop.
    If set, shortest_image_edge must also be set and legacy image_crop_size/image_target_size
    preprocessing is disabled.
    """

    extra_augmentation_config: str | None = None
    """
    JSON string for extra image augmentations (mask-based and others).

    Expected keys include:
      - "background_noise_transforms": list of dicts for noise on mask regions
          - "target_mask_values": list of int (e.g., [0])
          - "p": float (probability of applying)
      - "masked_region_transforms": list of dicts for color tint on mask regions
          - "target_mask_values": list of int (e.g., [4] or [5])
          - "p": float (probability of applying)
          - "alpha_range": [min, max] for random_tint intensity

    Example: {"background_noise_transforms": [{"target_mask_values": [0], "p": 0.9}],
              "masked_region_transforms": [{"target_mask_values": [4], "p": 1.0, "alpha_range": [0, 1]}]}

    If None, no extra augmentations are applied.
    """

    # --- Training Configuration ---
    global_batch_size: int = 64
    """Total batch summed across all GPUs in one forward/backward, BEFORE
    gradient accumulation."""

    dataloader_num_workers: int = 2
    """Number of parallel worker processes used for data loading."""

    learning_rate: float = 1e-4
    """Initial learning rate for optimizer."""

    gradient_accumulation_steps: int = 1
    """Forward passes per optimizer step. Multiplies ``global_batch_size`` to
    produce the post-accumulation per-optimizer-step batch."""

    output_dir: str = "./outputs"
    """Directory where model checkpoints, logs, and outputs are saved."""

    experiment_name: str | None = None
    """Optional experiment name used as the W&B run name. Defaults to the output directory basename."""

    wandb_project: str = "finetune-gr00t-n1d7"
    """W&B project name to log runs to."""

    save_steps: int = 1000
    """Frequency (in training steps) at which to save checkpoints."""

    save_total_limit: int = 5
    """Maximum number of checkpoints to keep before older ones are deleted."""

    num_gpus: int = 1
    """Number of GPUs available for distributed or single-node training."""

    use_wandb: bool = False
    """
    If True, log metrics and artifacts to Weights & Biases (wandb).
    The project is `finetune-gr00t-n1d7`.
    You need to login to wandb to view the logs.
    """
    
    report_to: str | None = None
    """
    Reporting backend for training metrics.  Accepts any value supported by
    HuggingFace TrainingArguments.report_to, e.g. "tensorboard", "wandb",
    "none".  When set, this takes precedence over --use-wandb.
    If not set, falls back to "wandb" when --use-wandb is True, else "none".
    """

    mlflow_tracking_uri: str | None = "sqlite:///mlflow.db"
    """
    URI of the MLflow tracking server (e.g. "http://localhost:5000" or a local
    path like "file:./mlruns").  Maps to the MLFLOW_TRACKING_URI environment
    variable consumed by MLflowCallback.  Ignored when report_to != "mlflow".
    """
    
    run_name: str | None = None
    """Name of the run. Maps to the MLFLOW_RUN_NAME environment variable 
    consumed by MLflowCallback. Ignored when report_to != "mlflow"."""

    max_steps: int = 10000
    """Total number of training steps to run before stopping."""

    eval_strategy: str = "no"
    """Evaluation schedule: one of "no", "steps", or "epoch"."""

    eval_steps: int = 500
    """Run evaluation every N update steps when eval_strategy="steps"."""

    eval_batch_size: int = 2
    """Per-device batch size used by evaluation dataloader."""

    eval_set_split_ratio: float = 0.1
    """Fraction of shards held out for validation when evaluation is enabled."""

    save_best_eval_metric_name: str = ""
    """Metric key to track for best checkpoint saving, e.g. "eval_loss"."""

    save_best_eval_metric_greater_is_better: bool = True
    """Whether a higher metric value is better when tracking best checkpoints."""

    weight_decay: float = 1e-5
    """Weight decay coefficient for optimizer (L2 regularization)."""

    warmup_ratio: float = 0.05
    """Proportion of total training steps used for learning rate warm-up."""

    ds_weights_alpha: float | None = None
    """Power-law exponent for dataset soup weighting. When set, each dataset's
    sampling weight is len(dataset)^alpha and per-dataset mix_ratio values are ignored."""

    shard_size: int = 2**10
    """Size of the shard to use for the dataset during preloading."""

    episode_sampling_rate: float = 0.1
    """Sampling rate for the episodes."""

    num_shards_per_epoch: int = int(1e5)
    """Number of shards to use for the dataset. reduce this number if vram is limited."""

    save_only_model: bool = False
    """If True, save only model weights (skip optimizer/scheduler/RNG states). Cannot resume training from these checkpoints."""

    resume_from_checkpoint: bool = False
    """If True, resume from the latest ``checkpoint-*`` in ``output_dir``. Default
    False so a rerun against an existing ``output_dir`` starts fresh instead of
    silently merging with a previous experiment. Incompatible with
    ``save_only_model=True`` (enforced by ``experiment.run``)."""

    skip_weight_loading: bool = False
    """If True, skip loading model weights from base_model_path (architecture only).
    The processor (tokenizer/config) is still loaded from base_model_path.
    Useful for CI/testing to skip the slow checkpoint shard loading."""

    def __post_init__(self) -> None:
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
        if self.gradient_accumulation_steps > 1:
            accumulated_batch_size = self.global_batch_size * self.gradient_accumulation_steps
            warnings.warn(
                f"global_batch_size={self.global_batch_size} is pre-accumulation; "
                f"accumulated_batch_size={accumulated_batch_size} "
                f"(× gradient_accumulation_steps={self.gradient_accumulation_steps}).",
                stacklevel=2,
            )
