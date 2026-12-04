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

# Launch finetuning for N1.7 on "single node".
# This script tries to provide a similar user experience as current OSS.

import json
import math
import os
from pathlib import Path
import torch
import tyro

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.experiment.experiment import run

# Make sure the user provided modality config is registered.
def load_modality_config(modality_config_path: str):
    import importlib
    import sys

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")


def build_dataset_specs(
    dataset_paths: list[str], embodiment_tag: str, mix_ratios: list[float] | None = None
) -> list[dict]:
    """Dataset specs for the data config.

    Without mix_ratios all paths share one spec, so the factory weights them by size.
    With mix_ratios each path gets its own spec; inside a one-path spec the factory's
    relative length is 1, so mix_ratio alone sets the dataset's expected share of samples.
    """
    if mix_ratios is None:
        return [
            {"dataset_paths": dataset_paths, "mix_ratio": 1.0, "embodiment_tag": embodiment_tag}
        ]
    if len(mix_ratios) != len(dataset_paths):
        raise ValueError(
            f"--dataset-mix-ratios has {len(mix_ratios)} values for {len(dataset_paths)} dataset paths"
        )
    if any(not math.isfinite(r) or r <= 0 for r in mix_ratios):
        raise ValueError(f"--dataset-mix-ratios must all be finite and > 0, got {mix_ratios}")
    return [
        {"dataset_paths": [path], "mix_ratio": float(ratio), "embodiment_tag": embodiment_tag}
        for path, ratio in zip(dataset_paths, mix_ratios)
    ]


if __name__ == "__main__":
    # Set LOGURU_LEVEL environment variable if not already set (default: INFO)
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    # Use tyro for clean CLI
    ft_config = tyro.cli(FinetuneConfig, description=__doc__)
    from gr00t.data.embodiment_tags import EmbodimentTag

    ft_config.embodiment_tag = EmbodimentTag.resolve(ft_config.embodiment_tag)
    embodiment_tag = ft_config.embodiment_tag.value

    # all rank workers should register for the modality config
    if ft_config.modality_config_path is not None:
        load_modality_config(ft_config.modality_config_path)

    dataset_paths = [path for path in ft_config.dataset_path.split(os.pathsep) if path]
    if ft_config.dataset_mix_ratios is not None and ft_config.ds_weights_alpha is not None:
        raise ValueError("--dataset-mix-ratios cannot be combined with --ds-weights-alpha")

    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": build_dataset_specs(
                    dataset_paths, embodiment_tag, ft_config.dataset_mix_ratios
                ),
            }
        }
    )
    config.load_config_path = None

    # overwrite with finetune config supplied by the user
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.predict_target_pose = ft_config.predict_target_pose
    config.model.lambda_pose = ft_config.lambda_pose
    config.model.target_pose_dim = ft_config.target_pose_dim
    config.model.pose_head_hidden_dim = ft_config.pose_head_hidden_dim
    config.model.predict_stage = ft_config.predict_stage
    config.model.lambda_stage = ft_config.lambda_stage
    config.model.stage_num_groups = ft_config.stage_num_groups
    config.model.stage_num_classes = ft_config.stage_num_classes
    config.model.stage_head_hidden_dim = ft_config.stage_head_hidden_dim
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params
    config.model.use_percentiles = ft_config.use_percentiles
    if (ft_config.shortest_image_edge is None) != (ft_config.crop_fraction is None):
        raise ValueError("shortest_image_edge and crop_fraction must be set together")
    if ft_config.shortest_image_edge is not None:
        config.model.shortest_image_edge = ft_config.shortest_image_edge
        config.model.crop_fraction = ft_config.crop_fraction
        config.model.image_crop_size = None
        config.model.image_target_size = None
    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    # Keep model load dtype aligned with training precision to avoid
    # FlashAttention2 running against fp32-initialized backbones.
    config.model.load_bf16 = bool(config.training.bf16)
    config.model.reproject_vision = False
    config.model.model_name = "nvidia/Cosmos-Reason2-2B"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    config.training.output_dir = ft_config.output_dir
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    config.training.eval_strategy = ft_config.eval_strategy 
    config.training.eval_steps = ft_config.eval_steps
    config.training.eval_batch_size = ft_config.eval_batch_size
    config.training.eval_set_split_ratio = ft_config.eval_set_split_ratio
    config.training.save_best_eval_metric_name = ft_config.save_best_eval_metric_name
    config.training.save_best_eval_metric_greater_is_better = (
        ft_config.save_best_eval_metric_greater_is_better
    )
    config.training.run_name = ft_config.run_name
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project
    config.training.report_to = ft_config.report_to

    config.data.shard_size = ft_config.shard_size
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch
    config.data.ds_weights_alpha = ft_config.ds_weights_alpha

    config.training.save_only_model = ft_config.save_only_model
    config.training.resume_from_checkpoint = ft_config.resume_from_checkpoint
    config.training.skip_weight_loading = ft_config.skip_weight_loading

    # Configure MLflowCallback via environment variables when report_to includes mlflow.
    # MLflowCallback reads these env vars inside its setup() method.
    report_to_val = ft_config.report_to or ""
    if "mlflow" in report_to_val:
        if ft_config.mlflow_tracking_uri is not None:
            os.environ.setdefault("MLFLOW_TRACKING_URI", ft_config.mlflow_tracking_uri)
        experiment_name = ft_config.experiment_name or os.path.basename(ft_config.output_dir)
        if experiment_name is not None:
            os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", experiment_name)

    run(config)
