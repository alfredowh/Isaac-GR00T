"""Stage-prediction auxiliary head: targets, loss, forward pass with/without the pose head, data path.

The head classifies each stage group (e.g. each arm) into task stages from the pooled
vision-language + state features. Training-time only; get_action never calls it.
"""

from pathlib import Path

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import (
    Gr00tN1d7ActionHead,
    stage_aux_loss,
    stage_target_distribution,
)
import numpy as np
import pandas as pd
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature


H = 4  # action horizon of the small test config
G, K = 2, 3  # stage groups (arms) x classes (approach, grasp, lift)


def _small_config(**overrides) -> Gr00tN1d7Config:
    """Same small config as tests/gr00t/model/test_action_head.py."""
    defaults = dict(
        backbone_embedding_dim=64,
        hidden_size=64,
        input_embedding_dim=64,
        max_state_dim=7,
        max_action_dim=7,
        action_horizon=H,
        state_history_length=1,
        num_inference_timesteps=2,
        max_num_embodiments=4,
        add_pos_embed=True,
        use_vlln=True,
        max_seq_len=32,
        use_alternate_vl_dit=False,
        attend_text_every_n_blocks=2,
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        state_dropout_prob=0.0,
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
        num_timestep_buckets=1000,
        attn_dropout=0.0,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 2,
            "num_attention_heads": 2,
            "attention_head_dim": 32,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": 64,
            "interleave_self_attention": True,
        },
    )
    defaults.update(overrides)
    return Gr00tN1d7Config(**defaults)


def _inputs(config, stage_idx=None, target_pose=None, batch_size=2):
    backbone = BatchFeature(
        data={
            "backbone_features": torch.randn(batch_size, 8, config.backbone_embedding_dim),
            "backbone_attention_mask": torch.ones(batch_size, 8, dtype=torch.long),
            "image_mask": torch.ones(batch_size, 8, dtype=torch.bool),
        }
    )
    data = {
        "state": torch.randn(batch_size, 1, config.max_state_dim),
        "action": torch.randn(batch_size, H, config.max_action_dim),
        "embodiment_id": torch.zeros(batch_size, dtype=torch.long),
        "action_mask": torch.ones(batch_size, H, config.max_action_dim),
    }
    if stage_idx is not None:
        data["stage_target"] = stage_idx
    if target_pose is not None:
        data["target_pose"] = target_pose
    return backbone, BatchFeature(data=data)


# --- targets and loss -------------------------------------------------------------------------


def test_current_stage_is_one_hot_and_chunk_is_histogram() -> None:
    idx = torch.tensor([[[1.0], [2.0]]])  # (B=1, G=2, H=1): current stage
    target, weight = stage_target_distribution(idx, K)
    assert target.tolist() == [[[0, 1, 0], [0, 0, 1]]] and weight.tolist() == [[1, 1]]
    idx = torch.tensor([[[0, 0, 1, 1], [1, 2, 2, 2]]], dtype=torch.float)  # chunk intent
    target, _ = stage_target_distribution(idx, K)
    assert torch.allclose(target, torch.tensor([[[0.5, 0.5, 0.0], [0.0, 0.25, 0.75]]]))


def test_unknown_steps_are_skipped_and_all_unknown_has_no_weight() -> None:
    idx = torch.tensor([[[-1, -1, 0, 0], [-1, -1, -1, -1]]], dtype=torch.float)
    target, weight = stage_target_distribution(idx, K)
    assert target[0, 0].tolist() == [1.0, 0.0, 0.0]  # only the known steps count
    assert weight.tolist() == [[1.0, 0.0]] and target[0, 1].sum() == 0


def test_label_outside_classes_is_rejected() -> None:
    with pytest.raises(AssertionError):
        stage_target_distribution(torch.tensor([[[3.0]]]), K)


def test_loss_ignores_unweighted_pairs_and_rewards_correct_logits() -> None:
    target = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]])
    logits = torch.zeros(1, G, K, requires_grad=True)
    loss, _ = stage_aux_loss(logits, target, torch.tensor([[1.0, 0.0]]))
    loss.backward()
    assert (logits.grad[0, 1] == 0).all() and (logits.grad[0, 0] != 0).any()
    good = torch.tensor([[[-9.0, 9.0, -9.0], [9.0, -9.0, -9.0]]])
    loss, acc = stage_aux_loss(good, target, torch.ones(1, G))
    assert loss < 1e-3 and acc == 1.0
    loss, acc = stage_aux_loss(good, target, torch.zeros(1, G))  # nothing supervised
    assert loss == 0 and acc == 0


# --- forward pass ------------------------------------------------------------------------------


def test_default_config_has_no_stage_head_and_unchanged_loss() -> None:
    torch.manual_seed(0)
    head = Gr00tN1d7ActionHead(_small_config())
    assert not hasattr(head, "stage_head")
    out = head(*_inputs(head.config, stage_idx=torch.zeros(2, G, H)))
    assert "stage_loss" not in out  # labels present but head off -> ignored


def test_stage_head_adds_weighted_loss() -> None:
    torch.manual_seed(0)
    head = Gr00tN1d7ActionHead(_small_config(predict_stage=True, lambda_stage=0.5))
    head.train()
    idx = torch.tensor([[[0, 0, 1, 1], [2, 2, 2, 2]], [[-1] * H, [-1] * H]], dtype=torch.float)
    out = head(*_inputs(head.config, stage_idx=idx))
    assert torch.isfinite(out["stage_loss"]) and 0 <= out["stage_accuracy"] <= 1
    action_only = (out["action_loss"].sum() / (out["action_mask"].sum() + 1e-6)).detach()
    assert torch.allclose(out["loss"].detach(), action_only + 0.5 * out["stage_loss"].detach())
    out["loss"].backward()
    assert head.stage_head.mlp[0].weight.grad is not None


def test_stage_and_pose_heads_train_together() -> None:
    torch.manual_seed(0)
    cfg = _small_config(predict_stage=True, predict_target_pose=True, target_pose_dim=12)
    head = Gr00tN1d7ActionHead(cfg)
    head.train()
    out = head(*_inputs(cfg, stage_idx=torch.ones(2, G, H), target_pose=torch.randn(2, 12)))
    action_only = (out["action_loss"].sum() / (out["action_mask"].sum() + 1e-6)).detach()
    expected = (
        action_only + cfg.lambda_pose * out["pose_loss"] + cfg.lambda_stage * out["stage_loss"]
    )
    assert torch.allclose(out["loss"].detach(), expected.detach())


def test_stage_head_frozen_with_projector_and_probs_sum_to_one() -> None:
    head = Gr00tN1d7ActionHead(_small_config(predict_stage=True, tune_projector=False))
    assert not any(p.requires_grad for p in head.stage_head.parameters())
    probs = head.predict_stage_probs(*_inputs(head.config))
    assert probs.shape == (2, G, K) and torch.allclose(probs.sum(-1), torch.ones(2, G))


def test_wrong_number_of_stage_keys_is_rejected() -> None:
    head = Gr00tN1d7ActionHead(_small_config(predict_stage=True))
    with pytest.raises(AssertionError):
        head(*_inputs(head.config, stage_idx=torch.zeros(2, 3, H)))


# --- data path ---------------------------------------------------------------------------------


def _configs() -> dict[str, ModalityConfig]:
    return {
        "state": ModalityConfig(delta_indices=[0], modality_keys=["left_joint_positions"]),
        "action": ModalityConfig(
            delta_indices=list(range(H)), modality_keys=["left_joint_positions"]
        ),
        "stage_target": ModalityConfig(
            delta_indices=list(range(H)), modality_keys=["left_stage", "right_stage"]
        ),
    }


def test_extract_step_data_passes_stage_labels_per_chunk_step() -> None:
    n = 10
    df = pd.DataFrame(
        {
            "state.left_joint_positions": [np.zeros(6, np.float32)] * n,
            "action.left_joint_positions": [np.zeros(6, np.float32)] * n,
            "stage_target.left_stage": [np.array([min(i // 3, 2)], np.float32) for i in range(n)],
            "stage_target.right_stage": [np.array([-1.0], np.float32)] * n,
            "language.task": ["lift"] * n,
        }
    )
    cfg = {**_configs(), "language": ModalityConfig(delta_indices=[0], modality_keys=["task"])}
    step = extract_step_data(df, 2, cfg, EmbodimentTag.NEW_EMBODIMENT)
    assert step.stage_targets["left_stage"][:, 0].tolist() == [0, 1, 1, 1]
    assert step.stage_targets["right_stage"][:, 0].tolist() == [-1] * H


def _bare_loader(tmp_path: Path, modality_meta: dict, df: pd.DataFrame) -> LeRobotEpisodeLoader:
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    df.to_parquet(tmp_path / "data/chunk-000/episode_000000.parquet")
    loader = object.__new__(LeRobotEpisodeLoader)  # skip metadata/stats loading
    loader.dataset_path = tmp_path
    loader.chunk_size = 1000
    loader.data_path_pattern = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    loader.modality_meta = modality_meta
    loader.modality_configs = _configs()
    return loader


def test_loader_reads_stage_column_or_marks_unknown(tmp_path: Path) -> None:
    n = 4
    df = pd.DataFrame(
        {
            "observation.state": [np.zeros(6, np.float32)] * n,
            "action": [np.zeros(6, np.float32)] * n,
            "stage_target": [np.array([0.0, 2.0], np.float32)] * n,
        }
    )
    meta = {
        "state": {"left_joint_positions": {"start": 0, "end": 6}},
        "action": {"left_joint_positions": {"start": 0, "end": 6}},
    }
    with_block = {
        **meta,
        "stage_target": {
            "left_stage": {"start": 0, "end": 1, "original_key": "stage_target"},
            "right_stage": {"start": 1, "end": 2, "original_key": "stage_target"},
        },
    }
    out = _bare_loader(tmp_path / "a", with_block, df)._load_parquet_data(0)
    assert np.stack(out["stage_target.right_stage"]).ravel().tolist() == [2.0] * n
    out = _bare_loader(tmp_path / "b", meta, df)._load_parquet_data(0)  # unlabelled dataset
    assert np.stack(out["stage_target.left_stage"]).ravel().tolist() == [-1.0] * n
