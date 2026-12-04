"""Per-action-key loss mask (training only): loader fallback, step extraction, processor mask, loss.

Used to skip the labels of an arm that only waits in the DAgger r1 corrections
(foundation-sim2real docs/dagger_r1_per_arm_loss_mask.md).
"""

from __future__ import annotations

from pathlib import Path

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import apply_action_loss_mask
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F


H = 16
KEYS = [
    "left_joint_positions",
    "left_gripper_action",
    "right_joint_positions",
    "right_gripper_action",
]
DIMS = [6, 1, 6, 1]


def _plain_mask(max_h: int = 40, max_d: int = 32) -> torch.Tensor:
    m = torch.ones(max_h, max_d)
    m[H:] = 0
    m[:, sum(DIMS) :] = 0
    return m


def test_all_ones_mask_changes_nothing() -> None:
    m = _plain_mask()
    ref = m.clone()
    apply_action_loss_mask(m, {k: np.ones((H, 1), np.float32) for k in KEYS}, KEYS, DIMS, H)
    assert torch.equal(m, ref)


def test_mask_hits_only_its_key_dims_and_steps() -> None:
    m = _plain_mask()
    left = np.ones((H, 1), np.float32)
    left[:5] = 0  # left arm waits for the first 5 chunk steps
    apply_action_loss_mask(
        m, {"left_joint_positions": left, "left_gripper_action": left[:, 0]}, KEYS, DIMS, H
    )
    assert (m[:5, 0:7] == 0).all() and (m[5:H, 0:7] == 1).all()  # left joints + gripper
    assert (m[:H, 7:14] == 1).all()  # right arm untouched (keys without an entry)
    assert (m[H:] == 0).all() and (m[:, 14:] == 0).all()  # padding stays 0


def test_wrong_horizon_is_rejected() -> None:
    with pytest.raises(AssertionError):
        apply_action_loss_mask(
            _plain_mask(), {"left_joint_positions": np.ones((H - 1, 1))}, KEYS, DIMS, H
        )


def test_loss_ignores_masked_dims() -> None:
    """Same reduction as Gr00tN1d7 action head: sum(mse * mask) / sum(mask)."""
    torch.manual_seed(0)
    pred = torch.randn(2, 40, 32, requires_grad=True)
    target = torch.randn(2, 40, 32)

    def loss(mask: torch.Tensor) -> torch.Tensor:
        per = F.mse_loss(pred, target, reduction="none") * mask
        return per.sum() / (mask.sum() + 1e-6)

    plain = _plain_mask().expand(2, -1, -1).clone()
    ones = plain.clone()
    for b in range(2):
        apply_action_loss_mask(ones[b], {k: np.ones((H, 1)) for k in KEYS}, KEYS, DIMS, H)
    assert torch.equal(loss(plain), loss(ones))  # all-ones loss mask == today's loss

    masked = plain.clone()
    zeros = np.zeros((H, 1))
    apply_action_loss_mask(
        masked[0], {"left_joint_positions": zeros, "left_gripper_action": zeros}, KEYS, DIMS, H
    )
    loss(masked).backward()
    assert (pred.grad[0, :H, 0:7] == 0).all()  # waiting arm gets no gradient
    assert (pred.grad[0, :H, 7:14] != 0).all() and (pred.grad[1, :H, :14] != 0).all()


def _configs(with_mask: bool) -> dict[str, ModalityConfig]:
    cfg = {
        "state": ModalityConfig(delta_indices=[0], modality_keys=["left_joint_positions"]),
        "action": ModalityConfig(delta_indices=list(range(H)), modality_keys=KEYS[:1]),
        "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
    }
    if with_mask:
        cfg["loss_mask"] = ModalityConfig(delta_indices=list(range(H)), modality_keys=KEYS[:1])
    return cfg


def _episode_df(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state.left_joint_positions": [np.full(6, i, np.float32) for i in range(n)],
            "action.left_joint_positions": [np.full(6, i, np.float32) for i in range(n)],
            "loss_mask.left_joint_positions": [
                np.array([float(i >= 3)], np.float32) for i in range(n)
            ],
            "language.task": ["lift"] * n,
        }
    )


def test_extract_step_data_passes_the_mask_per_chunk_step() -> None:
    step = extract_step_data(_episode_df(), 1, _configs(True), EmbodimentTag.NEW_EMBODIMENT)
    m = step.action_loss_mask["left_joint_positions"]
    assert m.shape == (H, 1)
    np.testing.assert_array_equal(m[:, 0], [0, 0] + [1] * (H - 2))  # frames 1..16, onset at 3
    no_mask = extract_step_data(_episode_df(), 1, _configs(False), EmbodimentTag.NEW_EMBODIMENT)
    assert no_mask.action_loss_mask is None


def _bare_loader(tmp_path: Path, modality_meta: dict, df: pd.DataFrame) -> LeRobotEpisodeLoader:
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    df.to_parquet(tmp_path / "data/chunk-000/episode_000000.parquet")
    loader = object.__new__(LeRobotEpisodeLoader)  # skip metadata/stats loading
    loader.dataset_path = tmp_path
    loader.chunk_size = 1000
    loader.data_path_pattern = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    loader.modality_meta = modality_meta
    loader.modality_configs = {k: v for k, v in _configs(True).items() if k != "language"}
    return loader


def test_loader_reads_mask_column_or_falls_back_to_ones(tmp_path: Path) -> None:
    n = 5
    df = pd.DataFrame(
        {
            "observation.state": [np.arange(6, dtype=np.float32)] * n,
            "action": [np.arange(6, dtype=np.float32)] * n,
            "loss_mask": [np.array([0.0, 1.0], np.float32)] * n,  # [left, right]
        }
    )
    meta = {
        "state": {"left_joint_positions": {"start": 0, "end": 6}},
        "action": {"left_joint_positions": {"start": 0, "end": 6}},
    }
    with_block = {
        **meta,
        "loss_mask": {"left_joint_positions": {"start": 0, "end": 1, "original_key": "loss_mask"}},
    }
    out = _bare_loader(tmp_path / "a", with_block, df)._load_parquet_data(0)
    assert np.stack(out["loss_mask.left_joint_positions"]).tolist() == [[0.0]] * n
    out = _bare_loader(tmp_path / "b", meta, df)._load_parquet_data(0)  # e.g. sim demos
    assert np.stack(out["loss_mask.left_joint_positions"]).tolist() == [[1.0]] * n
