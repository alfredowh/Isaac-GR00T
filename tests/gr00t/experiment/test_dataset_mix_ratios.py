"""--dataset-mix-ratios: one spec per dataset path, weights = expected share of samples."""

from types import SimpleNamespace

from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
from gr00t.experiment.launch_finetune import build_dataset_specs
import numpy as np
import pytest


class _FakeShardedDataset:
    def __init__(self, shard_lengths: list[int]):
        self.shard_lengths = shard_lengths

    def __len__(self) -> int:
        return len(self.shard_lengths)

    def get_shard_length(self, i: int) -> int:
        return self.shard_lengths[i]


def _factory_weights(specs: list[dict], datasets_by_path: dict) -> tuple[list, list[float]]:
    """Same weighting as DatasetFactory.build: relative shard count within a spec * mix_ratio."""
    datasets, weights = [], []
    for spec in specs:
        per_spec = [datasets_by_path[p] for p in spec["dataset_paths"]]
        lengths = np.array([len(d) for d in per_spec])
        for d, rel in zip(per_spec, lengths / lengths.sum()):
            datasets.append(d)
            weights.append(rel * spec["mix_ratio"])
    return datasets, weights


def _sample_share(datasets: list, weights: list[float], n: int = 200_000) -> np.ndarray:
    mixture = SimpleNamespace(
        datasets=datasets, weights=weights, seed=0, epoch=0, training=True, num_shards_per_epoch=n
    )
    schedule = ShardedMixtureDataset.generate_shard_sampling_schedule(mixture)
    samples = np.zeros(len(datasets))
    for ds_idx, shard_idx in schedule:
        samples[ds_idx] += datasets[ds_idx].get_shard_length(shard_idx)
    return samples / samples.sum()


def test_without_ratios_keeps_single_size_weighted_spec():
    specs = build_dataset_specs(["a", "b"], "new_embodiment")
    assert specs == [
        {"dataset_paths": ["a", "b"], "mix_ratio": 1.0, "embodiment_tag": "new_embodiment"}
    ]


def test_ratios_make_one_spec_per_path():
    specs = build_dataset_specs(["sim", "real"], "new_embodiment", [0.7, 0.3])
    assert [s["dataset_paths"] for s in specs] == [["sim"], ["real"]]
    assert [s["mix_ratio"] for s in specs] == [0.7, 0.3]


@pytest.mark.parametrize("ratios", [[0.7], [0.7, 0.3, 0.1], [0.7, 0.0]])
def test_bad_ratios_rejected(ratios):
    with pytest.raises(ValueError):
        build_dataset_specs(["sim", "real"], "new_embodiment", ratios)


def test_mix_ratios_set_sample_share_independent_of_size():
    # Big dataset with full shards vs. small one with fewer, shorter shards.
    big = _FakeShardedDataset([1024] * 300)
    small = _FakeShardedDataset([1000] * 21 + [400])
    by_path = {"sim": big, "real": small}

    natural = _sample_share(*_factory_weights(build_dataset_specs(["sim", "real"], "e"), by_path))
    real_frames = sum(small.shard_lengths) / (sum(small.shard_lengths) + sum(big.shard_lengths))
    assert natural[1] == pytest.approx(real_frames, abs=0.01)

    mixed = _sample_share(
        *_factory_weights(build_dataset_specs(["sim", "real"], "e", [0.7, 0.3]), by_path)
    )
    assert mixed == pytest.approx([0.7, 0.3], abs=0.01)
