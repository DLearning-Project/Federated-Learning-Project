"""Tests for fedavg.py: partitions and weighted averaging (CPU, synthetic, seconds)."""
import numpy as np
import pandas as pd
import pytest
import torch

import fedavg


# --- weighted average -------------------------------------------------------------

def test_average_weights_by_sample_count():
    a = {"w": torch.tensor([0.0, 0.0]), "b": torch.tensor(1.0)}
    b = {"w": torch.tensor([3.0, 6.0]), "b": torch.tensor(4.0)}
    avg = fedavg.average_states([a, b], [100, 200])
    assert torch.allclose(avg["w"], torch.tensor([2.0, 4.0]))
    assert torch.allclose(avg["b"], torch.tensor(3.0))


def test_average_equal_counts_is_plain_mean():
    states = [{"w": torch.tensor([float(i)])} for i in range(3)]
    assert fedavg.average_states(states, [5, 5, 5])["w"].item() == pytest.approx(1.0)


def test_average_keeps_integer_buffers_and_dtype():
    a = {"w": torch.tensor([1.0]), "bn.num_batches_tracked": torch.tensor(10)}
    b = {"w": torch.tensor([3.0]), "bn.num_batches_tracked": torch.tensor(30)}
    avg = fedavg.average_states([a, b], [1, 1])
    assert avg["bn.num_batches_tracked"].dtype == torch.int64
    assert avg["bn.num_batches_tracked"].item() == 30  # the largest count, not an average
    assert avg["w"].dtype == torch.float32


def test_average_rejects_mismatched_keys():
    with pytest.raises(ValueError):
        fedavg.average_states([{"w": torch.zeros(1)}, {"v": torch.zeros(1)}], [1, 1])


def test_aggregation_weights_sum_to_one():
    w = fedavg.aggregation_weights([240, 160, 100])
    assert w == pytest.approx([0.48, 0.32, 0.20])


# --- partitions -------------------------------------------------------------------

def toy_rows():
    """Training rows shaped like the manifest: ship clips on 3 days, 2 noise sessions of 100-window files."""
    rows = []
    for day, n in (("20220624", 30), ("20220625", 20), ("20220626", 120), ("20220628", 80)):
        for i in range(n):
            rec = f"{day}1200{i // 10:02d}"
            rows.append({"label": 1, "group": f"ship/{day}120000", "recording": rec})
    for sess, files in (("DATA0001", range(132, 134)), ("DATA0002", range(145, 147))):
        for f in files:
            for _ in range(100):
                rows.append({"label": 0, "group": f"noise/{sess}/DATA{f:04d}", "recording": f"{sess}/DATA{f:04d}"})
    return pd.DataFrame(rows)


def _check_cover(parts, n):
    flat = np.concatenate(parts)
    assert len(flat) == n and len(np.unique(flat)) == n  # every row in exactly one client


def test_iid_partition_covers_and_stratifies():
    df = toy_rows()
    parts = fedavg.partition_iid(df["label"].to_numpy(), clients=3, seed=1)
    _check_cover(parts, len(df))
    share = [df["label"].to_numpy()[p].mean() for p in parts]
    assert max(share) - min(share) < 0.02
    assert max(map(len, parts)) - min(map(len, parts)) <= 2


def test_iid_partition_is_seeded():
    y = toy_rows()["label"].to_numpy()
    a, b = fedavg.partition_iid(y, 3, seed=7), fedavg.partition_iid(y, 3, seed=7)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))


def test_day_partition_ships_by_day_and_noise_in_whole_files():
    df = toy_rows()
    parts = fedavg.partition_by_day(df, fedavg.DAY_CLIENTS)
    _check_cover(parts, len(df))
    ship = df["label"].to_numpy() == 1
    days = df["recording"].str[:8].to_numpy()
    for p, client_days in zip(parts, fedavg.DAY_CLIENTS):
        assert set(days[p][ship[p]]) == set(client_days)
    files = df["recording"].to_numpy()
    owner = {}
    for c, p in enumerate(parts):
        for f in set(files[p][~ship[p]]):
            assert f not in owner  # a background file is never split between clients
            owner[f] = c
    # Every client gets some background, and noise blocks are contiguous in time order.
    order = sorted(owner)
    assert len(set(owner.values())) == 3
    assert [owner[f] for f in order] == sorted(owner[f] for f in order)


def test_day_partition_noise_tracks_vessel_share():
    df = toy_rows()
    parts = fedavg.partition_by_day(df, fedavg.DAY_CLIENTS)
    y = df["label"].to_numpy()
    vessel = np.array([y[p].sum() for p in parts], float)
    noise = np.array([(y[p] == 0).sum() for p in parts], float)
    # Background is handed out in 100-window files, so the share can only roughly follow.
    assert np.allclose(noise / noise.sum(), vessel / vessel.sum(), atol=0.15)
