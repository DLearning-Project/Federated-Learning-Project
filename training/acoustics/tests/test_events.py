"""Tests for the event rule (SDD Table 2.5): open on k of the last n windows >= t_on; close after
m windows in a row < t_off, or when the event reaches max_windows. infer.track_events is shipped in the
package; evaluate.py uses the same function."""
import numpy as np
import pandas as pd
import pytest

import evaluate
import infer

T_ON = 0.9


def ids(scores, k=2, n=3, t_off=0.5, m=2, max_windows=100):
    return infer.track_events(np.array(scores, float), T_ON, k, n, t_off, m, max_windows).tolist()


def test_opens_on_k_of_n_and_closes_after_m_windows_below_t_off():
    #           0    1     2     3    4    5     6    7    8
    s = [0.95, 0.1, 0.95, 0.6, 0.4, 0.95, 0.3, 0.2, 0.1]
    # opens at 2 (2 of the last 3 above); 3 is below t_on but above t_off -> stays open;
    # 4 below t_off (1), 5 resets, 6 and 7 below t_off -> closes at 7 (closing window is in the event)
    assert ids(s) == [0, 0, 1, 1, 1, 1, 1, 1, 0]


def test_history_restarts_after_a_close():
    # closes at 3; window 4 alone must not reopen it with the old window 2 still in the last 3
    s = [0.95, 0.95, 0.1, 0.1, 0.95, 0.1, 0.95]
    assert ids(s, m=2) == [0, 1, 1, 1, 0, 0, 2]


def test_max_windows_closes_a_long_event_and_a_new_one_can_open():
    s = [0.95] * 7
    assert ids(s, k=2, n=2, max_windows=3) == [0, 1, 1, 1, 0, 2, 2]


def test_t_off_equal_to_t_on_and_m_one_closes_on_the_first_window_below():
    assert ids([0.95, 0.95, 0.5, 0.95], t_off=T_ON, m=1) == [0, 1, 1, 0]


def test_no_event_without_enough_windows():
    assert ids([0.95, 0.1, 0.1, 0.95], k=2, n=2) == [0, 0, 0, 0]


def _table():
    """Two background files and two vessel passes, in the shape evaluate._scores_with_manifest gives."""
    rows = []
    for f, sc in (("bgA", [0.1] * 10 + [0.95, 0.95, 0.1, 0.1] + [0.1] * 6), ("bgB", [0.1] * 20)):
        rows += [{"clip_id": f, "offset_s": str(3.0 * i), "label": 0, "score": s, "sources": "",
                  "closest_distance": ""} for i, s in enumerate(sc)]
    # pass 1: steady (one event); pass 2: a dip of 3 windows in the middle (splits if m <= 3)
    for name, sc in (("20210101_000000_1_5", [0.95] * 6), ("20210101_010000_1_5", [0.95] * 3 + [0.1] * 3 + [0.95] * 3)):
        rows += [{"clip_id": f"{name}_{i}.wav", "offset_s": "0.0", "label": 1, "score": s,
                  "sources": "SpeedBoat:N:S", "closest_distance": "N"} for i, s in enumerate(sc)]
    return pd.DataFrame(rows)


def test_close_rule_metrics_count_splits_false_events_and_close_delay(monkeypatch):
    t = _table()
    monkeypatch.setattr(evaluate, "_pass_groups", lambda df: [
        g.reset_index(drop=True) for _, g in df[df["label"] == 1].groupby(df["clip_id"].str[:15], sort=True)])
    r = evaluate.close_rule_metrics(t, T_ON, k=2, n=2, t_off=0.5, m=2, max_windows=200)
    assert r["passes"] == 2 and r["passes_detected"] == 2
    assert r["passes_split"] == 1                        # pass 2's 3-window dip closes the event
    assr = r["background"]
    assert assr["events"] == 1 and assr["windows_in_event"] == 3   # opens at the 2nd 0.95, closes 2 later
    # synthetic close: each pass followed by background; both passes end open; 2 windows below -> 6 s
    assert r["synthetic_close_s"]["median"] == pytest.approx(6.0)
    r4 = evaluate.close_rule_metrics(t, T_ON, k=2, n=2, t_off=0.5, m=4, max_windows=200)
    assert r4["passes_split"] == 0 and r4["synthetic_close_s"]["median"] == pytest.approx(12.0)


def test_event_classification_per_pass_uses_the_running_mean_over_event_windows(monkeypatch):
    t1 = _table()
    monkeypatch.setattr(evaluate, "_pass_groups", lambda df: [
        g.reset_index(drop=True) for _, g in df[df["label"] == 1].groupby(df["clip_id"].str[:15], sort=True)])
    ves = t1[t1["label"] == 1]
    # stage 2 scores: pass 1 small high, large low; pass 2 small low; labels: pass 1 small, pass 2 large
    first = ves["clip_id"].str.startswith("20210101_000000")
    t2 = pd.DataFrame({"clip_id": ves["clip_id"], "offset_s": ves["offset_s"],
                       "label_small_craft": np.where(first, 1, 0), "label_large_craft": np.where(first, 0, 1),
                       "score_small_craft": np.where(first, 0.9, 0.2), "score_large_craft": np.where(first, 0.1, 0.7)})
    out = evaluate.event_classification(t1, t2, T_ON, 2, 2, 0.5, 4, 200, {"small_craft": 0.5, "large_craft": 0.5})
    assert out["passes"] == 2 and out["passes_with_event"] == 2
    assert out["small_craft"]["all"]["yes"] == {"passes": 1, "correct": 1}
    assert out["small_craft"]["all"]["no"] == {"passes": 1, "correct": 1}
    assert out["large_craft"]["single_vessel"]["yes"] == {"passes": 1, "correct": 1}


def test_recent_window_answer_follows_a_late_large_ship():
    # one 20-window event: small craft throughout, a large ship only in the last 4 windows
    events = np.array([0] + [1] * 20 + [0])
    probs = np.full((22, 2), np.nan)
    probs[1:21, 0] = 0.9
    probs[1:21, 1] = 0.1
    probs[17:21, 1] = 0.9
    thr = np.array([0.5, 0.5])
    whole, yes_whole = infer.classify_events(events, probs, thr, recent=0)
    recent, yes_recent = infer.classify_events(events, probs, thr, recent=5)
    assert not yes_whole[1:21, 1].any()               # whole-event mean never reaches 0.5 for large
    assert yes_recent[19:21, 1].all() and not yes_recent[1:19, 1].any()  # last 5: 3 then 4 of 5 at 0.9
    assert recent[20, 1] == pytest.approx((0.1 + 4 * 0.9) / 5)
    assert yes_recent[1:21, 0].all()


def test_recent_window_mean_starts_from_the_events_own_windows():
    events = np.array([1, 1, 0, 2, 2, 2])
    probs = np.array([[1.0], [1.0], [np.nan], [0.0], [0.0], [0.6]])
    means, _ = infer.classify_events(events, probs, np.array([0.5]), recent=2)
    assert means[3, 0] == pytest.approx(0.0)          # event 2 does not see event 1's windows
    assert means[5, 0] == pytest.approx(0.3)          # last 2 windows of event 2
    assert means[1, 0] == pytest.approx(1.0)
