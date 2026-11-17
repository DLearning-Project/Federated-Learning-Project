"""Tests for evaluate.py: k-of-n alert rule, false alarms per hour, pass detection, run-once guard."""
import numpy as np
import pandas as pd
import pytest

import evaluate


def test_alerts_need_k_of_last_n_windows():
    above = np.array([1, 0, 1, 0, 0, 1, 1], bool)
    alerts = evaluate.alerts_k_of_n(above, k=2, n=3)
    assert alerts.tolist() == [False, False, True, False, False, False, True]
    assert evaluate.count_events(alerts) == 2


def test_one_of_one_is_every_window_above():
    above = np.array([1, 1, 0, 1], bool)
    alerts = evaluate.alerts_k_of_n(above, k=1, n=1)
    assert alerts.tolist() == above.tolist()
    assert evaluate.count_events(alerts) == 2  # a run of two, then one


def _noise(file, scores):
    return pd.DataFrame({"clip_id": file, "offset_s": [f"{3.0 * i:.1f}" for i in range(len(scores))],
                         "label": 0, "score": scores})


def test_false_alarms_per_hour_counts_events_per_file():
    df = pd.concat([_noise("n/A.WAV", [0.9, 0.9, 0.1, 0.1, 0.9, 0.9]),   # 2 events
                    _noise("n/B.WAV", [0.1] * 6)])                        # none
    out = evaluate.background_false_alarms(df, threshold=0.5, k=2, n=3)
    assert out["events"] == 2
    assert out["hours"] == pytest.approx(12 * 3 / 3600)
    assert out["false_alarms_per_hour"] == pytest.approx(2 / (12 * 3 / 3600))
    assert out["by_file"]["n/A.WAV"]["events"] == 2


def test_windows_are_ordered_by_offset_not_row_order():
    df = _noise("n/A.WAV", [0.9, 0.1, 0.9]).iloc[[2, 0, 1]]  # shuffled rows
    out = evaluate.background_false_alarms(df, threshold=0.5, k=2, n=2)
    assert out["events"] == 0  # in time order 0.9, 0.1, 0.9: never 2 in a row


def _ship(rec, src, n, idx, score, dist="N"):
    return {"clip_id": f"KaiYuan/other/{rec}_S_{src}_{n}_label__0__{idx}.wav", "offset_s": "0.0",
            "label": 1, "score": score, "sources": src.replace("_", ":"), "closest_distance": dist}


def test_passes_are_grouped_and_ordered_by_clip_number():
    rows = [_ship("20220624102345", "No7_M_W", 0, i, s) for i, s in zip((3, 1, 2), (0.9, 0.1, 0.9))]
    rows += [_ship("20220624102345", "No7_M_W", 1, 1, 0.9)]          # another pass, 1 clip
    rows += [_ship("20220624110000", "SpeedBoat_F_W", 0, i, 0.2, "F") for i in (1, 2, 3)]
    out = evaluate.vessel_passes(pd.DataFrame(rows), threshold=0.5, k=2, n=3)
    assert out["passes"] == 3
    # pass 1 in clip order: 0.1, 0.9, 0.9 -> alert; pass 2 has 1 clip, cannot reach 2 of 3; pass 3 never
    assert out["detected"] == 1
    assert out["passes_shorter_than_k"] == 1
    assert out["by_closest_distance"]["F"] == {"passes": 1, "detected": 0, "share": 0.0}
    assert out["detected_share"] == pytest.approx(1 / 3)


def test_refuses_a_second_test_evaluation(tmp_path):
    (tmp_path / "test_scores.csv").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already"):
        evaluate.guard_single_evaluation(tmp_path)


def test_previous_evaluations_are_listed(tmp_path):
    (tmp_path / "test_bf16_evaluation.json").write_text("{}", encoding="utf-8")
    assert evaluate.previous_test_evaluations(tmp_path) == ["test_bf16_evaluation.json"]


def test_time_to_first_alert_is_measured_from_the_pass_start():
    # clip order 0.1, 0.9, 0.9 -> 2 of 3 first fires at the 3rd window, i.e. 9 s into the pass
    rows = [_ship("20220624102345", "No7_M_W", 0, i, s) for i, s in zip((1, 2, 3), (0.1, 0.9, 0.9))]
    rows += [_ship("20220624110000", "SpeedBoat_F_W", 0, i, s) for i, s in zip((1, 2), (0.9, 0.9))]  # 6 s
    out = evaluate.vessel_passes(pd.DataFrame(rows), threshold=0.5, k=2, n=3)
    assert out["seconds_to_alert"] == {"median": 7.5, "p90": pytest.approx(8.7), "max": 9.0}
    assert out["earliest_possible_s"] == 6.0


def test_compare_rules_lists_each_rule_on_the_same_scores():
    noise = _noise("n/A.WAV", [0.9, 0.9, 0.1, 0.1, 0.9, 0.1])
    ship = pd.DataFrame([_ship("20220624102345", "No7_M_W", 0, i, 0.9) for i in (1, 2, 3, 4)])
    out = evaluate.compare_rules(pd.concat([noise, ship]), threshold=0.5, rules=[(1, 1), (2, 3), (4, 5)])
    assert [r["rule"] for r in out] == ["1 of 1", "2 of 3", "4 of 5"]
    assert [r["false_alarms_per_hour"] for r in out] == pytest.approx([2 / (18 / 3600), 1 / (18 / 3600), 0.0])
    assert [r["passes_detected"] for r in out] == [1, 1, 1]
    assert [r["earliest_possible_s"] for r in out] == [3.0, 6.0, 12.0]


@pytest.mark.parametrize("existing", ["test_scores.csv", "test_portia_scores.csv", "test_craft_evaluation.json"])
def test_craft_test_evaluation_runs_only_once(tmp_path, existing):
    (tmp_path / existing).write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already"):
        evaluate.evaluate_craft_test(tmp_path, tmp_path)
