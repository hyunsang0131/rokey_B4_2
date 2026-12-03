from korean_stop_eval import score


def test_scores_dual_latency_duplicates_and_false_alarms():
    events = [
        dict(event="STOP", sample=8000),
        dict(event="STOP", sample=32000, inference_seconds=0.25),
        dict(event="STOP_POUR", sample=35200),
        dict(event="STOP", sample=40000),
    ]
    assert score(events, "STOP", (1.0, 2.0)) == dict(
        hits=1, misses=0, duplicates=1, false_alarms=2,
        start_latency_s=1.25, end_latency_s=0.25,
    )


def test_negative_missing_labels_and_early_partial():
    event = dict(event="STOP", sample=24000)
    assert score([event], None)["false_alarms"] == 1
    assert score([], "STOP") is None
    assert score([], "STOP_POUR", (1, 2))["misses"] == 1
    assert score([event], "STOP", (1, 2))["end_latency_s"] == -0.5
