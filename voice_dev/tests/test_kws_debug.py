import numpy as np
import pytest

from main import (
    _count_pcm16_saturation,
    _dbfs,
    _format_pcm16_saturation,
    _print_changed_partial,
    _print_wake_debug_result,
    build_parser,
)
from voice_core.wake_detector import WakeDebugResult


def test_kws_test_accepts_debug_option():
    args = build_parser().parse_args(["kws-test", "--debug"])

    assert args.command == "kws-test"
    assert args.debug
    assert args.model == "en"
    assert args.detection_mode == "stable" and args.match_mode == "prefix"


def test_kws_test_can_select_english_grammar_model():
    args = build_parser().parse_args(
        ["kws-test", "--model", "en", "--grammar", "--debug"]
    )

    assert args.model == "en"
    assert args.grammar
    assert args.debug


def test_kws_test_can_select_unknown_grammar_alternative():
    args = build_parser().parse_args(
        ["kws-test", "--model", "en", "--grammar-unk", "--debug"]
    )

    assert args.grammar_unk
    assert not args.grammar


@pytest.mark.parametrize("stability_ms", [200, 300, 500])
def test_kws_test_can_select_detection_mode_and_stability(stability_ms):
    args = build_parser().parse_args(
        [
            "kws-test",
            "--model",
            "en",
            "--detection-mode",
            "stable",
            "--stability-ms",
            str(stability_ms),
        ]
    )

    assert args.detection_mode == "stable"
    assert args.stability_ms == stability_ms


def test_kws_test_accepts_final_detection_mode():
    args = build_parser().parse_args(["kws-test", "--detection-mode", "final"])

    assert args.detection_mode == "final"


def test_kws_test_accepts_prefix_match_mode():
    args = build_parser().parse_args(
        ["kws-test", "--model", "en", "--match-mode", "prefix"]
    )

    assert args.match_mode == "prefix"


def test_grammar_options_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["kws-test", "--model", "en", "--grammar", "--grammar-unk"]
        )


def test_changed_partial_is_printed_once(capsys):
    result = WakeDebugResult(
        result_type="partial",
        recognized_text="헬로",
        normalized_text="헬로",
        matched=False,
        reason="정규화 텍스트에 정확한 호출어가 없습니다.",
    )

    previous = _print_changed_partial(result, "")
    assert previous == "헬로"
    assert "[VOSK PARTIAL] 헬로" in capsys.readouterr().out

    previous = _print_changed_partial(result, previous)
    assert previous == "헬로"
    assert capsys.readouterr().out == ""


def test_dbfs_uses_int16_full_scale():
    assert _dbfs(16_384) == "-6.0"
    assert _dbfs(0) == "-inf"


def test_pcm16_saturation_counts_positive_and_negative_full_scale():
    frame = np.array([0, 32766, 32767, -32767, -32768], dtype=np.int16)

    assert _count_pcm16_saturation(frame) == 2
    assert _format_pcm16_saturation(2, frame.size) == "2/5 (40.000%)"
    assert _format_pcm16_saturation(0, 0) == "0/0 (n/a)"


def test_debug_output_separates_match_from_single_kws_event(capsys):
    result = WakeDebugResult(
        result_type="partial",
        recognized_text="jarvis",
        normalized_text="jarvis",
        matched=True,
        reason="exact match",
        new_detection=True,
        wake_phrase="jarvis",
        prefix_matched=True,
    )

    _print_wake_debug_result(result)
    _print_wake_debug_result(
        WakeDebugResult(
            result_type="result",
            recognized_text="jarvis",
            normalized_text="jarvis",
            matched=True,
            reason="exact match",
            new_detection=False,
            wake_phrase="jarvis",
            prefix_matched=True,
            word_confidences=(("jarvis", 0.91),),
        )
    )

    output = capsys.readouterr().out
    assert output.count("[KWS CHECK] contains: MATCH") == 2
    assert output.count("[KWS EVENT]") == 1
    assert "[VOSK WORD CONF] jarvis=0.910" in output


def test_candidate_diagnostics_include_start_cancel_and_timing(capsys):
    _print_wake_debug_result(
        WakeDebugResult(
            result_type="partial",
            recognized_text="jarvis",
            normalized_text="jarvis",
            matched=True,
            reason="candidate",
            candidate_started=True,
        )
    )
    _print_wake_debug_result(
        WakeDebugResult(
            result_type="partial",
            recognized_text="[unk]",
            normalized_text="unk",
            matched=False,
            reason="candidate cancelled",
            candidate_duration_ms=240.0,
            candidate_cancel_reason="인식 결과가 'unk'로 변경되어 후보가 취소됨",
        )
    )
    _print_wake_debug_result(
        WakeDebugResult(
            result_type="partial",
            recognized_text="jarvis",
            normalized_text="jarvis",
            matched=True,
            reason="candidate confirmed",
            new_detection=True,
            candidate_confirmed=True,
            candidate_duration_ms=300.0,
            detection_latency_ms=300.0,
        )
    )

    output = capsys.readouterr().out
    assert "[KWS CANDIDATE] STARTED at " in output
    assert "CANCELLED after 240.0 ms" in output
    assert "CONFIRMED at " in output
    assert "held 300.0 ms; detection latency 300.0 ms" in output


def test_debug_output_shows_match_mode_prefix_and_rejection_reason(capsys):
    _print_wake_debug_result(
        WakeDebugResult(
            result_type="partial",
            recognized_text="unk jarvis",
            normalized_text="unk jarvis",
            matched=False,
            reason="첫 1개 토큰이 정확히 'jarvis'가 아닙니다.",
            match_mode="prefix",
            prefix_matched=False,
            candidate_rejection_reason="첫 1개 토큰이 정확히 'jarvis'가 아닙니다.",
        )
    )

    output = capsys.readouterr().out
    assert "[KWS MATCH MODE] prefix" in output
    assert "[KWS START POSITION] NO MATCH" in output
    assert "[KWS CANDIDATE] REJECTED:" in output


@pytest.mark.parametrize("flags,grammar", [
    ([], ["jarvis", "[unk]"]),
    (["--grammar"], ["jarvis"]),
    (["--no-grammar"], None),
])
def test_kws_cli_default_uses_hello_rocky_and_respects_grammar_override(flags, grammar, monkeypatch):
    import main

    args = build_parser().parse_args(["kws-test", *flags])
    config = main._load_config(main.DEFAULT_CONFIG)
    monkeypatch.setattr(main, "_audio_settings", lambda *a: (None, 16000, 320, "mock device"))

    class Probed(Exception):
        pass

    def probe(model, **settings):
        assert "vosk-model-small-en-us-0.15" in model
        assert settings["wake_phrase"] == "jarvis"
        assert settings["grammar"] == grammar
        raise Probed

    monkeypatch.setattr(main, "WakeWordDetector", probe)
    with pytest.raises(Probed):
        main.test_wake_detector(config, None, model_name=args.model, grammar=args.grammar,
                                grammar_unk=args.grammar_unk)
