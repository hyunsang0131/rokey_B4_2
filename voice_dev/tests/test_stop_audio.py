import json

import numpy as np
import pytest

from main import _print_stop_update
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import OperationState, StopDetector, StopUpdate
from voice_core.vad import SpeechSegment, VADUpdate


class FakeStopDetector:
    sample_rate = 16_000

    def __init__(self):
        self.sample_cursor = 0
        self.frames = []
        self.reset_count = 0

    def process_frame(self, frame, _operation, now=None, sample_index=None):
        del _operation
        del now
        assert sample_index == self.sample_cursor
        self.frames.append((sample_index, frame.copy()))
        self.sample_cursor += frame.size
        return StopUpdate(
            result_type="partial",
            recognized_text="",
            normalized_text="",
            candidate_phrase=None,
            candidate_started=False,
            candidate_duration_ms=None,
            candidate_cancel_reason=None,
            duplicate_blocked=False,
            event=None,
            reason="no exact stop phrase match",
            audio_sample_index=self.sample_cursor,
            frame_processing_seconds=0.0,
        )

    def reset(self, sample_cursor=None):
        self.reset_count += 1
        if sample_cursor is not None:
            self.sample_cursor = sample_cursor

    def finalize(self, operation_context, now=None, *, vad_end=False):
        assert vad_end
        return StopUpdate(
            "final", "", "", None, False, None, None, False, None,
            "no exact stop phrase match", self.sample_cursor, 0.0,
        )


class FakeVAD:
    sample_rate = 16_000
    threshold = 0.5

    def __init__(self, updates_by_cursor=None):
        self.sample_cursor = 0
        self.updates_by_cursor = updates_by_cursor or {}
        self.reset_count = 0

    def process_frame(self, frame):
        self.sample_cursor += frame.size
        return self.updates_by_cursor.get(self.sample_cursor, [])

    def reset(self, sample_cursor=None):
        self.reset_count += 1
        if sample_cursor is not None:
            self.sample_cursor = sample_cursor


def _speech_started(sample_index):
    return VADUpdate(
        probability=0.91,
        speech_started_sample=sample_index,
        speech_ended=None,
        active_start_sample=sample_index,
        state="speech",
    )


def _speech_ended(end_sample, valid):
    return VADUpdate(
        probability=0.1,
        speech_started_sample=None,
        speech_ended=SpeechSegment(
            start_sample=max(0, end_sample - 3200),
            end_sample=end_sample,
            valid=valid,
            too_long=False,
        ),
        active_start_sample=None,
        state="idle",
    )


def test_vad_off_dispatches_each_frame_once():
    detector = FakeStopDetector()
    pipeline = StopAudioPipeline(detector, pre_roll_ms=500)
    frame = np.arange(320, dtype=np.int16)

    result = pipeline.process_frame(
        frame,
        OperationState.IDLE.value,
        sample_index=0,
    )

    assert len(result.stop_updates) == 1
    assert not result.vad_updates
    assert len(detector.frames) == 1
    np.testing.assert_array_equal(detector.frames[0][1], frame)


def test_vad_suppresses_non_speech_but_keeps_bounded_preroll_history():
    detector = FakeStopDetector()
    vad = FakeVAD()
    pipeline = StopAudioPipeline(detector, vad=vad, pre_roll_ms=500)

    for index in range(60):
        result = pipeline.process_frame(
            np.full(320, index, dtype=np.int16),
            OperationState.IDLE.value,
            sample_index=index * 320,
        )

    assert not result.stop_updates
    assert pipeline._history_samples <= 16_000 * 0.6
    assert detector.frames == []
    assert vad.sample_cursor == 60 * 320


def test_speech_start_replays_preroll_and_current_pcm_once():
    detector = FakeStopDetector()
    vad = FakeVAD(
        {
            16_640: [_speech_started(16_000)],
        }
    )
    pipeline = StopAudioPipeline(detector, vad=vad, pre_roll_ms=500)
    source = np.arange(16_960, dtype=np.int16)

    result = None
    for start in range(0, 16_640, 320):
        result = pipeline.process_frame(
            source[start : start + 320],
            OperationState.IDLE.value,
            sample_index=start,
        )

    assert result is not None
    assert result.speech_started_sample == 16_000
    assert result.speech_ended_sample is None
    assert result.pre_roll_start_sample == 8_000
    assert result.pre_roll_end_sample == 16_640
    assert len(result.stop_updates) == 27
    assert [start for start, _ in detector.frames] == list(range(8_000, 16_640, 320))

    next_result = pipeline.process_frame(
        source[16_640:16_960],
        OperationState.IDLE.value,
        sample_index=16_640,
    )
    assert len(next_result.stop_updates) == 1
    processed = np.concatenate([frame for _, frame in detector.frames])
    np.testing.assert_array_equal(processed, source[8_000:16_960])


def test_speech_end_resets_recognizer_even_for_short_invalid_segment():
    detector = FakeStopDetector()
    vad = FakeVAD(
        {
            320: [_speech_started(0)],
            640: [_speech_ended(500, valid=False)],
        }
    )
    pipeline = StopAudioPipeline(detector, vad=vad, pre_roll_ms=0)

    pipeline.process_frame(
        np.ones(320, dtype=np.int16),
        OperationState.IDLE.value,
        sample_index=0,
    )
    ended = pipeline.process_frame(
        np.ones(320, dtype=np.int16),
        OperationState.IDLE.value,
        sample_index=320,
    )

    assert ended.speech_ended_sample == 500
    assert [update.result_type for update in ended.stop_updates] == ["partial", "final"]
    assert detector.reset_count == 2
    assert not pipeline.speech_active


def test_duplicate_frame_is_discarded_and_sample_gap_resets_state():
    detector = FakeStopDetector()
    pipeline = StopAudioPipeline(detector)
    frame = np.ones(320, dtype=np.int16)

    pipeline.process_frame(frame, OperationState.IDLE.value, sample_index=0)
    duplicate = pipeline.process_frame(
        frame,
        OperationState.IDLE.value,
        sample_index=0,
    )
    gap = pipeline.process_frame(
        frame,
        OperationState.IDLE.value,
        sample_index=640,
    )

    assert duplicate.duplicate_frame
    assert gap.gap_samples == 320
    assert [start for start, _ in detector.frames] == [0, 640]
    assert detector.reset_count == 1


def test_sample_gap_resets_stop_vad_cursor_and_speech_state():
    detector = FakeStopDetector()
    vad = FakeVAD()
    pipeline = StopAudioPipeline(detector, vad=vad, pre_roll_ms=500)

    pipeline.process_frame(
        np.ones(320, dtype=np.int16),
        OperationState.IDLE.value,
        sample_index=0,
    )
    gap = pipeline.process_frame(
        np.ones(320, dtype=np.int16),
        OperationState.IDLE.value,
        sample_index=640,
    )

    assert gap.gap_samples == 320
    assert vad.reset_count == 1
    assert vad.sample_cursor == 960
    assert detector.sample_cursor == 640


class PendingStopRecognizer:
    def __init__(self, final_text, partial_text="시"):
        self.final_text = final_text
        self.partial_text = partial_text
        self.calls = []
        self.pending = False

    def AcceptWaveform(self, audio):
        self.calls.append("audio")
        self.pending = True
        return False

    def PartialResult(self):
        return json.dumps({"partial": self.partial_text}, ensure_ascii=False)

    def FinalResult(self):
        self.calls.append("final")
        return json.dumps(
            {"text": self.final_text if self.pending else ""}, ensure_ascii=False
        )

    def Reset(self):
        self.calls.append("reset")
        self.pending = False


@pytest.mark.parametrize(
    ("final_text", "operation", "expected_event", "matched"),
    [
        ("멈춰!", "IDLE", "STOP", True),
        ("", "IDLE", None, False),
        ("멈춰 라고 말했어", "IDLE", None, False),
        ("그만 따라", "IDLE", None, True),
        ("그만 따라", "POURING", "STOP_POUR", True),
    ],
)
@pytest.mark.parametrize("same_frame", [False, True])
def test_normal_vad_end_processes_final_text(
    final_text, operation, expected_event, matched, same_frame, capsys
):
    recognizer = PendingStopRecognizer(final_text)
    detector = StopDetector("/unused", recognizer=recognizer, detection_mode="stable")
    start = _speech_started(0)
    end = _speech_ended(320, valid=True)
    vad = FakeVAD({320: [start, end]} if same_frame else {320: [start], 640: [end]})
    pipeline = StopAudioPipeline(detector, vad=vad)
    frame = np.zeros(320, dtype=np.int16)

    result = pipeline.process_frame(frame, operation, sample_index=0, now=1.0)
    if not same_frame:
        assert all(update.event is None for update in result.stop_updates)
        result = pipeline.process_frame(frame, operation, sample_index=320, now=1.1)

    partial, final = result.stop_updates
    assert partial.event is None
    assert final.result_type == "final"
    assert final.recognized_text == final_text
    assert final.phrase_matched is matched
    assert (final.event.event_type.value if final.event else None) == expected_event
    assert recognizer.calls[-3:] == ["audio", "final", "reset"]
    assert final.audio_sample_index == (320 if same_frame else 640)
    assert not pipeline.speech_active
    _print_stop_update(final, False, final_text)
    assert capsys.readouterr().out == ""
    _print_stop_update(final, True, final_text)
    debug = capsys.readouterr().out
    assert f"[STOP FINAL] text={final_text!r} normalized={final.normalized_text!r}" in debug
    assert f"empty={not final_text} matched={matched} event={expected_event or 'none'}" in debug
    assert f"reason={final.reason!r}" in debug


@pytest.mark.parametrize(("mode", "expected_event"), [("stable", False), ("partial", False), ("final", True)])
def test_finalize_outside_vad_end_keeps_existing_mode_policy(mode, expected_event):
    recognizer = PendingStopRecognizer("멈춰")
    detector = StopDetector("/unused", recognizer=recognizer, detection_mode=mode)
    detector.process_frame(np.zeros(320, dtype=np.int16), "IDLE")

    assert (detector.finalize("IDLE").event is not None) is expected_event


def test_final_result_does_not_repeat_a_partial_stop_event():
    recognizer = PendingStopRecognizer("멈춰", partial_text="멈춰")
    detector = StopDetector("/unused", recognizer=recognizer, detection_mode="stable")
    vad = FakeVAD({320: [_speech_started(0)], 640: [_speech_ended(640, valid=True)]})
    pipeline = StopAudioPipeline(detector, vad=vad)
    frame = np.zeros(320, dtype=np.int16)

    pipeline.process_frame(frame, "IDLE", sample_index=0, now=1.0)
    result = pipeline.process_frame(frame, "IDLE", sample_index=320, now=1.5)

    partial, final = result.stop_updates
    assert partial.event is not None
    assert final.event is None
    assert final.duplicate_blocked


def test_audio_gap_discards_pending_stop_without_finalizing():
    recognizer = PendingStopRecognizer("멈춰")
    detector = StopDetector("/unused", recognizer=recognizer, detection_mode="stable")
    pipeline = StopAudioPipeline(detector, vad=FakeVAD({320: [_speech_started(0)]}))
    frame = np.zeros(320, dtype=np.int16)
    pipeline.process_frame(frame, "IDLE", sample_index=0)
    assert recognizer.pending

    gap = pipeline.process_frame(frame, "IDLE", sample_index=640)

    assert gap.gap_samples == 320
    assert not gap.stop_updates
    assert recognizer.calls == ["reset", "audio", "reset"]
    assert not recognizer.pending
