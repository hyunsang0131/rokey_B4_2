from pathlib import Path
from threading import Event

import numpy as np
import onnxruntime as ort
import pytest

from main import _VADDebugWindow, _recover_vad_overflow, build_parser
from voice_core.vad import SileroVAD, VADUpdate

MODEL_PATH = Path("/data/models/silero/silero_vad.onnx")


class FakeInput:
    def __init__(self, name):
        self.name = name


class FakeSession:
    def __init__(self, probabilities):
        self.probabilities = iter(probabilities)
        self.input_chunks = []
        self.input_states = []
        self.sample_rates = []

    def get_inputs(self):
        return [FakeInput("input"), FakeInput("state"), FakeInput("sr")]

    def get_outputs(self):
        return [FakeInput("output"), FakeInput("stateN")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, inputs):
        assert _outputs == ["output", "stateN"]
        self.input_chunks.append(inputs["input"])
        self.input_states.append(inputs["state"].copy())
        self.sample_rates.append(inputs["sr"].copy())
        return (
            np.asarray([[next(self.probabilities)]], dtype=np.float32),
            inputs["state"],
        )


def feed_samples(vad, value, sample_count):
    frame = np.full(sample_count, value, dtype=np.int16)
    return vad.process_frame(frame)


def test_reassembles_320_sample_frames_into_silero_512_sample_windows():
    session = FakeSession([0.1, 0.9])
    vad = SileroVAD("unused", session=session)

    assert feed_samples(vad, 1000, 320) == []
    first = feed_samples(vad, 1000, 320)
    assert len(first) == 1
    assert session.input_chunks[0].shape == (1, 576)
    assert session.input_chunks[0].dtype == np.float32
    assert np.count_nonzero(session.input_chunks[0][:, :64]) == 0
    np.testing.assert_allclose(
        session.input_chunks[0][:, 64:],
        np.full((1, 512), 1000 / 32768.0, dtype=np.float32),
    )
    assert first[0].probability == pytest.approx(0.1)

    assert feed_samples(vad, 1000, 320) == []
    second = feed_samples(vad, 1000, 320)
    assert second[0].speech_started_sample == 512
    assert vad.sample_cursor == 1280


def test_pcm16_normalization_maps_full_scale_to_float32_range():
    session = FakeSession([0.1])
    vad = SileroVAD("unused", session=session)
    frame = np.zeros(512, dtype=np.int16)
    frame[:3] = [-32768, 32767, 0]

    update = vad.process_frame(frame)[0]
    model_input = session.input_chunks[0]

    assert model_input.dtype == np.float32
    assert model_input.shape == (1, 576)
    assert model_input[0, 64:67] == pytest.approx([-1.0, 32767 / 32768, 0.0])
    assert update.normalized_min == -1.0
    assert update.normalized_max == pytest.approx(32767 / 32768)


def test_frame_reassembly_preserves_sample_order_without_loss_or_duplication():
    session = FakeSession([0.1, 0.1])
    vad = SileroVAD("unused", session=session)
    source = np.arange(1280, dtype=np.int16)

    for frame_start in range(0, source.size, 320):
        vad.process_frame(source[frame_start : frame_start + 320])

    reconstructed = np.concatenate(
        [model_input[0, 64:] for model_input in session.input_chunks]
    )
    expected = source[:1024].astype(np.float32) / 32768.0
    np.testing.assert_array_equal(reconstructed, expected)
    assert vad.sample_cursor == source.size
    assert vad.pending_samples == 256


def test_onnx_input_contract_and_recurrent_state_are_preserved():
    class StatefulSession(FakeSession):
        def run(self, _outputs, inputs):
            assert _outputs == ["output", "stateN"]
            self.input_chunks.append(inputs["input"])
            self.input_states.append(inputs["state"].copy())
            self.sample_rates.append(inputs["sr"].copy())
            return (
                np.asarray([[0.1]], dtype=np.float32),
                inputs["state"] + 1.0,
            )

    session = StatefulSession([])
    vad = SileroVAD("unused", session=session)
    vad.process_frame(np.zeros(512, dtype=np.int16))
    vad.process_frame(np.zeros(512, dtype=np.int16))

    assert [state.shape for state in session.input_states] == [
        (2, 1, 128),
        (2, 1, 128),
    ]
    assert np.count_nonzero(session.input_states[0]) == 0
    assert np.all(session.input_states[1] == 1.0)
    assert all(rate.shape == () and rate.item() == 16_000 for rate in session.sample_rates)
    assert all(chunk.dtype == np.float32 for chunk in session.input_chunks)
    assert all(chunk.shape == (1, 576) for chunk in session.input_chunks)
    assert np.count_nonzero(session.input_chunks[0][:, :64]) == 0
    np.testing.assert_array_equal(
        session.input_chunks[1][:, :64],
        session.input_chunks[0][:, -64:],
    )


def test_context_and_recurrent_state_reset_together():
    class StatefulSession(FakeSession):
        def run(self, _outputs, inputs):
            assert _outputs == ["output", "stateN"]
            self.input_chunks.append(inputs["input"].copy())
            self.input_states.append(inputs["state"].copy())
            self.sample_rates.append(inputs["sr"].copy())
            return (
                np.asarray([[0.1]], dtype=np.float32),
                inputs["state"] + 1.0,
            )

    session = StatefulSession([])
    vad = SileroVAD("unused", session=session)
    vad.process_frame(np.full(512, 1200, dtype=np.int16))
    cursor_before_reset = vad.sample_cursor

    vad.reset()
    vad.process_frame(np.full(512, 2400, dtype=np.int16))

    assert vad.sample_cursor == cursor_before_reset + 512
    assert np.count_nonzero(session.input_states[1]) == 0
    assert np.count_nonzero(session.input_chunks[1][:, :64]) == 0
    np.testing.assert_allclose(
        session.input_chunks[1][:, 64:],
        np.full((1, 512), 2400 / 32768.0, dtype=np.float32),
    )


def test_reset_can_rebase_cursor_after_frames_were_processed_by_stop_detector():
    vad = SileroVAD("unused", session=FakeSession([0.1]))
    vad.process_frame(np.zeros(320, dtype=np.int16))

    vad.reset(sample_cursor=960)
    vad.process_frame(np.zeros(320, dtype=np.int16))

    assert vad.sample_cursor == 1280


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="installed Silero ONNX model unavailable")
def test_real_model_matches_official_context_wrapper_for_identical_audio():
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
        sess_options=options,
    )
    vad = SileroVAD(MODEL_PATH)
    assert vad._session.get_session_options().intra_op_num_threads == 1
    source = np.random.default_rng(7).integers(
        -20_000,
        20_000,
        size=4 * 512,
        dtype=np.int16,
    )

    project_probabilities = []
    for start in range(0, source.size, 320):
        updates = vad.process_frame(source[start : start + 320])
        project_probabilities.extend(update.probability for update in updates)

    context = np.zeros((1, 64), dtype=np.float32)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    reference_probabilities = []
    for start in range(0, source.size, 512):
        audio = source[start : start + 512].astype(np.float32)[None, :] / 32768.0
        model_input = np.concatenate((context, audio), axis=1)
        probability, state = session.run(
            ["output", "stateN"],
            {
                "input": model_input,
                "state": state,
                "sr": np.asarray(16_000, dtype=np.int64),
            },
        )
        reference_probabilities.append(float(probability.reshape(-1)[0]))
        context = model_input[:, -64:].copy()

    assert project_probabilities == pytest.approx(reference_probabilities, abs=1e-6)
    assert vad.pending_samples == 0


def test_end_of_speech_reports_padding_minimum_and_maximum():
    session = FakeSession([0.9] * 10 + [0.1] * 30)
    vad = SileroVAD(
        "unused",
        session=session,
        silence_duration_ms=64,
        minimum_speech_ms=100,
        padding_ms=32,
        maximum_speech_seconds=0.1,
    )
    updates = []
    for _ in range(40):
        updates.extend(feed_samples(vad, 0, 512))

    ended = [update.speech_ended for update in updates if update.speech_ended]
    assert len(ended) == 1
    assert ended[0].start_sample == 0
    assert ended[0].end_sample == 10 * 512 + 512
    assert ended[0].valid
    assert ended[0].too_long


def test_probability_threshold_starts_and_ends_speech_after_configured_silence():
    session = FakeSession([0.9] * 4 + [0.1] * 2)
    vad = SileroVAD(
        "unused",
        session=session,
        threshold=0.5,
        silence_duration_ms=64,
        minimum_speech_ms=100,
        padding_ms=0,
    )

    updates = []
    for _ in range(6):
        updates.extend(feed_samples(vad, 0, 512))

    started = [update for update in updates if update.speech_started_sample is not None]
    ended = [update.speech_ended for update in updates if update.speech_ended]
    assert len(started) == 1
    assert started[0].speech_started_sample == 0
    assert len(ended) == 1
    assert ended[0].valid
    assert ended[0].start_sample == 0
    assert ended[0].end_sample == 2048


def test_short_internal_pause_does_not_end_800ms_speech_segment():
    session = FakeSession([0.9, 0.9] + [0.1] * 25)
    vad = SileroVAD(
        "unused",
        session=session,
        threshold=0.5,
        silence_duration_ms=800,
        minimum_speech_ms=1,
        padding_ms=0,
    )

    updates = []
    for _ in range(2):
        updates.extend(feed_samples(vad, 0, 512))
    for _ in range(24):
        updates.extend(feed_samples(vad, 0, 512))
    assert not any(update.speech_ended for update in updates)

    ended = feed_samples(vad, 0, 512)

    assert len(ended) == 1
    assert ended[0].speech_ended is not None
    assert ended[0].speech_ended.valid


def test_vad_debug_cli_option_is_available():
    args = build_parser().parse_args(["vad-test", "--debug"])

    assert args.command == "vad-test"
    assert args.debug


def test_vad_debug_aggregation_reports_audio_inference_and_state_metrics():
    debug = _VADDebugWindow(threshold=0.5)
    frame = np.asarray([-32768, 32767, 0, 0], dtype=np.int16).reshape(4, 1)
    debug.add_frame(frame)
    debug.add_update(
        VADUpdate(
            probability=0.75,
            speech_started_sample=0,
            speech_ended=None,
            active_start_sample=0,
            inference_seconds=0.01,
            model_input_dtype="float32",
            model_input_shape=(1, 576),
            normalized_min=-1.0,
            normalized_max=0.5,
            state="speech",
            speech_duration_seconds=0.032,
            silence_duration_seconds=0.0,
            decision_reason="probability above threshold",
        ),
        pending_samples=128,
    )

    output = "\n".join(
        debug.report(
            1.0,
            queue_overflow_count=2,
            input_overflow_count=0,
        )
    )

    assert "frames=1 samples=4" in output
    assert "raw_dtype=int16 raw_shape=(4, 1)" in output
    assert "raw_frame_samples=4 raw_frame_bytes=8" in output
    assert (
        "Saturation=2/4 (50.000%) queue_overflow_total=2 "
        "input_overflow_total=0"
    ) in output
    assert "model_dtype=float32 model_shape=(1, 576)" in output
    assert "normalized_min=-1.000000 normalized_max=0.500000" in output
    assert "pending_samples=128" in output
    assert "count=1 rate=1.00/s" in output
    assert "prob_min=0.750000 prob_avg=0.750000 prob_max=0.750000" in output
    assert "threshold=0.500 above_threshold=1 avg_inference=10.000000 ms" in output
    assert "STATE=speech speech=0.032s silence=0.000s" in output


def test_overflow_recovery_clears_latch_and_resets_vad():
    class FakeAudio:
        def __init__(self):
            self.overflowed = Event()
            self.overflowed.set()
            self.frames_cleared = False

        def clear_frames(self):
            self.frames_cleared = True

        def clear_overflow(self):
            self.overflowed.clear()

    class FakeVAD:
        reset_count = 0

        def reset(self):
            self.reset_count += 1

    audio = FakeAudio()
    vad = FakeVAD()

    _recover_vad_overflow(audio, vad)

    assert audio.frames_cleared
    assert not audio.overflowed.is_set()
    assert vad.reset_count == 1


def test_overflow_recovery_resets_model_context_and_recurrent_state():
    class StatefulSession(FakeSession):
        def run(self, outputs, inputs):
            assert outputs == ["output", "stateN"]
            self.input_chunks.append(inputs["input"].copy())
            self.input_states.append(inputs["state"].copy())
            self.sample_rates.append(inputs["sr"].copy())
            return (
                np.asarray([[0.1]], dtype=np.float32),
                inputs["state"] + 1.0,
            )

    class FakeAudio:
        def __init__(self):
            self.overflowed = Event()
            self.overflowed.set()

        def clear_frames(self):
            pass

        def clear_overflow(self):
            self.overflowed.clear()

    session = StatefulSession([])
    vad = SileroVAD("unused", session=session)
    vad.process_frame(np.full(512, 1200, dtype=np.int16))

    _recover_vad_overflow(FakeAudio(), vad)
    vad.process_frame(np.full(512, 2400, dtype=np.int16))

    assert np.count_nonzero(session.input_states[1]) == 0
    assert np.count_nonzero(session.input_chunks[1][:, :64]) == 0


def test_rejects_non_mono_and_unsupported_sample_rate():
    with pytest.raises(ValueError, match="16 kHz only"):
        SileroVAD("unused", sample_rate=48_000, session=FakeSession([]))
    vad = SileroVAD("unused", session=FakeSession([]))
    with pytest.raises(ValueError, match="mono"):
        vad.process_frame(np.zeros((320, 2), dtype=np.int16))
