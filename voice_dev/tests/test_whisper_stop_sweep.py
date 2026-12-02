import numpy as np

from whisper_stop_sweep import acoustic_regions, subtract_echo
from whisper_stop_test import Utterance, Word, evaluate


def test_reference_subtraction_reduces_echo_and_preserves_disjoint_user_audio():
    rate = 16_000
    rng = np.random.default_rng(2026)
    reference = rng.integers(-2000, 2000, size=6 * rate, dtype=np.int16)
    reference[: rate // 2] = 0
    mic = np.zeros(8 * rate, dtype=np.int16)
    onset, delay = rate, 300
    mic[onset + delay:onset + delay + reference.size] = reference // 2
    mic[onset + 500:onset + 1000] = 1000
    residual, result = subtract_echo(mic, reference, onset)
    assert result["delay_ms"] == 18.75
    assert result["heldout_reduction_db"] > 20
    assert np.array_equal(residual[onset + 500:onset + 1000], mic[onset + 500:onset + 1000])


def test_waveform_activity_does_not_turn_merged_words_into_timed_stop():
    pcm = np.tile(np.r_[np.full(1600, 200), np.zeros(1600)], 3).astype("<i2")
    utterance = Utterance(pcm.tobytes(), 320, 320 + pcm.size, 320, 320 + pcm.size, True)
    assert acoustic_regions(utterance) == [[320, 1920], [3520, 5120], [6720, 8320]]
    words = [Word("정지정지", 0.1, 0.4, 0.9), Word("정지", 0.5, 0.7, 0.9)]
    verdict = evaluate("정지정지 정지", words, 1.5, compact=True)
    assert verdict["phrase"] == "정지 정지 정지"
    assert not verdict["timing_ok"]
