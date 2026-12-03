import numpy as np
import pytest

from voice_core.audio_buffer import AudioBufferError, AudioRingBuffer


def test_ring_buffer_preserves_requested_samples_without_duplication():
    buffer = AudioRingBuffer(sample_rate=10, seconds=3)
    buffer.append(np.arange(10, dtype=np.int16), start_sample=0)
    buffer.append(np.arange(10, 20, dtype=np.int16), start_sample=10)

    result = buffer.get_samples(5, 15)

    assert result.tolist() == list(range(5, 15))
    assert buffer.max_bytes == 60


def test_ring_buffer_trims_to_capacity_and_rejects_lost_ranges():
    buffer = AudioRingBuffer(sample_rate=10, seconds=1)
    buffer.append(np.arange(7, dtype=np.int16), start_sample=0)
    buffer.append(np.arange(7, 14, dtype=np.int16), start_sample=7)

    assert buffer.oldest_sample == 4
    assert buffer.get_samples(4, 14).tolist() == list(range(4, 14))
    with pytest.raises(AudioBufferError, match="요청 오디오 범위"):
        buffer.get_samples(3, 5)


def test_ring_buffer_rejects_gaps_and_overlap():
    buffer = AudioRingBuffer(sample_rate=10, seconds=3)
    buffer.append(np.zeros(4, dtype=np.int16), start_sample=0)
    with pytest.raises(AudioBufferError, match="연속되지 않습니다"):
        buffer.append(np.zeros(2, dtype=np.int16), start_sample=5)
