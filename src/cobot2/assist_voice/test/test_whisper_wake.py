import numpy as np

from assist_voice.whisper_wake import FRAME, Segmenter, split_wake


def test_split_wake():
    assert split_wake('자비스') == (True, '')
    assert split_wake('자비스, 다 치워줘.') == (True, '다 치워줘.')
    assert split_wake('Jarvis 2번 자리에 물 놔줘') == (True, '2번 자리에 물 놔줘')
    assert split_wake('쟈비스!') == (True, '')
    assert split_wake('다 치워줘')[0] is False
    assert split_wake('MBC 뉴스 이덕영입니다.')[0] is False
    assert split_wake('') == (False, '')


def _frames(rms_list, seed=0):
    rng = np.random.default_rng(seed)
    return [np.clip(rng.normal(0, r, FRAME), -32768, 32767).astype(np.int16).tobytes() for r in rms_list]


def test_segmenter_cuts_one_utterance():
    seg = Segmenter()
    out = [p for p in map(seg.push, _frames([300] * 20 + [4000] * 15 + [300] * 12)) if p]
    assert len(out) == 1 and 15 * FRAME * 2 <= len(out[0]) <= 30 * FRAME * 2


def test_segmenter_ignores_click_and_noise():
    seg = Segmenter()
    assert not [p for p in map(seg.push, _frames([300] * 20 + [4000] * 2 + [300] * 30)) if p]
    assert not [p for p in map(seg.push, _frames([500] * 60, seed=1)) if p]
