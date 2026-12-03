import os

import pytest
import yaml

from assist_voice.matcher import CommandMatcher, norm, parse_people, phrase_score

CFG = os.path.join(os.path.dirname(__file__), '..', 'config', 'voice_commands.yaml')


@pytest.fixture(scope='module')
def m():
    with open(CFG) as f:
        return CommandMatcher(yaml.safe_load(f))


def test_config_commands(m):
    # 12-03: 물은 음성으로 ("1번 자리에 물 놔줘" → pour_water {seat})
    assert set(m.commands) == {'table_full_setup', 'table_full_clear', 'water'}
    assert m.commands['table_full_setup']['task'] == 'seat_setting'
    assert m.commands['table_full_clear']['task'] == 'clear_all'
    assert m.commands['water']['task'] == 'pour_water'


@pytest.mark.parametrize('text,seat', [('1번 자리에 물 놔줘', 1), ('두 번째 자리에 물 줘', 2), ('삼번 자리 물 좀 따라줘', 3),
                                       ('2번자리 물', 2)])
def test_water_with_seat(m, text, seat):
    from assist_voice.matcher import parse_seat
    r = m.match(text, min_confidence=0.75)
    assert r.command == 'water' and not r.reason and r.confidence >= 0.75
    assert parse_seat(text) == seat


@pytest.mark.parametrize('text,cmd', [
    ('전체 세팅', 'table_full_setup'), ('테이블 세팅 해줘', 'table_full_setup'), ('상 차려줘', 'table_full_setup'),
    ('전체 치우기', 'table_full_clear'), ('다 치워줘', 'table_full_clear'), ('정리해줘!', 'table_full_clear'),
])
def test_exact_phrases(m, text, cmd):
    r = m.match(text, min_confidence=0.75)
    assert r.reason == '' and r.command == cmd and r.confidence == 1.0


def test_near_miss_scores_between(m):
    r = m.match('테이블 셋팅', min_confidence=0.75)            # 오인식 한 글자
    assert r.command == 'table_full_setup' and 0.75 <= r.confidence < 1.0


@pytest.mark.parametrize('text', ['세팅', '다 먹었어', '휴지 가져와', '안녕'])
def test_low_confidence_or_unrelated(m, text):
    r = m.match(text, min_confidence=0.75)
    assert r.reason in ('no_match', '') and r.confidence < 0.75


def test_stt_confidence_scales(m):
    assert m.match('전체 세팅', stt_confidence=0.5).confidence == 0.5


@pytest.mark.parametrize('text', ['치우지 마', '세팅 말고', '전체 치우기 취소'])
def test_negation_rejected(m, text):
    assert m.match(text, min_confidence=0.75).reason == 'negated'


def test_stop_word_not_a_command(m):
    assert m.match('멈춰', min_confidence=0.75).reason == 'stop_word'
    assert m.is_stop('정지 정지')


def test_ambiguous_both_commands(m):
    assert m.match('전체 세팅 다 치워줘', min_confidence=0.75).reason == 'ambiguous'


def test_confirm_answers(m):
    assert m.answer('네') == 'yes'
    assert m.answer('응 해줘') == 'yes'
    assert m.answer('아니') == 'no'
    assert m.answer('하지 마') == 'no'
    assert m.answer('글쎄') is None


def test_norm_and_score():
    assert norm(' 다 치워 줘! ') == '다치워줘'
    assert phrase_score('다치워줘요', '다치워줘') == 1.0
    assert phrase_score('', '다치워줘') == 0.0


def test_missing_task_raises():
    with pytest.raises(ValueError):
        CommandMatcher({'foo': ['bar']})


@pytest.mark.parametrize(('text', 'n'), [
    ('한 명 준비해 줘', 1), ('2명 준비해줘', 2), ('세 분 세팅', 3), ('두 사람', 2), ('전체 세팅', None)])
def test_parse_people(text, n):
    assert parse_people(text) == n


def test_parse_people_bare_answer():
    assert parse_people('둘', bare=True) == 2
    assert parse_people('3', bare=True) == 3
    assert parse_people('네', bare=True) is None     # '네' 는 대답(예), 4명 아님
    assert parse_people('둘') is None


@pytest.mark.parametrize('text', ['두 명 준비해 줘', '1명 준비해줘', '3명 세팅', '식사 준비해 줘',
                                  '세 사람 상 차려줘'])
def test_people_phrases_are_setup(m, text):
    r = m.match(text, 1.0, 0.15, 0.75)
    assert r.reason == '' and r.command == 'table_full_setup' and r.confidence == 1.0


def test_unrelated_prepare_is_not_setup(m):
    r = m.match('물 준비해줘', 1.0, 0.15, 0.75)
    assert r.command != 'table_full_setup' or r.confidence < 0.75
    assert r.confidence < 0.75
