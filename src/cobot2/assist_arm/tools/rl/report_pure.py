"""Render the task 3c report from completed JSON evaluations."""

import argparse
import json
from pathlib import Path

SETS = {'demo': 'A1 시연', 'mixed_partial': 'A2 부분 세팅', 'original': 'A3 기존 분포', 'contained': 'B1 담김',
        'ood_full': 'OOD1 3인 전부 담김', 'ood_inventory': 'OOD2 재고 변형', 'ood_small': 'OOD3 1~2개 정리',
        'poke': '콕 정리'}
FLAGS = ('순수 PPO', '시연 세 좌표 5동작', '부분 세팅', '기존 분포', '그릇 안 정리 개선',
         '학습 분포 밖 평가', '콕 정리')
ITEM_KO = {'rice_bowl': '밥그릇', 'soup_bowl': '국그릇', 'bowl': '그릇',
           'plate': '접시', 'spoon': '숟가락', 'fork': '포크', 'cup': '컵'}


def interval_text(entry):
    if entry is None or entry['mean'] is None:
        return '—'
    mean, ci = entry['mean'], entry['ci95']
    return f'{mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]' if ci is not None else f'{mean:.3f}'


def trajectory(path):
    if not path:
        return '—'
    names = []
    for item, src, dst, kind in path:
        where = f'({ITEM_KO[kind.split(":")[1]]} 안)' if kind.startswith('contained:') else ''
        temporary = ' (임시)' if kind == 'relocate' else ''
        names.append(f'{ITEM_KO.get(item, item)}{where} {src}→{dst}{temporary}')
    return ' → '.join(names)


def render(a, b, integration, destination):
    chosen = b['selected']
    details = b['metadata'][chosen]
    steps = '/'.join(f"{x['actual_steps']:,}" for x in b['metadata'].values())
    out = ['# 작업 3c 순수 PPO·그릇 안 숟가락·포크', '',
           '두 단계 모두 새 모델에서 시작한 순수 PPO를 사용했다. 모방, 정답 데이터, 이전 가중치 초기화는 없었다. '
           f"단계 A 시드 31·32·33은 각 1,000,448스텝, 단계 B 시드 {'·'.join(b['metadata'])}의 실제 스텝은 {steps}다. "
           f"선택 정책의 학습률은 {details['hyperparameters']['learning_rate']}, 후보 순서 prior는 0.12다. "
           '기본 보상은 동작 −1, 이동 m당 −1, 임시 이동 −2, 매몰 깊이당 −1, BLOCKED −20, 완료 +20이다. '
           '마지막 라운드는 재고 변형 OOD에서 임시 자리 과다 사용 후 완료율이 낮아진 결과를 바탕으로 '
           '정리 중 임시 자리에 놓을 때 −0.35를 추가했다. 기존 보상 라운드와 변경 뒤 결과를 모두 제시한다.',
           '', '## 성공 기준', '', '| 기준 | 결과 |', '|---|---|']
    for i, (label, ok) in enumerate(zip(FLAGS, b['checks'][chosen].values()), 1):
        out.append(f"| {i}. {label} | {'통과' if ok else '미통과'} |")
    out += ['', '최종 정책은 검증 점수로 고른 시드 43의 655,360스텝 체크포인트다. '
            '담김 평가에서 완료 가능한 995건 모두 규칙이 최적 동작 수에 도달했다. '
            '나머지 5건은 지터로 접시 또는 접시 위 포크가 작업 범위 밖으로 나갔다. '
            '규칙과 RL의 담김 평균 및 대응 차이가 같아 기준 5는 미통과다. '
            '이 담김 평가 범위에서 동작 수 기준으로는 마스크와 규칙으로 충분했다.']
    out += ['', '모든 실행의 training.json에 pure_rl: true, init: scratch, imitation_episodes: 0을 기록했다. '
            '아래 grep 결과 일치 0건, 종료 코드는 1이다.', '',
            '~~~bash',
            "grep -nE 'cross_entropy|warm_start|load_state_dict|MaskablePPO\\.load' tools/rl/{train_pure,model,table_env,benchmark_3b}.py",
            '~~~', '',
            '## 네 플래너 대응 비교', '',
            '| 세트 | 플래너 | 완료 | 평균 동작 [95% 구간] | 평균 임시 이동 [95% 구간] | 규칙 대비 동작 차 [95% 구간] | 최적 도달 |',
            '|---|---|---:|---|---|---|---:|']
    labels = {'rule': '규칙', 'expose_rule': '드러내기 규칙', chosen: 'RL', 'oracle': '전수 탐색'}
    for name, row in b['sets'].items():
        for label, heading in labels.items():
            s = row['comparative'][label]
            out.append(f"| {SETS[name]} | {heading} | {s['completed']}/{s['count']} | "
                       f"{interval_text(s['actions_interval'])} | {interval_text(s['relocates_interval'])} | "
                       f"{interval_text(s['actions_delta'])} | {s['optimal_count']}/{s['oracle_completed']} |")
    out += ['', '전수 탐색 평균은 완료 가능한 장면 기준이다. 10초를 넘긴 장면은 네 플래너의 위 대응 평균에서 제외했다. '
            '사전 기준 판정은 고정된 전체 정책 실행을 사용했다. 구간은 정규 근사이며, 시연 3좌표는 기술 통계다.',
            '', '| 세트 | oracle 10초 초과 | RL 순위 3 오선택 | RL 담긴 그릇 먼저 집기 | RL 초과 상태 / 잘린 후보 | 초과 상태의 규칙 0번 위반 |',
            '|---|---:|---:|---:|---:|---:|']
    for name, row in b['sets'].items():
        audit = row['audit'][chosen]
        out.append(f"| {SETS[name]} | {row['oracle_timeout']} | {audit['rank3_wrong']} | {audit['loaded_dish_first']} | "
                   f"{audit['truncated_states']} / {audit['dropped_candidates']} | {audit['rule_outside_first']} |")
    out += ['', 'OOD1에는 세 자리의 그릇 안 포크와 중앙 접시 위 포크를 합쳐 합성 포크가 4개다. '
            'OOD2는 밥그릇 2·국그릇 4와 임시 자리 2칸 선점이 포함된다. OOD3은 소량 clear_all만 수행한다. '
            '시드 43의 OOD2 평균 동작 감소에는 중단된 30건이 포함되며 완료율 기준은 미달했다.',
            '', '## 시드별 결과', '',
            '| 단계 | 시드 | 정리 임시 자리 보상 | 선택 스텝 | 부분 완료 / 동작 / 임시 | 기존 완료 / 동작 | 담김 완료 / 동작 | 판정 |',
            '|---|---:|---:|---:|---|---|---|---|']
    for stage, data in (('A', a), ('B', b)):
        for label, config in data['metadata'].items():
            p = data['sets']['mixed_partial']['full'][label]
            o = data['sets']['original']['full'][label]
            c = data['sets'].get('contained', {}).get('full', {}).get(label)
            verdict = ', '.join(str(i) for i, value in enumerate(data['checks'][label].values(), 1) if not value)
            verdict = '전부 통과' if not verdict else '미통과 ' + verdict
            if data['selected'] == label:
                verdict += ' · 선택'
            c_text = f"{c['completed']}/{c['count']} · {c['actions']:.3f}" if c else '—'
            penalty = config['reward'].get('clear_temp', 0.0)
            out.append(f"| {stage} | {label} | {penalty:g} | {config['selected']['steps']:,} | {p['completed']}/{p['count']} · "
                       f"{p['actions']:.3f} · {p['relocates']:.3f} | {o['completed']}/{o['count']} · "
                       f"{o['actions']:.3f} | {c_text} | {verdict} |")
    out += ['', '단계 B 첫 시도는 65,536스텝 검증값의 JSON 직렬화 오류로 세 시드 모두 종료했다. '
            '가중치를 저장하기 전에 중단되어 해당 실행은 비교 표에서 제외했고, 같은 설정으로 다시 시작했다.',
            '', '학습 비율은 단계 A 부분 세팅 60%·기존 40%, 단계 B 담김 40%·부분 세팅 30%·기존 30%다. '
            f"단계 B 검증 범위는 {details['validation_seeds']}이며 평가와 겹치지 않는다. "
            '실행 인자와 모든 체크포인트 검증값은 각 외부 실험 폴더의 training.json에 있다.',
            '', '## 고정 장면 동작열', '']
    for record in b['demo'] + [b['contained_demo']]:
        name = record['position'] if record['position'] is not None else '2인 담김 정리'
        out.extend([f'### {name}', '', f"- 규칙 · {trajectory(record['paths']['rule'])}",
                    f"- RL · {trajectory(record['paths'][chosen])}", ''])
    out += ['## 통합 확인', '', '| 환경 | 장면 | 플래너 | 결과 | 동작 | 초 | 알람 1206 |',
            '|---|---|---|---|---:|---:|---:|']
    for row in integration['runs']:
        out.append(f"| {row['environment']} | {row['scene']} | {row['planner']} | {row['status']} | "
                   f"{row['actions']} | {row['duration_s']} | {row.get('alarm1206', '—')} |")
    out += ['', f"단위 시험 {integration['passed']}개 통과, skipped {integration['skipped']}. "
            '가상 환경의 시간은 단일 시연 측정이다.', '',
            '## 실물 적용 전 확인', '',
            '담김은 검출 xy와 기본 반경(그릇 55 mm, 접시 90 mm)으로 근사한다. 보고 범위는 기호 시뮬레이션, '
            'dry_run, 가상 에뮬레이터다. 그릇·접시별 집기 높이 오프셋(기본 45/20 mm)은 실물 미보정이다. '
            '실물 적용 전 높이 보정값과 실제 반경을 확인하고, 은상에게 YOLO의 그릇 안 숟가락·포크 검출 여부를 확인해야 한다. '
            '숟가락과 포크는 한 번에 하나씩 집는다. '
            '시드 43의 가상 시연에서 temp_4 접근·배치·후퇴가 거절됐고 DB는 DONE을 기록했다. '
            '이 위치에서의 자세별 도달 가능성과 컨트롤러 거절의 실패 전달도 확인이 필요하다.', '',
            '[비교 그래프](rl/task3c-comparison.png)', '']
    destination.write_text('\n'.join(out))


def plot(b, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    korean = any(font.name == 'Noto Sans CJK KR' for font in font_manager.fontManager.ttflist)
    if korean:
        plt.rcParams['font.family'] = 'Noto Sans CJK KR'
    labels = ('규칙', '드러내기', 'RL', '최적') if korean else ('Rule', 'Expose', 'RL', 'Oracle')
    planners = ('rule', 'expose_rule', b['selected'], 'oracle')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout='constrained')
    panes = [('mixed_partial', 'relocates', '부분 세팅 임시 이동', 'Mixed-partial relocations'),
             ('contained', 'actions', '그릇 안 정리 평균 동작', 'Contained scenes, mean actions'),
             ('original', 'actions', '기존 분포 평균 동작', 'Original scenes, mean actions')]
    for ax, (name, metric, title, english) in zip(axes, panes):
        series = b['sets'][name]['comparative']
        values = [series[p][metric] for p in planners]
        bar = ax.bar(labels, values, color=('#687987', '#687fb4', '#21796e', '#b88653'))
        ax.bar_label(bar, labels=[f'{v:.3f}' for v in values], fontsize=8, padding=3)
        ax.set_ylim(0, max(0.02, max(values) * 1.2))
        ax.set_title(title if korean else english)
        ax.spines[['top', 'right']].set_visible(False)
    fig.supxlabel('전수 탐색은 완료 가능 장면의 평균 · 시간 초과 장면은 네 방법에서 제외'
                  if korean else 'Oracle averages solvable scenes · Timeouts omitted from all four methods',
                  fontsize=9)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage_a', type=Path)
    parser.add_argument('stage_b', type=Path)
    parser.add_argument('integration', type=Path)
    args = parser.parse_args()
    a, b, integration = (json.loads(p.read_text()) for p in (args.stage_a, args.stage_b, args.integration))
    docs = Path(__file__).resolve().parents[5] / 'docs'
    render(a, b, integration, docs / 'RL_RESULTS_2026-11-28c.md')
    plot(b, docs / 'rl/task3c-comparison.png')


if __name__ == '__main__':
    main()
