#!/bin/bash
# 치우기 연습 모드 (12-03). 세팅 없이 식탁에 그릇을 손으로 차려 두고 RL 정리(clear_all)만 되풀이한다.
#   run_clear_practice.sh            → 자리 1·2 를 세팅한 자리로 보고 치움
#   run_clear_practice.sh 1,2,3      → 자리 1·2·3
#   run_clear_practice.sh 1,2 use_voice:=true   → "자비스, 다 치워줘" 로도
# 치우기 시작: 손동작 V(전체 치우기) / 음성 "다 치워줘" / 다른 터미널에서 clear_now.sh
# 다 치우면 DONE 이 아니라 식사 단계로 돌아가므로, 그릇을 다시 차려 두고 또 치우면 된다. 손동작 작업도 그대로 됨.
SEATS=1,2
[[ "$1" =~ ^[0-9,]+$ ]] && { SEATS=$1; shift; }
echo "[치우기 연습] 자리 $SEATS"
exec "$(dirname "$(readlink -f "$0")")/run_two_stack.sh" move clear_practice:=true practice_seats:=$SEATS "$@"
