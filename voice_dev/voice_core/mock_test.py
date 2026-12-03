"""Independent test presets, only available in an explicit mock workflow."""

PRESETS = {
    "meal": ("IDLE", "자비스, 세 명 식사 준비해 줘", "SET_TABLE 시작 뒤 complete 입력, IDLE 복귀"),
    "pour-stop": ("POURING", "그만 따라", "STOP_POUR 검출, 모의 래치"),
    "tts-stop": ("IDLE", "probe 입력 후 안내가 들릴 때 정지 정지 정지", "STOP 검출과 시험 안내 취소"),
    "quiet-stop": ("IDLE", "정지 정지 정지", "안내 없는 전체 STOP 검출"),
    "latched": ("STOPPED", "Jarvis 없이 세 명 식사 준비해 줘", "작업 시작 차단"),
    "release": ("STOPPED", "자비스 → 해제 안내 후 자비스, 세 명 식사 준비해 줘", "음성 해제와 새 작업 시작"),
    "short-reply": ("IDLE", "주입된 정리 질문의 답변 가능 표시 후 짧게 네", "짧은 PCM 기록과 원래 질문 유지"),
}


def describe(name):
    state, phrase, expected = PRESETS[name]
    print(f"[MOCK TEST] mode={name} initial_state={state} provenance=injected")
    print(f"[MOCK TEST] 발화: {phrase} / 기대: {expected}")
    print("[MOCK TEST] 마이크 준비 표시 후 attempt를 입력해 시험 시도를 기록하세요. 종료는 quit.")
