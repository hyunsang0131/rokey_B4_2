import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("exit_status", [0, 7])
def test_launcher_bundles_output_and_propagates_status(tmp_path, exit_status):
    tools = tmp_path / "voice_dev" / "tools"
    tools.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "tools" / "record_jarvis_run.sh"
    launcher = tools / source.name
    shutil.copyfile(source, launcher)
    shutil.copyfile(source.with_name("summarize_jarvis_run.py"), tools / "summarize_jarvis_run.py")
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/usr/bin/env bash\n"
        'printf "argv: %s\\n" "$*"\n'
        'printf "stderr test\\n" >&2\n'
        'read -r command\n'
        'printf "stdin: %s\\n" "$command"\n'
        'exit "$TEST_EXIT"\n'
    )
    python.chmod(0o700)
    results = []
    for _ in range(2):
        result = subprocess.run(
            ["bash", str(launcher)], input="quit\n", capture_output=True, text=True,
            env=dict(os.environ, JARVIS_RUN_ROOT=str(tmp_path), TEST_EXIT=str(exit_status)), check=False,
        )
        assert result.returncode == exit_status
        directories = [line.removeprefix("[RUN DIR] ") for line in result.stdout.splitlines()
                       if line.startswith("[RUN DIR] ")]
        assert len(directories) == 2 and directories[0] == directories[1]
        folder = Path(directories[0])
        assert folder.stat().st_mode & 0o777 == 0o700
        output = (folder / "run.log").read_text()
        assert "stderr test" in output and "stdin: quit" in output
        assert (folder / "summary.json").is_file()
        assert "--tts-text-fallback" in output
        assert f"--capture-wav-dir {folder}/audio" in output
        assert f"--performance-log {folder}/performance.jsonl" in output
        results.append(folder)
    assert results[0] != results[1]


def test_interrupt_preserves_terminal_cleanup_and_summary(tmp_path):
    import signal

    tools = tmp_path / "voice_dev/tools"
    tools.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "tools"
    for filename in ("record_jarvis_run.sh", "summarize_jarvis_run.py"):
        shutil.copyfile(source / filename, tools / filename)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/usr/bin/env bash\ntrap 'echo cleanup; exit 130' INT\n"
                      "echo READY\nwhile true; do sleep 1; done\n")
    python.chmod(0o700)
    with subprocess.Popen(
        ["bash", str(tools / "record_jarvis_run.sh")], env=dict(os.environ, JARVIS_RUN_ROOT=str(tmp_path)),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    ) as process:
        try:
            assert [process.stdout.readline().strip() for _ in range(4)][-1] == "READY"
            os.killpg(process.pid, signal.SIGINT)
            process.communicate(timeout=4)
            assert process.returncode == 130
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
    folder, = tmp_path.glob("jarvis-live.*")
    assert "cleanup" in (folder / "run.log").read_text()
    assert (folder / "summary.json").is_file()


def test_tts_stop_summary_requires_same_prompt_cancellation_and_attempt():
    from tools.summarize_jarvis_run import mock_test_result

    header = ["[MOCK TEST] mode=tts-stop initial_state=IDLE provenance=injected"]
    assert mock_test_result(header)["status"] == "미시험"
    trace = header + [
        "[MOCK TEST ATTEMPT] mode=tts-stop state=IDLE",
        "[TTS REQUEST] notice=MOCK_TEST_TTS asset=ask_people_or_seats request=one ",
        "[STOP EVENT] type=STOP matched='정지 정지 정지'",
    ]
    assert mock_test_result(trace + ["[TTS PLAYBACK] status=cancelled request=two "])["status"] == "실패"
    assert mock_test_result(trace + ["[TTS PLAYBACK] status=cancelled request=one "])["status"] == "성공"


def test_meal_trial_rejects_mismatched_completion():
    from tools.summarize_jarvis_run import mock_test_result

    trace = [
        "[MOCK TEST] mode=meal initial_state=IDLE provenance=injected",
        "[MOCK TEST ATTEMPT] mode=meal state=IDLE",
        '[MOCK TASK] {"event": "STARTED", "command_id": "one", "intent": "SET_TABLE"}',
    ]
    assert mock_test_result(trace + [
        '[MOCK TASK] {"event": "COMPLETED", "command_id": "two", "intent": "SET_TABLE"}',
    ])["status"] == "실패"
    assert mock_test_result(trace + [
        '[MOCK TASK] {"event": "COMPLETED", "command_id": "one", "intent": "SET_TABLE"}',
    ])["status"] == "성공"


def test_latency_summary_joins_request_to_its_last_voice_turn():
    from tools.summarize_jarvis_run import voice_latencies

    rows = voice_latencies([
        "[VOICE LATENCY] session=s voice_end_estimate_monotonic=1 vad_monotonic=1.8 vad_wait_estimate_s=0.8",
        "[VOICE STAGE] stage=stt_submit session=s monotonic=1.81",
        "[VOICE STAGE] stage=stt_complete session=s monotonic=3",
        "[VOICE STAGE] stage=gpt_submit session=s request=g monotonic=3.01",
        "[VOICE STAGE] stage=gpt_complete session=s request=g monotonic=4",
        "[TTS REQUEST] session=s request=t monotonic=4.01",
        "[TTS PLAYBACK] status=timing request=other first_callback_monotonic_ms=6000",
        """[TTS PLAYBACK] status=timing request=t detail='frames_sent=320/320 first_callback_monotonic_ms=4100 first_voice_estimate_monotonic_ms=4250'""",
    ])
    assert len(rows) == 1
    assert rows[0]["voice_end_to_first_voice_estimate_s"] == 3.25
