"""voice_dev_bridge: voice 브랜치의 VoiceCommand(assist_arm/intent/voice.py)를 따로 한 프로세스로 띄운다.

voice.py 는 고치지 않고 그대로 재사용한다 (e1d1162a: voice_processing 호출어 + STT → /voice/command 원문).
launch 가 /voice/command → /voice/stt_text 로 바꿔 연결해서, 원문은 voice_gate 가 받아 두 명령만 고르고
안전 단어가 든 문장만 /voice/command(safety_monitor) 로 넘긴다. request_router 는 원문을 직접 받지 않는다.
마이크·voice_processing(.env 의 OPENAI_API_KEY)이 없으면 음성만 꺼지고(로그) 나머지는 그대로. /voice/text_in 시험은 계속 된다.
intent_node 안의 voice_command_node 는 assist_arm.yaml 에서 enabled: false 그대로 둔다 (마이크 중복 금지).
"""
import rclpy
from rclpy.executors import ExternalShutdownException

# 12-03: whisper-1 에 언어를 안 주면 짧은/작은 소리를 "Okay." 같은 영어로 지어냄 → 한국어 고정.
# 명령 문장 prompt 는 일부러 안 씀 (조용할 때 prompt 를 그대로 베껴 '물 놔줘' 가 저절로 실행될 위험)
MIN_RMS = 150.0     # 이보다 작으면 말소리 없음 → STT 안 보냄 (int16)


def _patch_stt(logger):
    import numpy as np
    import scipy.io.wavfile as wav
    import sounddevice as sd
    import tempfile
    from voice_processing import stt as S
    from voice_processing.audio_device import resolve_input_device

    t = np.arange(int(0.15 * 16000)) / 16000.0
    beep = (0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)

    def speech2text(self):
        from assist_voice.whisper_wake import WhisperWake
        if WhisperWake.pending:                             # "자비스, 다 치워줘" → 녹음 없이 바로 명령
            text, WhisperWake.pending = WhisperWake.pending, ''
            logger.info(f'[음성] 호출어와 같이 말한 명령: {text!r}')
            return text
        logger.info(f'[음성] 호출어 들림 → 삑 소리 뒤 {self.duration}초 안에 말하세요')
        try:
            sd.play(beep, 16000)
            sd.wait()
        except Exception:  # noqa: BLE001  (스피커 없음)
            pass
        audio = sd.rec(int(self.duration * self.samplerate), samplerate=self.samplerate, channels=1,
                       dtype='int16', device=resolve_input_device())
        sd.wait()
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        if rms < MIN_RMS:
            logger.info(f'[음성] 소리가 작아요 (rms {rms:.0f} < {MIN_RMS:.0f}) → 무시. 마이크 가까이서 다시')
            return ''
        try:                                                # 들은 소리 저장 (인식 이상할 때 들어 보기)
            import os, time
            d = os.path.expanduser('~/data/integ_1130/logs/voice')
            os.makedirs(d, exist_ok=True)
            wav.write(os.path.join(d, time.strftime('%H%M%S') + '.wav'), self.samplerate, audio)
        except Exception:  # noqa: BLE001
            pass
        with tempfile.NamedTemporaryFile(suffix='.wav') as f:
            wav.write(f.name, self.samplerate, audio)
            with open(f.name, 'rb') as fh:
                text = self.client.audio.transcriptions.create(
                    model='whisper-1', file=fh, language='ko', temperature=0).text
        logger.info(f'[음성] 들은 말: {text!r} (rms {rms:.0f})')
        return text
    S.STT.speech2text = speech2text


def main(args=None):
    rclpy.init(args=args)
    from assist_arm.intent.voice import VoiceCommand
    node = VoiceCommand()
    try:
        _patch_stt(node.get_logger())
    except Exception as e:  # noqa: BLE001
        node.get_logger().warn(f'STT 한국어 고정 실패 (원래 방식으로): {e}')
    # 호출어: 기본 whisper (VOICE_WAKE=vosk 면 예전 로컬 Vosk)
    import os
    if os.environ.get('VOICE_WAKE', 'whisper') == 'whisper':
        try:
            from voice_processing import wakeup_word
            from assist_voice.whisper_wake import WhisperWake
            WhisperWake.logger = node.get_logger()
            wakeup_word.WakeupWord = WhisperWake            # voice.py 의 start() 가 이걸 가져다 씀
            node.get_logger().info('[음성] 호출어 "자비스" 도 Whisper 로 알아들어요 (VOICE_WAKE=vosk 면 예전 방식)')
        except Exception as e:  # noqa: BLE001
            node.get_logger().warn(f'Whisper 호출어 준비 실패 → Vosk 호출어: {e}')
    if node.get_parameter('enabled').value:
        if not node.start():
            node.get_logger().warn('음성 입력을 못 켰어요 → 마이크 음성 꺼짐. /voice/text_in 시험 입력은 계속 쓸 수 있음')
    else:
        node.get_logger().info('enabled:=false → 마이크 안 씀')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
