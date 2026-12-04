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


def _tts_path(name):
    """미리 만든 안내 음성 (share/assist_voice/tts/<name>, voice_dev 와 같은 Edge TTS ko-KR-SunHiNeural)"""
    import os
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('assist_voice'), 'tts', name)


def _play(node, path):
    import subprocess
    try:
        subprocess.Popen(['ffplay', '-nodisp', '-autoexit', '-loglevel', 'error', path], stdin=subprocess.DEVNULL)
    except Exception as e:  # noqa: BLE001
        node.get_logger().warn(f'안내 음성 재생 실패 ({type(e).__name__})')


def _attach_safety_voice(node):
    """12-04 사용자 요청: 비상 정지(/safety/stop False→True) 때 "비상 정지했습니다.",
    해제(True→False, /safety/reset — '계속' 이나 resume.sh) 때 "정지를 해제했습니다. 다시 시작합니다." """
    import os
    from std_msgs.msg import Bool
    files = {True: _tts_path('estop.wav'), False: _tts_path('recovered.wav')}
    if not all(os.path.isfile(f) for f in files.values()):
        node.get_logger().warn('[음성] 비상 정지 안내 음성 파일 없음 → 정지·해제 안내 안 함')
        return
    state = {'stop': None}                        # None = 아직 모름 (시작할 때는 말하지 않음)

    def on_stop(m):
        prev, state['stop'] = state['stop'], bool(m.data)
        if prev is not None and prev != state['stop']:
            node.get_logger().info('[음성] ' + ('비상 정지 안내' if m.data else '정지 해제 안내'))
            _play(node, files[bool(m.data)])
    node._safety_voice_sub = node.create_subscription(Bool, '/safety/stop', on_stop, 10)


def _patch_stt(logger):
    import numpy as np
    import scipy.io.wavfile as wav
    import sounddevice as sd
    import tempfile
    from voice_processing import stt as S
    from voice_processing.audio_device import resolve_input_device

    t = np.arange(int(0.15 * 16000)) / 16000.0
    beep, beep_sr = (0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), 16000
    # 12-04 사용자 요청: 호출어 들리면 삑 대신 "네?" (share/assist_voice/tts/wake_ne.wav, Edge TTS). 없으면 삑
    try:
        sr, ne = wav.read(_tts_path('wake_ne.wav'))
        beep, beep_sr = ne, int(sr)
    except Exception as e:  # noqa: BLE001
        logger.warn(f'[음성] "네" 음성 파일 없음 → 삑 소리 ({e})')

    def speech2text(self):
        from assist_voice.whisper_wake import WhisperWake
        if WhisperWake.pending:                             # "자비스, 다 치워줘" → 녹음 없이 바로 명령
            text, WhisperWake.pending = WhisperWake.pending, ''
            logger.info(f'[음성] 호출어와 같이 말한 명령: {text!r}')
            return text
        logger.info(f'[음성] 호출어 들림 → "네" 뒤 {self.duration}초 안에 말하세요')
        try:
            sd.play(beep, beep_sr)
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
    from assist_voice.voice_gate import ACK_TEXT
    # 12-04: voice.py TTS 는 /assist/announce 중 정해진 문장만 말함 → voice_gate 대답(tts_extra)도 말하게 감쌈
    #   (구독이 __init__ 에서 묶이므로 노드를 만들기 전에 바꿈. voice.py 는 고치지 않음)
    #   12-04: 키의 OpenAI 프로젝트에 TTS 모델 권한이 없어(403) → 대답은 미리 만든 wav(share/assist_voice/tts/ack.wav,
    #   voice_dev 와 같은 Edge TTS ko-KR-SunHiNeural)를 ffplay 로 바로 재생. wav 가 없을 때만 OpenAI TTS 로
    _orig_on_announce = VoiceCommand._on_announce

    def _on_announce(self, msg):
        wav = getattr(self, '_tts_wav', {}).get(msg.data)
        if wav:
            _play(self, wav)
            return
        if not getattr(self, '_tts_other', False):
            return                                   # 12-04 사용자 요청: 음성 명령 대답만 말함 (다른 안내는 말하지 않음)
        if msg.data in getattr(self, '_tts_extra', ()):
            self.announcements.put(msg.data)
            return
        _orig_on_announce(self, msg)
    VoiceCommand._on_announce = _on_announce
    node = VoiceCommand()
    node._tts_extra = set(node.declare_parameter('tts_extra', [ACK_TEXT]).value or [])
    node._tts_other = bool(node.declare_parameter('tts_other_announcements', False).value)
    try:
        import os
        ack_wav = _tts_path('ack.wav')
        if os.path.isfile(ack_wav):
            node._tts_wav = {ACK_TEXT: ack_wav}
            node.get_logger().info(f'[음성] 대답은 미리 만든 음성 파일로: {ack_wav}')
    except Exception as e:  # noqa: BLE001
        node.get_logger().warn(f'대답 음성 파일 못 찾음 → OpenAI TTS 로 ({e})')
    _attach_safety_voice(node)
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
