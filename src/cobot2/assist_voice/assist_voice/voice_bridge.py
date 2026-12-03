"""voice_dev_bridge: voice 브랜치의 VoiceCommand(assist_arm/intent/voice.py)를 따로 한 프로세스로 띄운다.

voice.py 는 고치지 않고 그대로 재사용한다 (e1d1162a: voice_processing 호출어 + STT → /voice/command 원문).
launch 가 /voice/command → /voice/stt_text 로 바꿔 연결해서, 원문은 voice_gate 가 받아 두 명령만 고르고
안전 단어가 든 문장만 /voice/command(safety_monitor) 로 넘긴다. request_router 는 원문을 직접 받지 않는다.
마이크·voice_processing(.env 의 OPENAI_API_KEY)이 없으면 음성만 꺼지고(로그) 나머지는 그대로. /voice/text_in 시험은 계속 된다.
intent_node 안의 voice_command_node 는 assist_arm.yaml 에서 enabled: false 그대로 둔다 (마이크 중복 금지).
"""
import rclpy
from rclpy.executors import ExternalShutdownException


def main(args=None):
    rclpy.init(args=args)
    from assist_arm.intent.voice import VoiceCommand
    node = VoiceCommand()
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
