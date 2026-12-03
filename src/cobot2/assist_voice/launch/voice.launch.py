"""음성(보조) 노드만 띄우기. real_gesture.launch.py use_voice:=true 가 이 파일을 포함한다.

  ros2 launch assist_voice voice.launch.py                 # 마이크 + voice_gate
  ros2 launch assist_voice voice.launch.py mic:=false      # 마이크 없이 voice_gate 만 (/voice/text_in 시험)
  ros2 launch assist_voice voice.launch.py require_confirmation:=true min_confidence:=0.8
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node


def _b(v):
    return str(v).lower() in ('1', 'true', 'yes', 'on')


def setup(ctx):
    c = ctx.launch_configurations
    params = c['params_file']
    gate_over = {'require_confirmation': _b(c['require_confirmation'])}
    if c['min_confidence']:
        gate_over['min_confidence'] = float(c['min_confidence'])
    out = [Node(package='assist_voice', executable='voice_gate', name='voice_gate', output='screen',
                parameters=[params, gate_over])]
    if _b(c['mic']):
        out.append(Node(package='assist_voice', executable='voice_bridge', name='voice_dev_bridge', output='screen',
                        parameters=[params],
                        remappings=[('/assist/request', '/voice/intent_request'),
                                    ('/voice/command', '/voice/stt_text')]))
    return out


def generate_launch_description():
    params = os.path.join(get_package_share_directory('assist_voice'), 'config', 'voice_gate.yaml')
    args = {'params_file': params, 'mic': 'true', 'require_confirmation': 'false', 'min_confidence': ''}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
                             + [OpaqueFunction(function=setup)])
