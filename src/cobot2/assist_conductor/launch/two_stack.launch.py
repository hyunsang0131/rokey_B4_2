"""손동작 스택 + 지휘자 (2026-12-03 통합). RL 스택은 따로 띄운다 (RL 작업공간: rl_stack.launch.py).

  ros2 launch assist_conductor two_stack.launch.py                    # 실물
  ros2 launch assist_conductor two_stack.launch.py dry_run:=true use_voice:=true voice_mic:=false
  ros2 launch assist_conductor two_stack.launch.py clear_practice:=true practice_seats:=1,2   # 치우기만 연습

real_gesture 를 그대로 띄우되 실행기만 /gesture/request 를 받게 하고(task_request_topic), 지휘자가 /assist/request 를 나눈다.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PASS = {'dry_run': 'false', 'realsense': 'true', 'vision': 'true', 'world': 'true', 'scan_on_start': '',
        'use_voice': 'false', 'voice_mic': 'true', 'voice_confirm': 'false', 'voice_min_confidence': '',
        'mp_python': '', 'vision_gpu': 'true'}


def generate_launch_description():
    gesture = os.path.join(get_package_share_directory('assist_special'), 'launch', 'real_gesture.launch.py')
    cfg = os.path.join(get_package_share_directory('assist_conductor'), 'config', 'conductor.yaml')
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in PASS.items()]
    args += [DeclareLaunchArgument('conductor_config', default_value=cfg),
             DeclareLaunchArgument('start_phase', default_value='READY'),
             # 12-03: 손동작은 전부 살리고 음성(세팅·치우기·물)은 덧붙임. 음성 시연 때 🤙 물을 끄려면 gesture_water:=false
             DeclareLaunchArgument('gesture_water', default_value='true'),
             # 치우기 연습: clear_practice:=true practice_seats:=1,2 (식탁에 손으로 차려 두고 정리만 되풀이)
             DeclareLaunchArgument('clear_practice', default_value='false'),
             DeclareLaunchArgument('practice_seats', default_value='1,2')]
    inc = IncludeLaunchDescription(PythonLaunchDescriptionSource(gesture), launch_arguments={
        **{k: LaunchConfiguration(k) for k in PASS}, 'task_request_topic': '/gesture/request',
        # 12-03: RealSense 는 지휘자가 직접 띄움 (해상도 바꿀 때 프로세스를 다시 띄우려고). realsense:=false 면 아무도 안 띄움
        'realsense': 'false'}.items())
    def conductor(ctx):
        c = ctx.launch_configurations
        on = lambda k: c[k].lower() in ('1', 'true', 'yes', 'on')   # noqa: E731
        return [Node(package='assist_conductor', executable='conductor', name='conductor', output='screen',
                     parameters=[c['conductor_config'],
                                 {'start_phase': c['start_phase'], 'own_camera': on('realsense'),
                                  'voice_only_tasks': [''] if on('gesture_water') else ['pour_water'],
                                  'clear_practice': on('clear_practice'),
                                  'practice_seats': [int(n) for n in c['practice_seats'].replace(' ', '').split(',') if n]}])]
    # 12-03: include 의 realsense:=false 가 바깥 설정까지 덮어써서 지휘자 own_camera 가 false 가 됐음 → include 를 scoped 그룹으로
    return LaunchDescription(args + [GroupAction([inc], scoped=True, forwarding=True), OpaqueFunction(function=conductor)])
