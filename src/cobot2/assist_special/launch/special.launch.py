"""특수 동작 포함 실행. 현상 님 task_manager 대신 special_task_manager 를 띄운다 (같은 노드 이름 task_manager,
같은 파라미터 파일). bringup_all 과 같이 띄우면 task_manager 가 둘이 되니 같이 쓰지 말 것.

  ros2 launch assist_special special.launch.py dry_run:=true                  # 로봇 없이 (로그만)
  ros2 launch assist_special special.launch.py team_nodes:=true               # 손·물체 인식, 의도, 안전 노드도 같이
  손등 흔들기 제스처(wipe_table)는 기본으로 매직블록 닦기(wipe_mirror). 팀 걸레 닦기로 돌리려면 wipe_gesture_mirror:=false
요청 예: ros2 topic pub --once /assist/request assist_arm_msgs/msg/TaskRequest "{task: wipe_mirror, source: test}"
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node


def _b(ctx, name):
    return ctx.launch_configurations[name].lower() in ('1', 'true', 'yes', 'on')


def setup(ctx):
    P = ctx.launch_configurations['params_file']
    tm = {'dry_run': _b(ctx, 'dry_run'), 'special_config': ctx.launch_configurations['special_config']}
    if ctx.launch_configurations['waypoints_file']:          # 시뮬레이션: 가짜 검출(dry_detections)을 더한 파일
        tm['waypoints_file'] = ctx.launch_configurations['waypoints_file']
    env = {'SPECIAL_OVERRIDE_POUR': ctx.launch_configurations['override_pour'],
           'SPECIAL_OVERRIDE_WIPE_TABLE': ctx.launch_configurations['wipe_gesture_mirror']}
    nodes = [Node(package='assist_special', executable='special_task_manager', name='task_manager',
                  output='screen', parameters=[P, tm], additional_env=env)]
    if _b(ctx, 'team_nodes'):
        nodes += [Node(package='assist_arm', executable=e, output='screen', parameters=[P])
                  for e in ('hand_perception', 'object_perception', 'intent_node', 'safety_monitor')]
    return nodes


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('assist_arm'), 'config', 'assist_arm.yaml')
    sp = os.path.join(get_package_share_directory('assist_special'), 'config', 'special_skills.yaml')
    args = {'params_file': cfg, 'special_config': sp, 'dry_run': 'false', 'team_nodes': 'false',
            'override_pour': 'true', 'wipe_gesture_mirror': 'true', 'waypoints_file': ''}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
                             + [OpaqueFunction(function=setup)])
