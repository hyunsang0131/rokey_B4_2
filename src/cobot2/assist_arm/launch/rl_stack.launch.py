"""RL 실행 스택 (2026-12-03 통합). 손동작 스택(ho_final real_gesture)과 함께 띄우고 지휘자(assist_conductor)가 부른다.

  ros2 launch assist_arm rl_stack.launch.py                 # RL 실행기 + RL 인식 서비스(컨테이너)
  ros2 launch assist_arm rl_stack.launch.py dry_run:=true   # 로봇·인식 없이 흐름만

손동작 스택이 이미 띄우는 것은 띄우지 않는다: 로봇 드라이버(bringup), RealSense, world_bridge.
같은 이름 충돌을 피해 RL 쪽만 옮긴다:
  노드 이름 task_manager → rl_task_manager
  /assist/request·state·observing·scene·task_done·work_point, /table/snapshot → /rl/...
  인식 서비스 /assist/get_3d_position → /rl/get_3d_position (손동작 쪽 scene_bridge 와 같은 이름이었음)
  DB ~/data/assist_arm/assist_arm.db → ~/data/assist_arm_rl/assist_arm.db, 자리 파일도 같은 폴더
같이 쓰는 것: /safety/* (정지·일시정지), /assist/announce, /onrobot/sendCommand, 손-눈 보정, table_layout.yaml.
RealSense 해상도(1280x720 30fps)는 지휘자가 RL 작업 직전에 바꾼다.
"""
import os
import subprocess

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnShutdown
from launch_ros.actions import Node

DATA = os.path.expanduser('~/data/assist_arm_rl')
REMAPS = [(f'/assist/{t}', f'/rl/{t}') for t in ('state', 'observing', 'scene', 'task_done', 'work_point')]
# TaskManager 기본 입구(/assist/request)는 안 쓰는 이름으로 — RL 요청은 rl_service 의 /rl/request 로만 받는다
REMAPS += [('/assist/request', '/rl/unused_request'),('/table/snapshot', '/rl/table/snapshot'), ('/rl_test/command', '/rl/test_command')]


def _b(ctx, name):
    return ctx.launch_configurations[name].lower() in ('1', 'true', 'yes', 'on')


def _detect_cmd(service):
    return ('source /opt/ros/jazzy/setup.bash && source /ros2_ws/install/setup.bash && '
            'exec ros2 run assist_yolo assist_detection --ros-args -p model_path:=/yolo_train/merged_v2/best.pt '
            f'-p service_name:={service}')


def setup(ctx):
    c = ctx.launch_configurations
    container, service = c['container'], c['detection_service']
    acts = []
    dry = _b(ctx, 'dry_run')
    if _b(ctx, 'detection') and not dry:
        r = subprocess.run(['docker', 'start', container], capture_output=True, text=True, check=False)
        if r.returncode != 0:
            print(f'[rl_stack] 인식 컨테이너 {container} 를 켤 수 없어요: {r.stderr.strip()} '
                  '(scripts/rl_vision_container.sh 로 만들기)')
        stop = ['docker', 'exec', container, 'pkill', '-INT', '-f', 'assist_detection']
        subprocess.run(stop, capture_output=True, check=False)
        acts.append(RegisterEventHandler(OnShutdown(on_shutdown=[ExecuteProcess(cmd=stop)])))
        acts.append(ExecuteProcess(cmd=['docker', 'exec', container, 'bash', '-c', _detect_cmd(service)],
                                   name='rl_detection', output='screen'))
    with open(c['params_file']) as f:
        base = (yaml.safe_load(f).get('task_manager') or {}).get('ros__parameters') or {}
    os.makedirs(DATA, exist_ok=True)
    params = [base, {
        'seats': '', 'seed': _b(ctx, 'seed'), 'speed': c['speed'], 'planner_mode': c['planner'],
        'detection_service': service, 'seats_file': os.path.join(DATA, 'seats.yaml'),
        'shelf_perception': not dry, 'shelf_stack_check': not dry,
        'start_observing': False, 'return_to_observe': False, 'dry_run': dry, 'world_snapshot': False}]
    imp = os.path.join(get_package_prefix('dsr_common2'), 'lib', 'dsr_common2', 'imp')
    env = {'PYTHONPATH': imp + os.pathsep + os.environ.get('PYTHONPATH', ''),
           'ASSIST_ARM_DB': os.path.join(DATA, 'assist_arm.db'), 'ASSIST_DSR_NODE': 'rl_task_dsr',
           'PYTHONUNBUFFERED': '1'}
    acts.append(Node(package='assist_arm', executable='rl_service', name='rl_task_manager', output='screen',
                     emulate_tty=True, parameters=params, additional_env=env, remappings=REMAPS))
    return acts


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('assist_arm'), 'config', 'assist_arm.yaml')
    args = {'params_file': cfg, 'detection': 'true', 'container': 'yolo-detection-rl',
            'detection_service': '/rl/get_3d_position', 'seed': 'true', 'speed': 'normal', 'planner': 'rl',
            'dry_run': 'false'}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
                             + [OpaqueFunction(function=setup)])
