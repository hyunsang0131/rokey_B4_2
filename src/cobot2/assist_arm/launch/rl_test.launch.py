"""RL 실물 시험 한 번에 켜기 (2026-12-02). 로봇이 움직여요 — 펜던트 비상정지 담당자를 세워 두세요.

  ros2 launch assist_arm rl_test.launch.py                    # 켜고 명령 기다림 (set 1 3 / clear …)
  ros2 launch assist_arm rl_test.launch.py seats:=1,3         # 켜자마자 자리 1·3 세팅
  ros2 launch assist_arm rl_test.launch.py robot:=false       # 로봇 드라이버는 따로 켰을 때 (sodreal)
  ros2 launch assist_arm rl_test.launch.py seg_view:=true     # 은상 세그멘테이션 화면도 띄움
  ROS_DOMAIN_ID=77 ros2 launch assist_arm rl_test.launch.py dry_run:=true seats:=3   # 로봇 없이 흐름만 (가짜 검출, DB 는 실제 것을 씀)
  ros2 launch assist_arm rl_test.launch.py world:=false        # 호연 물체 위치 DB 없이
  ros2 launch assist_arm rl_test.launch.py speed:=slow         # 처음 한 번은 느리게 (slow | normal | full)

켜지는 것
  robot      두산 드라이버 (m0609_rg2_bringup, real, 192.168.1.100)
  camera     RealSense (~/.bashrc 의 realsense 별칭과 같은 설정)
  detection  인식 서비스 assist_detection. yolo-detection 컨테이너 안에서 자동으로 켜고, 런치를 끄면 같이 끈다
             (컨테이너에 따로 들어갈 필요 없음. 모델 /yolo_train/merged_v2/best.pt)
  seg_view   (선택) 은상 디버그 노드 + rqt_image_view (화면 전용, 로봇 인식에는 영향 없음)
  world      호연 world_bridge (DB_1130): 우리 DB·설정을 읽기만 해서 물체 위치를 ~/data/assist_arm/world_state.db 에 모음.
             세팅·정리가 끝날 때마다 식탁 스냅샷(/table/snapshot)으로 위치를 맞춤. 확인: ros2 run assist_world world_show
  rl_table_test  선반 → 자리 세팅 → 정리 (정책 L2 s96). 명령은 /rl_test/command, 자세한 건 노드 설명

명령 (다른 터미널)
  ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'set 1 3'}"
  ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'clear'}"
  ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'stop'}"
"""
import os
import subprocess

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

CONTAINER = 'yolo-detection'
DETECT = ('source /opt/ros/jazzy/setup.bash && source /ros2_ws/install/setup.bash && '
          'exec ros2 run assist_yolo assist_detection --ros-args -p model_path:=/yolo_train/merged_v2/best.pt')
SEG_VIEW = 'exec bash /yolo_train/cobot2_tableware_vision_v23/run_debug_ours.sh rim_v3'
CAMERA_PARAMS = {'enable_color': True, 'enable_depth': True, 'depth_module.depth_profile': '848x480x30',
                 'rgb_camera.color_profile': '1280x720x30', 'align_depth.enable': True, 'enable_rgbd': True,
                 'enable_sync': True, 'pointcloud.enable': True, 'pointcloud.stream_filter': 2,
                 'enable_accel': False, 'enable_gyro': False, 'initial_reset': True}


def _b(ctx, name):
    return ctx.launch_configurations[name].lower() in ('1', 'true', 'yes', 'on')


def _docker(*args):
    return subprocess.run(['docker', *args], capture_output=True, text=True, check=False)


def _stop_container_nodes(_ctx=None):
    """컨테이너 안 인식·디버그 노드 끄기 (docker exec 는 런치 종료 신호를 안으로 전하지 않음)."""
    _docker('exec', CONTAINER, 'pkill', '-INT', '-f', 'assist_detection')
    _docker('exec', CONTAINER, 'pkill', '-INT', '-f', 'tableware_seg_depth')
    return []


def setup(ctx):
    acts = []
    if _b(ctx, 'dry_run'):                             # 흐름만 확인: 로봇·카메라·인식 없이 가짜 검출
        for k in ('robot', 'camera', 'detection', 'seg_view'):
            ctx.launch_configurations[k] = 'false'
    if _b(ctx, 'robot'):
        bringup = os.path.join(get_package_share_directory('m0609_rg2_bringup'), 'launch', 'bringup.launch.py')
        acts.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(bringup),
            launch_arguments={'mode': 'real', 'host': ctx.launch_configurations['robot_ip'], 'port': '12345',
                              'model': 'm0609', 'rviz': ctx.launch_configurations['rviz'],
                              'camera': 'false'}.items()))   # 12-02: 안 주면 이 런치의 camera:=true 를 물려받아 카메라가 2개 켜짐
    if _b(ctx, 'camera'):
        acts.append(Node(package='realsense2_camera', executable='realsense2_camera_node', name='camera',
                         namespace='/', output='screen', parameters=[CAMERA_PARAMS]))
    if _b(ctx, 'detection') or _b(ctx, 'seg_view'):
        started = _docker('start', CONTAINER)
        if started.returncode != 0:
            print(f'[rl_test] 컨테이너 {CONTAINER} 를 켤 수 없어요: {started.stderr.strip()}')
        _stop_container_nodes()                        # 예전에 켜 둔 인식 노드가 남아 있으면 정리
        acts.append(RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=_stop_container_nodes)])))
    if _b(ctx, 'detection'):
        acts.append(ExecuteProcess(cmd=['docker', 'exec', CONTAINER, 'bash', '-c', DETECT],
                                   name='assist_detection', output='screen'))
    if _b(ctx, 'seg_view'):
        acts.append(ExecuteProcess(cmd=['docker', 'exec', CONTAINER, 'bash', '-c', SEG_VIEW],
                                   name='seg_debug', output='screen'))
        acts.append(Node(package='rqt_image_view', executable='rqt_image_view', output='screen',
                         arguments=['/assist/perception/rim_click_image']))
    if _b(ctx, 'world'):
        world_cfg = os.path.join(get_package_share_directory('assist_world'), 'config', 'world_bridge.yaml')
        layout = os.path.join(get_package_share_directory('assist_arm'), 'config', 'table_layout.yaml')
        acts.append(Node(package='assist_world', executable='world_bridge', name='world_bridge', output='screen',
                         parameters=[world_cfg, {'layout_path': layout}]))
    imp = os.path.join(get_package_prefix('dsr_common2'), 'lib', 'dsr_common2', 'imp')
    env = {'PYTHONPATH': imp + os.pathsep + os.environ.get('PYTHONPATH', '')}
    params = [ctx.launch_configurations['params_file'],
              {'seats': ctx.launch_configurations['seats'], 'seed': _b(ctx, 'seed'),
               'speed': ctx.launch_configurations['speed'], 'planner_mode': ctx.launch_configurations['planner'],
               'shelf_perception': not _b(ctx, 'dry_run'),   # 수저는 구역 안 아무 순서 → 세팅 전에 인식해 U1~U6 배정 (dry 는 가짜 선반 검출 없음)
               'shelf_stack_check': not _b(ctx, 'dry_run'),   # 12-02 그릇 더미마다 위에서 보고 구성을 정해 DB 재고로
               'start_observing': False, 'return_to_observe': False, 'dry_run': _b(ctx, 'dry_run'), 'world_snapshot': _b(ctx, 'world')}]
    test = Node(package='assist_arm', executable='rl_table_test', name='task_manager', output='screen',
                emulate_tty=True, parameters=params, additional_env=env)
    delay = float(ctx.launch_configurations['start_delay']) if (_b(ctx, 'robot') or _b(ctx, 'detection')) else 0.0
    acts.append(TimerAction(period=delay, actions=[test]) if delay > 0 else test)
    return acts


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('assist_arm'), 'config', 'assist_arm.yaml')
    args = {'params_file': cfg, 'robot': 'true', 'robot_ip': '192.168.1.100', 'camera': 'true',
            'detection': 'true', 'seg_view': 'false', 'seats': '', 'seed': 'true', 'speed': 'normal',
            'planner': 'rl', 'start_delay': '12.0', 'rviz': 'false', 'dry_run': 'false', 'world': 'true'}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
                             + [OpaqueFunction(function=setup)])
