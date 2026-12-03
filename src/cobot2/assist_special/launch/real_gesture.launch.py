"""실물 한 번에: RealSense → (손) 손동작·콕 / (물체) Final_model 비전 → scene_bridge → 실행기(특수 동작 포함) → world DB.

  ros2 launch assist_special real_gesture.launch.py                    # 로봇·카메라 실물
  ros2 launch assist_special real_gesture.launch.py dry_run:=true      # 로봇 없이 (카메라·비전·손동작만 실물)
  ros2 launch assist_special real_gesture.launch.py realsense:=false   # 카메라를 따로 켰을 때
  ros2 launch assist_special real_gesture.launch.py use_voice:=true    # + 음성(보조): '테이블 전체 세팅'·'전체 치우기'
      voice_mic:=false (마이크 없이 /voice/text_in 시험) voice_confirm:=true (실행 전 '네' 확인) voice_min_confidence:=0.8

띄우는 것
  realsense2_camera     camera_namespace:=/ align_depth → /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw
  vision (docker)       Final_model 안정화 노드 (CPU), 이미지 yolo-detection-snap:1130 의 1회용 컨테이너 vision-final
                        → /assist/perception/stable_scene_json  (원래 yolo-detection 컨테이너는 그대로)
  scene_bridge          장면 → /assist/get_3d_position (실행기), 로봇이 멈추면 /assist/perception/robot_stationary
  hand_perception       RealSense 손 (관찰 자세에서) → /rs/landmarks, /rs/hand_table
  intent_node           손동작·콕(point/point2/point3)·음성 → /assist/request
  safety_monitor
  task_manager          special_task_manager (팀 실행기 + 물 따르기·휴지·닦기 미러링). planner_mode 는 rule (RL 안 씀)
  world_bridge          형님 assist_world DB (world_state.db)
좌표: 손눈 보정은 assist_arm/config/T_gripper2camera_tcp174.npy (현상 님 11-30, TCP 174 기준). 펜던트 TCP 가 GripperDA_v1(174) 이어야 맞다.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _b(ctx, name):
    return ctx.launch_configurations[name].lower() in ('1', 'true', 'yes', 'on')


def cyclone_args():
    """호스트와 같은 CycloneDDS 설정(lo 전용 등)을 컨테이너에도. 없으면 localhost 탐색만 맞춤 (12-01: 설정이 달라 토픽을 못 받음)"""
    uri = os.environ.get('CYCLONEDDS_URI', '')
    path = uri[len('file://'):] if uri.startswith('file://') else ''
    if path and os.path.isfile(path):
        return ['-v', f'{path}:/cyclonedds.xml:ro', '-e', 'CYCLONEDDS_URI=file:///cyclonedds.xml']
    rng = os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE', '')
    return ['-e', f'ROS_AUTOMATIC_DISCOVERY_RANGE={rng}'] if rng else []


def setup(ctx):
    c = ctx.launch_configurations
    P = c['params_file']
    tm = {'dry_run': _b(ctx, 'dry_run'), 'special_config': c['special_config'], 'planner_mode': 'rule',
          # 12-01 실물: 휴지 상자 위 도착 오차 3.18 mm 로 '미도달' 실패 (기준 3.0) → 5 mm. 자세 각도 기준(2°)은 그대로
          'motion_position_tolerance_mm': 5.0}
    # 시작 스캔: dry_run 이면 팔이 안 움직여 카메라가 제자리 → 좌표가 틀리므로 기본 끔 (scan_on_start:=true 로 강제)
    tm['scan_on_start'] = _b(ctx, 'scan_on_start') if c['scan_on_start'] else not _b(ctx, 'dry_run')
    env = {'SPECIAL_OVERRIDE_POUR': 'true', 'SPECIAL_OVERRIDE_WIPE_TABLE': c['wipe_gesture_mirror'],
           'PYTHONUNBUFFERED': '1'}   # 12-02: RG2 드라이버 print(상태)가 버퍼에 남아 로그에 안 나왔음
    out = []
    if _b(ctx, 'realsense'):
        rs = os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
        out.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(rs), launch_arguments={
            'camera_namespace': '/', 'align_depth.enable': 'true', 'enable_sync': 'true',
            # 12-01: 기본 1280x720 → 깊이 정렬이 CPU 로 2 장/초뿐 → 비전 0.5 장/초. 640x480·15 로 낮춤 (내부값은 camera_info 로 따라감)
            'rgb_camera.color_profile': '640,480,15', 'depth_module.depth_profile': '640,480,15'}.items()))
    if _b(ctx, 'vision'):
        dom = os.environ.get('ROS_DOMAIN_ID', '0')
        out.append(ExecuteProcess(cmd=[
            'docker', 'run', '--rm', '--name', 'vision-final', '--network', 'host', '--ipc', 'host',
            # 12-03: RTX 4060 사용 (CPU 682 ms/장 → GPU 7 ms/장, 같은 merged_v2 모델). vision_gpu:=false 면 예전처럼 CPU
            *(['--gpus', 'all'] if _b(ctx, 'vision_gpu') else []),
            '-e', f'ROS_DOMAIN_ID={dom}', '-e', 'RMW_IMPLEMENTATION=rmw_cyclonedds_cpp', '-e', 'PYTHONUNBUFFERED=1',
            *cyclone_args(),
            '-v', f"{c['vision_dir']}:/yolo_train:ro", c['vision_image'], 'bash', '-c',
            'source /opt/ros/jazzy/setup.bash; cd /yolo_train/cobot2_tableware_vision_v23; '
            # 12-01 17:20 비전 진짜 최종본(Final_model/Real_Ultra_Choijong): rim_v3 노드 (같은 merged_v2 모델·같은 토픽) + 마스크 3D 점(pts_cam_m) 추가
            'python3 ros_debug/tableware_seg_depth_rim_v3.py --mode infer --ros-args '
            '-p model:=$PWD/runs/merged_v2/weights/best.pt '
            '-p rgb_topic:=/camera/color/image_raw -p depth_topic:=/camera/aligned_depth_to_color/image_raw '
            '-p camera_info_topic:=/camera/color/camera_info -p device:=' + ('cuda:0' if _b(ctx, 'vision_gpu') else 'cpu') + ' -p conf:=0.25 -p imgsz:=640 '
            '-p max_fps:=5.0 -p tracker_backend:=none -p stationary_mode:=require_topic '
            # 12-01: 기울여 본 상자·눕힌 물통은 마스크 안 깊이 차가 커서 확정이 안 됨 → 깊이 퍼짐 허용 8 → 15 cm
            '-p temporal_max_depth_spread_m:=0.15 -p temporal_max_xyz_spread_m:=0.035 '
            '-p temporal_window:=5 -p temporal_min_hits:=3 -p temporal_ema_alpha:=0.15 '
            '-p occlusion_merge_enable:=true -p containment_enable:=true'],
            output='screen'))
    out += [
        Node(package='assist_arm', executable='scene_bridge', output='screen',
             parameters=[P, {'max_scene_age_sec': 4.0, 'wait_scene_sec': 6.0}]),   # 12-01: 비전이 CPU 로 ~0.6 장/초 → 1.5 s 면 늘 '오래됨'
        # 12-03: mp_python:=<venv python> 이면 그 파이썬으로 실행 (시스템 protobuf 가 5 이상이면 mediapipe 0.10.21 이 안 뜸)
        Node(package='assist_arm', executable='hand_perception', output='screen', parameters=[P],
             **({'prefix': c['mp_python']} if c['mp_python'] else {})),
        Node(package='assist_arm', executable='intent_node', output='screen', parameters=[P]),
        Node(package='assist_arm', executable='safety_monitor', output='screen',
             parameters=[P, {'auto_resume': True, 'resume_delay_sec': 2.0,   # 12-01 형님: 손이 가까워 일시정지 → 2 초 벗어나 있으면 자동 재개
                             'heartbeat_timeout': 4.0,      # 12-01: CPU 부하 때 1.5 s 로는 거짓 정지 (webcam·task_manager)
                             'required_nodes': ['pose_node', 'gesture_node', 'finger_pointer', 'task_manager']}]),  # 웹캠은 보조라 빼
        Node(package='assist_special', executable='special_task_manager', name='task_manager', output='screen',
             parameters=[P, tm], additional_env=env,
             # 12-03 지휘자(assist_conductor) 통합: task_request_topic:=/gesture/request 면 지휘자를 거친 요청만 받음
             remappings=[('/assist/request', c['task_request_topic'])] if c['task_request_topic'] != '/assist/request' else []),
    ]
    if _b(ctx, 'world'):
        out.append(Node(package='assist_world', executable='world_bridge', output='screen',
                        parameters=[{'apply_task_log': False}]))   # 좌표는 실행기가 직접 기록 (world_recorder)
    if _b(ctx, 'use_voice'):
        # 음성(보조): "테이블 전체 세팅"·"전체 치우기" 만 gesture 와 같은 /assist/request 로 (assist_voice/voice_gate).
        # use_voice:=false(기본)면 이 블록이 없어 통합 전과 똑같은 노드·토픽으로 뜬다.
        voice = os.path.join(get_package_share_directory('assist_voice'), 'launch', 'voice.launch.py')
        # params_file 를 꼭 넘김: 안 넘기면 이 launch 의 params_file(assist_arm.yaml)이 새어 들어가
        # voice_dev_bridge enabled 가 false 로 떠서 마이크가 안 켜짐 (12-03)
        out.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(voice), launch_arguments={
            'params_file': os.path.join(get_package_share_directory('assist_voice'), 'config', 'voice_gate.yaml'),
            'mic': c['voice_mic'], 'require_confirmation': c['voice_confirm'],
            'min_confidence': c['voice_min_confidence']}.items()))
    return out


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('assist_arm'), 'config', 'assist_arm.yaml')
    sp = os.path.join(get_package_share_directory('assist_special'), 'config', 'special_skills.yaml')
    args = {'params_file': cfg, 'special_config': sp, 'dry_run': 'false', 'realsense': 'true', 'vision': 'true', 'vision_gpu': 'true',
            'world': 'true', 'wipe_gesture_mirror': 'true', 'scan_on_start': '',
            'vision_dir': os.path.expanduser('~/data/vision_ultra/Real_Ultra_Choijong'), 'vision_image': 'yolo-detection-snap:1130',
            # 음성(보조). use_voice:=true 일 때만 쓰임. voice_mic:=false 면 마이크 없이 /voice/text_in 시험만
            'use_voice': 'false', 'voice_mic': 'true', 'voice_confirm': 'false', 'voice_min_confidence': '',
            # 실행기가 받는 요청 토픽. 기본은 통합 전과 같음. 지휘자와 같이 띄울 때 /gesture/request
            'task_request_topic': '/assist/request',
            # 손 인식(mediapipe)을 돌릴 파이썬. 비우면 시스템 파이썬 (통합 전과 같음)
            'mp_python': ''}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
                             + [OpaqueFunction(function=setup)])
