import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('assist_world'), 'config', 'world_bridge.yaml')
    params = [cfg]
    try:   # layout_path 가 비어 있으면 assist_arm 의 table_layout.yaml
        layout = os.path.join(get_package_share_directory('assist_arm'), 'config', 'table_layout.yaml')
        params.append({'layout_path': layout})
    except Exception:  # noqa: BLE001
        pass
    return LaunchDescription([Node(package='assist_world', executable='world_bridge', name='world_bridge',
                                   output='screen', parameters=params)])
