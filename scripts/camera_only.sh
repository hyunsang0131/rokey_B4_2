#!/bin/bash
# 카메라 화면만: RealSense + Final_model 비전 + 화면 창 (로봇 실행기 없음 → 직접교시 하면서 보기). Ctrl+C 또는 창에서 q
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
LOG=~/data/integ_1130/logs/camera_$(date +%m%d_%H%M%S).log
ros2 launch realsense2_camera rs_launch.py camera_namespace:=/ align_depth.enable:=true enable_sync:=true > $LOG 2>&1 &
RS=$!
docker rm -f vision-final >/dev/null 2>&1
docker run --rm --name vision-final --network host --ipc host -e ROS_DOMAIN_ID=80 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  -v $HOME/.config/cyclonedds/cyclonedds.xml:/cyclonedds.xml:ro -e CYCLONEDDS_URI=file:///cyclonedds.xml \
  -v $HOME/data/vision_jinjja:/yolo_train:ro yolo-detection-snap:1130 bash -c "source /opt/ros/jazzy/setup.bash; cd /yolo_train/cobot2_tableware_vision_v23; python3 ros_debug/tableware_seg_depth_amodal.py --mode infer --ros-args -p model:=\$PWD/runs/merged_v2/weights/best.pt -p rgb_topic:=/camera/color/image_raw -p depth_topic:=/camera/aligned_depth_to_color/image_raw -p camera_info_topic:=/camera/color/camera_info -p device:=cpu -p max_fps:=5.0 -p tracker_backend:=none -p stationary_mode:=assume -p temporal_min_hits:=3 -p occlusion_merge_enable:=true" >> $LOG 2>&1 &
python3 ~/data/integ_1130/camera_view.py ${1:-/assist/perception/debug_image}
kill $RS 2>/dev/null; docker rm -f vision-final >/dev/null 2>&1
