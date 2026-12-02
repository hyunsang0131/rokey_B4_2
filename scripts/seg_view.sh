#!/bin/bash
# 비전이 그린 segmentation + label 화면 (run_real.sh 켠 뒤 다른 터미널에서)
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
exec python3 ~/data/integ_1130/seg_view.py "$@"
