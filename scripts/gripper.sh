#!/bin/bash
# RG2 그리퍼 터미널 조종 (run_real.sh 안 돌 때만). 예: ./gripper.sh / ./gripper.sh open / ./gripper.sh width 60
source /opt/ros/jazzy/setup.bash
source ~/data/integ_1130/repo/install/setup.bash
exec python3 ~/data/integ_1130/repo/src/cobot2/assist_arm/tools/gripper.py "$@"
