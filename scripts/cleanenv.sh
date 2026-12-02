#!/bin/bash
# ws_dsr 없이 jazzy 만 source 한 깨끗한 셸
exec env -i HOME="${SIMHOME:-$HOME}" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin TERM=xterm LANG=C.UTF-8 ROS_DOMAIN_ID=177 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST bash -c "source /opt/ros/jazzy/setup.bash; [ -f install/setup.bash ] && source install/setup.bash; $*"
