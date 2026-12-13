#!/bin/bash
# Source the catkin workspace and expose raveutils' OpenRAVE data (worlds,
# robots, objects): its CMake only installs them on `make install`.
source /catkin_ws/devel/setup.bash
export OPENRAVE_DATA=/catkin_ws/src/raveutils/data${OPENRAVE_DATA:+:$OPENRAVE_DATA}
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://localhost:11433}
exec "$@"
