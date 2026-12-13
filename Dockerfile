# RoboTSP (ICRA 2018) - headless replication image
#
# Ubuntu 16.04 + ROS Kinetic + OpenRAVE 0.9 (commit 7c5f5e27, built from source
# as in crigroup/openrave-installation) + FCL 0.5.0 + the catkin dependencies
# listed in robotsp.rosinstall (raveutils, openrave_catkin) and .travis.yml
# (baldor, criutils, lkh/glkh solvers). No viewer, no GPU needed.
#
# Build:
#   docker build --progress=plain -t osrr/crigroup__robotsp:demo .
# Run (unit tests + headless Airbus-panel example + benchmark vs bundled data):
#   docker run --rm --name osrr_robotsp -e ROS_MASTER_URI=http://localhost:11433 \
#       osrr/crigroup__robotsp:demo
# Options (env): DEMO_SIZES="25 50 100" subsets for the benchmark,
#   DEMO_GLKH=1 to also run the GLKH baseline (slow for >100 targets).
FROM ros:kinetic-ros-base-xenial

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# The ROS apt key shipped in the image expired; refresh it.
RUN rm -f /etc/apt/sources.list.d/ros*.list \
 && apt-key del 421C365BD9FF1F717815A3895523BAEEB01FA116 >/dev/null 2>&1 || true
RUN apt-get update -o Acquire::AllowInsecureRepositories=true || true \
 && apt-get install -y --no-install-recommends curl ca-certificates gnupg \
 && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | apt-key add - \
 && echo "deb http://packages.ros.org/ros/ubuntu xenial main" > /etc/apt/sources.list.d/ros1.list \
 && apt-get update

# OpenRAVE dependencies (from crigroup/openrave-installation, 16.04 branch)
RUN apt-get install -y --no-install-recommends build-essential cmake g++ git \
      python-dev python-setuptools wget ipython python-h5py python-numpy \
      python-pip python-wheel python-scipy qt5-default minizip \
      ann-tools libann-dev libassimp-dev libavcodec-dev libavformat-dev \
      libeigen3-dev libfaac-dev libflann-dev libfreetype6-dev liblapack-dev \
      libglew-dev libgsm1-dev libmpfi-dev libmpfr-dev libode-dev libogg-dev \
      libpcre3-dev libqhull-dev libswscale-dev libtinyxml-dev libvorbis-dev \
      libx264-dev libxml2-dev libxvidcore-dev libbz2-dev \
      libsoqt-dev-common libsoqt4-dev libccd-dev libcollada-dom2.4-dp-dev \
      liblog4cxx-dev libminizip-dev octomap-tools \
      libboost-all-dev libboost-python-dev \
 && rm -rf /var/lib/apt/lists/*

# sympy 0.7.1 is required by the IKFast generator of OpenRAVE 0.9
RUN pip install --no-cache-dir sympy==0.7.1

# FCL 0.5.0
RUN git clone https://github.com/flexible-collision-library/fcl /opt/fcl \
 && cd /opt/fcl && git checkout 0.5.0 && mkdir build && cd build \
 && cmake .. -DFCL_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release \
 && make -j"$(nproc)" && make install && cd / && rm -rf /opt/fcl

# OpenRAVE 0.9 (same commit as openrave-installation for 14.04/16.04)
RUN git clone https://github.com/rdiankov/openrave.git /opt/openrave \
 && cd /opt/openrave && git checkout 7c5f5e27eec2b2ef10aa63fbc519a998c276f908 \
 && mkdir build && cd build \
 && cmake -DODE_USE_MULTITHREAD=ON -DCMAKE_BUILD_TYPE=Release \
          -DOPT_VIDEORECORDING=OFF -DOPT_MATLAB=OFF -DOPT_OCTAVE=OFF .. \
 && make -j"$(nproc)" && make install && cd / && rm -rf /opt/openrave

# ROS / Python runtime dependencies of robotsp, raveutils, criutils, lkh
RUN apt-get update && apt-get install -y --no-install-recommends \
      python-catkin-tools python-enum34 python-networkx python-pygraphviz \
      python-progressbar python-matplotlib python-mock python-nose \
      python-termcolor python-opencv \
      ros-kinetic-resource-retriever ros-kinetic-image-geometry \
      ros-kinetic-python-orocos-kdl ros-kinetic-tf-conversions \
      ros-kinetic-cv-bridge ros-kinetic-trajectory-msgs \
      ros-kinetic-visualization-msgs ros-kinetic-sensor-msgs \
      ros-kinetic-geometry-msgs ros-kinetic-rostopic ros-kinetic-rosbash \
 && rm -rf /var/lib/apt/lists/*

# Catkin workspace with pinned dependency commits
WORKDIR /catkin_ws/src
RUN git clone https://github.com/crigroup/raveutils.git && git -C raveutils checkout b4f3552 \
 && git clone https://github.com/crigroup/openrave_catkin.git && git -C openrave_catkin checkout 7af0b75 \
 && git clone https://github.com/crigroup/baldor.git && git -C baldor checkout 10fabc5 \
 && git clone https://github.com/crigroup/criutils.git && git -C criutils checkout 8a92cf6 \
 && git clone https://github.com/crigroup/lkh.git && git -C lkh checkout 6fb139e
COPY . /catkin_ws/src/robotsp
WORKDIR /catkin_ws
RUN source /opt/ros/kinetic/setup.bash \
 && catkin_make -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -30

# Pre-generate the IKFast solver of the Denso robot in the Airbus world
# (cached in ~/.openrave so the demo does not compile it at run time)
RUN source /catkin_ws/devel/setup.bash \
 && python /catkin_ws/src/robotsp/docker/prepare_ikfast.py

ENV ROS_MASTER_URI=http://localhost:11433
ENTRYPOINT ["/catkin_ws/src/robotsp/docker/entrypoint.sh"]
CMD ["/catkin_ws/src/robotsp/docker/run_demo.sh"]
