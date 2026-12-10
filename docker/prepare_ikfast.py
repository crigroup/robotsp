#!/usr/bin/env python
"""Build-time step: generate/compile the IKFast solver and link stats of the
Denso robot so that they are cached in ~/.openrave inside the image."""
import os, sys, time
os.environ['OPENRAVE_DATA'] = '/catkin_ws/src/raveutils/data:' + os.environ.get('OPENRAVE_DATA', '')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
t0 = time.time()
from rtsp_setup import load_airbus_world
env, robot, qhome, targets = load_airbus_world()
print('[prepare] IKFast + link stats ready in %.1f s, %d targets on the panel'
      % (time.time() - t0, len(targets)))
env.Destroy()
