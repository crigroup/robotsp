#!/usr/bin/env python
"""Headless version of scripts/airbus_challenge_example.py: RoboTSP on all the
drilling targets of the Airbus panel (Denso VS060 + drill), same parameters,
no viewer and no IPython console. Prints the task sequence and the times."""
import os, sys, json, time, logging
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import criutils as cu
import robotsp as rtsp
from rtsp_setup import load_airbus_world

cu.logger.initialize_logging(format_level=logging.INFO)
np.random.seed(int(os.environ.get('DEMO_SEED', '0')))
env, robot, qhome, targets = load_airbus_world()
params = rtsp.solver.SolverParameters()
params.tsp_solver = rtsp.tsp.two_opt
params.tspace_metric = rtsp.metric.euclidean_fn
params.cspace_metric = rtsp.metric.max_joint_diff_fn
params.cspace_metric_args = (1./robot.GetActiveDOFMaxVel(),)
params.qhome = qhome
params.standoff = 0.01
params.step_size = np.pi/6.
params.try_swap = False
params.planner = 'BiRRT'
params.max_iters = 100
params.max_ppiters = 30
print('[airbus] Running RoboTSP on {0} targets'.format(len(targets)))
trajs, info = rtsp.solver.robotsp_solver(robot, targets, params)
nconf = sum(len(b) for b in info['bins'])
failed = sum(1 for t in trajs if t is None)
print('[airbus] IK solutions (C-space nodes): {0}'.format(nconf))
print('[airbus] Task-space tour (target order, 0 = home): {0}'.format(
      ' '.join(str(i) for i in info['ttour'])))
print('[airbus] Task-space tour length: {0:.3f} m'.format(info['tcost']))
print('[airbus] C-space tour cost (max-joint-diff metric): {0:.3f} s'.format(info['ccost']))
print('[airbus] CPU times: IK {0:.2f} s, TSP {1:.2f} s, metric {2:.2f} s, '
      'dijkstra {3:.2f} s, planning {4:.2f} s'.format(info['ik_cpu_time'],
      info['tsp_cpu_time'], info['metric_cpu_time'], info['dijkstra_cpu_time'],
      sum(info['traj_cpu_times'])))
print('[airbus] Planning time (total RoboTSP CPU time): {0:.1f} s'.format(info['solver_cpu_time']))
print('[airbus] Task execution time (cycle time): {0:.1f} s'.format(info['task_execution_time']))
print('[airbus] Trajectories: {0} planned, {1} failed'.format(len(trajs), failed))
ok = (failed == 0 and len(info['ttour']) == len(targets) + 1
      and np.isfinite(info['task_execution_time']))
print('[airbus] RESULT: {0}'.format('PASS' if ok else 'FAIL'))
env.Destroy()
sys.exit(0 if ok else 1)
