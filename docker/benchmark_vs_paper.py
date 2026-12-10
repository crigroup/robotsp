#!/usr/bin/env python
"""Re-run the paper benchmarks of scripts/run_benchmarks.py (same random
subsets, seed 1, same default arguments) headlessly and compare them with the
authors' results stored in data/benchmarks.hdf5 (used for the paper figures).

  * TSP solvers (2-Opt, RNN) on the Euclidean task-space graph
  * 'others': RoboTSP and TSP C-Space (optionally GLKH) vs the stored values
"""
import os, sys, time, logging
import h5py
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import criutils as cu
import robotsp as rtsp
from rtsp_setup import load_airbus_world

cu.logger.initialize_logging(format_level=logging.WARNING)
H5 = '/catkin_ws/src/robotsp/data/benchmarks.hdf5'
sizes = [int(s) for s in os.environ.get('DEMO_SIZES', '25 50 100 150 200 245').split()]
run_glkh = os.environ.get('DEMO_GLKH', '0') == '1'
ref = h5py.File(H5, 'r')

env, robot, qhome, targets = load_airbus_world()
num_targets = len(targets)
np.random.seed(1)
all_sizes = [25, 50, 100, 150, 200, 245]
subsets = {}
for num in all_sizes:
  subsets[num] = np.random.choice(num_targets, size=num, replace=False).tolist()

ok = True
# --- TSP solvers on the Euclidean graph (targets[:num], as in the script)
print('\n=== TSP solvers (task space, Euclidean) vs data/benchmarks.hdf5 ===')
g = ref['tsp']; ref_sizes = list(g['number_of_targets'][()])
names = list(g['solvers'][()])
coords = [t.pos() for t in targets]
print('{:>5} {:>8} {:>10} {:>10} {:>9} {:>9}'.format('n', 'solver', 'cost', 'cost_ref', 'cpu[s]', 'cpu_ref'))
for num in sizes:
  j = ref_sizes.index(num)
  graph = rtsp.construct.from_coordinate_list(coords[:num], distfn=rtsp.metric.euclidean_fn)
  for i, (name, fn) in [(1, ('2-Opt', rtsp.tsp.two_opt)), (2, ('RNN', rtsp.tsp.nearest_neighbor))]:
    t0 = time.time(); tour = fn(graph); cpu = time.time() - t0
    cost = rtsp.tsp.compute_tour_cost(graph, tour)
    print('{:>5} {:>8} {:>10.4f} {:>10.4f} {:>9.3f} {:>9.3f}'.format(num, name, cost,
          g['cost'][i, j], cpu, g['cpu_time'][i, j]))
    if name == '2-Opt' and abs(cost - g['cost'][i, j]) > 1e-3:
      ok = False
  print('{:>5} {:>8} {:>10} {:>10.4f} {:>9} {:>9.3f}   (SCIP exact, not re-run)'.format(
        num, 'Exact', '-', g['cost'][0, j], '-', g['cpu_time'][0, j]))

# --- RoboTSP vs alternatives
print('\n=== Robotic task sequencing (Denso + Airbus panel) vs data/benchmarks.hdf5 ===')
o = ref['others']; methods = list(o['methods'][()]); oref_sizes = list(o['number_of_targets'][()])
params = rtsp.solver.SolverParameters()
params.standoff = 0.01
params.planner = 'birrt'
params.max_iters = 100
params.max_ppiters = 30
params.cspace_metric = rtsp.metric.max_joint_diff_fn
params.cspace_metric_args = (1./robot.GetActiveDOFMaxVel(), )
params.step_size = np.deg2rad(45)
params.trace_level = 0
print('{:>5} {:>12} {:>9} {:>9} {:>10} {:>10} {:>9} {:>9}'.format('n', 'method',
      'cost', 'cost_ref', 'exec[s]', 'exec_ref', 'cpu[s]', 'cpu_ref'))
results = {}
for num in sizes:
  j = oref_sizes.index(num)
  tsub = [targets[l] for l in subsets[num]]
  runs = [('TSP C-Space', rtsp.solver.tsp_cspace_solver), ('RoboTSP', rtsp.solver.robotsp_solver)]
  if run_glkh:
    params.max_trials = 100
    runs.insert(0, ('GLKH100', rtsp.solver.glkh_solver))
  for label, fn in runs:
    # NB: run_benchmarks.py stores GLKH with 100 trials in row 0, whose label
    # is 'GLKH1000' (labels are listed in reverse order of max_trials)
    i = 0 if label == 'GLKH100' else methods.index(label)
    trajs, info = fn(robot, tsub, params)
    results[(num, label)] = info
    print('{:>5} {:>12} {:>9.3f} {:>9.3f} {:>10.2f} {:>10.2f} {:>9.2f} {:>9.2f}'.format(
          num, label, info['ccost'], o['cspace_cost'][i, j], info['task_execution_time'],
          o['execution_time'][i, j], info['solver_cpu_time'], o['cpu_time'][i, j]))
    if not np.isfinite(info['task_execution_time']):
      ok = False
  for label in methods:
    if label.startswith('GLKH') and not run_glkh:
      i = methods.index(label)
      ntr = {0: 100, 1: 500, 2: 1000}[i]
      print('{:>5} {:>12} {:>9} {:>9.3f} {:>10} {:>10.2f} {:>9} {:>9.2f}   (reference only)'.format(
            num, 'GLKH%dtr' % ntr, '-', o['cspace_cost'][i, j], '-', o['execution_time'][i, j], '-', o['cpu_time'][i, j]))
  r = results[(num, 'RoboTSP')]
  if r['ccost'] > results[(num, 'TSP C-Space')]['ccost'] + 1e-9:
    print('      note: RoboTSP C-space cost above TSP C-Space for n=%d' % num)
print('\n[bench] RESULT: {0}'.format('PASS' if ok else 'FAIL'))
env.Destroy()
sys.exit(0 if ok else 1)
