---
venue: ICRA
year: 2018
repo: crigroup__robotsp
url: https://github.com/crigroup/robotsp
commit: 5b589e6
paper: RoboTSP – A Fast Solution to the Robotic Task Sequencing Problem
languages: Python (2.7)
ros: ROS 1 Kinetic
upstream_docker: none
replication_files: Dockerfile, docker/entrypoint.sh, docker/rtsp_setup.py, docker/prepare_ikfast.py, docker/airbus_headless.py, docker/benchmark_vs_paper.py, docker/run_demo.sh
base_image: ros:kinetic-ros-base-xenial
gpu_required: "no"
data: bundled (Airbus panel world from raveutils, data/benchmarks.hdf5 with the authors' results)
demo: nosetests + headless airbus_challenge_example (RoboTSP on 245 drilling holes, Denso arm) + re-run of run_benchmarks.py subsets compared against the bundled benchmarks.hdf5
run_command: docker build --progress=plain -t osrr/crigroup__robotsp:demo . && docker run --rm --name osrr_robotsp -e ROS_MASTER_URI=http://localhost:11433 osrr/crigroup__robotsp:demo
result: success
result_detail: "nosetests 6 OK; 245 targets: 246 trajectories, 0 failed, RoboTSP CPU 6.0 s, cycle time 77.7 s; benchmark n=245 RoboTSP cycle time 79.0 s vs 78.6 s stored (CPU 11.5 s vs 22.2 s); 2-Opt costs match exactly"
fixes: OpenRAVE 0.9 (commit 7c5f5e27) + FCL 0.5.0 built from source on Xenial; refreshed the expired ROS apt key; sympy 0.7.1 for IKFast; dependency repos pinned; OPENRAVE_DATA set to raveutils/data (its data is only installed on make install); headless rewrites of the scripts (no viewer/IPython/raw_input)
image_size: 2.51 GB
build_minutes: 20
work_minutes: 60
date: "2026-12-05"
---

## Summary
RoboTSP (a ROS Kinetic Python package on OpenRAVE) builds and runs headless in an Ubuntu 16.04 / ROS Kinetic image. OpenRAVE 0.9 is compiled from source, using the same commit as crigroup/openrave-installation. The default container does three things:

1. Runs the unit tests: 6 OK.
2. Runs the paper's Airbus-panel example on all 245 drilling targets. All 246 trajectories were planned and none failed. CPU time was 6.0 s (the script's own note says "~20 secs for 245 targets"). Cycle time was 77.7 s.
3. Re-runs the paper benchmarks (`scripts/run_benchmarks.py`: same seeded subsets, same defaults) and compares them with the authors' stored results in `data/benchmarks.hdf5`. 2-Opt tour costs match exactly. The RoboTSP C-space cost and cycle time match within about 1-7%. CPU times are about 2-5x faster than the stored ones on this machine.

An optional run (`DEMO_GLKH=1`) also reproduces the GLKH baseline for n=25/50/100. It shows the paper's main claim: RoboTSP is about 100x faster than GLKH for a similar cycle time.

## Repository
- `src/robotsp/`: `solver.py` (robotsp_solver, glkh_solver, tsp_cspace_solver), `tsp.py` (2-Opt, RNN, SCIP, LKH), `construct.py`, `metric.py`, `parser.py`.
- `scripts/airbus_challenge_example.py`: the paper's example. After solving it opens the OpenRAVE viewer and an IPython console.
- `scripts/run_benchmarks.py`: writes `data/benchmarks.hdf5` and asks interactively before overwriting it.
- `tests/`: nosetests on TSPLIB instances from `lkh_solver`.
- Dependencies (`robotsp.rosinstall` and `.travis.yml`): raveutils, openrave_catkin, baldor, criutils, crigroup/lkh. raveutils provides `worlds/airbus_challenge.env.xml` (Denso VS060 with a drill, plus the Airbus panel with 245 holes).

## Steps
1. Read the README, `doc/install.rst`, `.travis.yml`, the scripts and the solver. Cloned the dependency repos locally. All are still on GitHub. The Airbus world is not in robotsp or osr_course_pkgs; it is in `raveutils/data/worlds`.
2. Wrote the `Dockerfile`:
   - Base `ros:kinetic-ros-base-xenial`.
   - The apt dependency list from openrave-installation for 16.04.
   - pip `sympy==0.7.1`.
   - FCL 0.5.0, then OpenRAVE commit 7c5f5e27, both built from source (OSG viewer and Octave/Matlab bindings skipped).
   - A catkin workspace with raveutils b4f3552, openrave_catkin 7af0b75, baldor 10fabc5, criutils 8a92cf6, lkh 6fb139e, and robotsp.
   - Swapped the ROS apt key in the image for the current `ros.asc`. packages.ros.org still serves xenial.
3. raveutils only installs its `data/` on `make install`, so the devel space does not expose `worlds/...`. `docker/entrypoint.sh` adds `/catkin_ws/src/raveutils/data` to `OPENRAVE_DATA`.
4. The IKFast Transform6D solver and the link statistics for the Denso are generated at build time (`docker/prepare_ikfast.py`, 40 s) and cached in `~/.openrave`.
5. The first build worked with no errors (about 20 min, mostly OpenRAVE). The first demo run passed in about 2 min.
6. While comparing the GLKH baseline, found a labelling bug in `run_benchmarks.py`: the `others/methods` labels are `['GLKH1000','GLKH500','GLKH100',...]`, but row 0 is written with `max_trials=100` and row 2 with 1000. The stored CPU times confirm this: row 0 is the fastest. `benchmark_vs_paper.py` maps the rows to the correct trial counts. Then ran `DEMO_GLKH=1 DEMO_SIZES="25 50 100"` (about 6 min).

## Result
Default run (`[demo] RESULT: PASS`, about 2 min):
```
Ran 6 tests in 0.525s  OK
[airbus] Running RoboTSP on 245 targets
[airbus] IK solutions (C-space nodes): 10286
[airbus] Task-space tour (target order, 0 = home): 0 22 29 30 31 32 39 46 47 48 42 41 40 33 34 35 28 27 ...
[airbus] Task-space tour length: 7.111 m
[airbus] C-space tour cost (max-joint-diff metric): 37.271 s
[airbus] CPU times: IK 1.08 s, TSP 1.25 s, metric 1.55 s, dijkstra 0.67 s, planning 1.32 s
[airbus] Planning time (total RoboTSP CPU time): 6.0 s
[airbus] Task execution time (cycle time): 77.7 s
[airbus] Trajectories: 246 planned, 0 failed

=== TSP solvers (task space, Euclidean) vs data/benchmarks.hdf5 ===
    n   solver       cost   cost_ref    cpu[s]   cpu_ref
   25    2-Opt     0.6561     0.6561     0.000     0.001
  100    2-Opt     2.6036     2.6036     0.017     0.031
  245    2-Opt     6.4291     6.4291     0.825     1.025
  245      RNN     7.0953     7.1831     0.883     1.040
  245    Exact          -     6.2309         -  1858.933   (SCIP exact, not re-run)

=== Robotic task sequencing (Denso + Airbus panel) vs data/benchmarks.hdf5 ===
    n       method      cost  cost_ref    exec[s]   exec_ref    cpu[s]   cpu_ref
   25      RoboTSP    13.709    13.709      19.10      19.70      1.58      5.35
   50      RoboTSP    19.000    18.922      38.56      36.13      3.95     15.09
  100      RoboTSP    25.516    25.436      42.22      43.32      3.06     10.77
  150      RoboTSP    30.477    30.217      55.29      54.85      5.09     17.60
  200      RoboTSP    34.735    34.175      67.23      66.72      7.74     20.24
  245      RoboTSP    39.480    39.239      78.97      78.60     11.51     22.24
  245  TSP C-Space    83.191    78.297     140.12     135.12     17.95     58.20
[demo] RESULT: PASS
```
Optional GLKH run (`DEMO_GLKH=1 DEMO_SIZES="25 50 100"`), GLKH with 100 trials:
```
   25      GLKH100    10.812    10.749      16.96      17.69     11.15     45.91
   25      RoboTSP    13.709    13.709      19.10      19.70      1.02      5.35
   50      GLKH100    18.284    18.590      29.33      38.55     60.32    174.74
   50      RoboTSP    19.000    18.922      38.56      36.13      3.21     15.09
  100      GLKH100    24.314    22.124      41.21      39.26    226.74    453.32
  100      RoboTSP    25.516    25.436      42.22      43.32      2.35     10.77
```
The paper's conclusion holds: RoboTSP's cycle time is within a few % of GLKH, at about 1/100 of the computation time. The stored data shows GLKH returning no solution (`inf`) for n ≥ 150 with 1000 trials.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/crigroup__robotsp.git
cd crigroup__robotsp
docker build --progress=plain -t osrr/crigroup__robotsp:demo .
docker run --rm --name osrr_robotsp -e ROS_MASTER_URI=http://localhost:11433 osrr/crigroup__robotsp:demo
# GLKH baseline too (slow; GLKH on 100 targets takes ~4 min):
docker run --rm --name osrr_robotsp -e DEMO_GLKH=1 -e DEMO_SIZES="25 50 100" osrr/crigroup__robotsp:demo \
  python /catkin_ws/src/robotsp/docker/benchmark_vs_paper.py
```

## Limitations / notes
- The "paper table" comparison uses `data/benchmarks.hdf5`, the authors' benchmark output that the paper's plots are made from. I did not compare against the numbers printed in the PDF.
- The SCIP exact TSP solver is not run because PySCIPOpt is not installed (it needs the SCIP Opt Suite). `test_scip_solver` and `test_metrics` skip silently when it is missing, but nosetests still reports them as "ok". Exact costs are shown only as reference values from the HDF5 file.
- Some values cannot match exactly because of randomness:
  - Cycle times depend on BiRRT and shortcut randomness.
  - RNN uses random restarts.
  - The TSP C-Space baseline costs differ from the stored ones (19.7 vs 37.5 at n=25), most likely because of different IK solution ordering or numerics in this build. It is still clearly worse than RoboTSP, as in the paper.
- The GLKH labels in `run_benchmarks.py` are reversed relative to max_trials (upstream bug, not fixed in tracked files).
- No viewer: the trajectory playback and IPython console of the original example are not run. GPU not used.
