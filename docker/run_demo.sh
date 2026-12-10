#!/bin/bash
# Headless RoboTSP demo: unit tests + Airbus example + benchmarks vs bundled data
set -u
cd /catkin_ws/src/robotsp
status=0
echo "===== [demo] 1/3 nosetests tests/ ====="
nosetests -v tests/ 2>&1 | tail -25
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1
echo "===== [demo] 2/3 Airbus challenge example (headless, 245 targets) ====="
python /catkin_ws/src/robotsp/docker/airbus_headless.py || status=1
echo "===== [demo] 3/3 Benchmarks vs data/benchmarks.hdf5 ====="
python /catkin_ws/src/robotsp/docker/benchmark_vs_paper.py || status=1
if [ $status -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit $status
