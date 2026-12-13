"""Shared headless setup, copied from scripts/airbus_challenge_example.py and
scripts/run_benchmarks.py (without viewer / IPython / interactive prompts)."""
import numpy as np
import openravepy as orpy
import raveutils as ru


def load_airbus_world():
  env = orpy.Environment()
  world_xml = 'worlds/airbus_challenge.env.xml'
  if not env.Load(world_xml):
    raise IOError('Failed to load: {0}'.format(world_xml))
  orpy.RaveSetDebugLevel(orpy.DebugLevel.Fatal)
  robot = env.GetRobot('robot')
  manip = robot.SetActiveManipulator('drill')
  robot.SetActiveDOFs(manip.GetArmIndices())
  qhome = np.deg2rad([0, -20, 130, 0, 70, 0.])
  with env:
    robot.SetActiveDOFValues(qhome)
  iktype = orpy.IkParameterizationType.Transform6D
  if not ru.kinematics.load_ikfast(robot, iktype):
    raise RuntimeError('Failed to load IKFast {0}'.format(iktype.name))
  ru.kinematics.load_link_stats(robot, xyzdelta=0.01)
  # Same limits as the paper scripts
  robot.SetDOFVelocityLimits([1., 0.7, 0.7, 1., 0.7, 1.57])
  robot.SetDOFAccelerationLimits([5., 4.25, 4.25, 5.25, 6., 8.])
  panel = env.GetKinBody('panel')
  targets = []
  for link in panel.GetLinks():
    if link.GetName().startswith('hole'):
      targets.append(ru.conversions.to_ray(link.GetTransform()))
  return env, robot, qhome, targets
