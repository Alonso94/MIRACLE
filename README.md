# MIRACLE

**A benchmark for robot imitation from actionless demonstrations under embodiment shift.**

MIRACLE lets you train and evaluate imitation-from-observation methods when the
demonstrations carry no actions and the learner's body differs from the
demonstrator's. It provides:

* MuJoCo tasks adapted from MAGICAL, each with 24 actionless demonstrations and a
  scoring rule shared across target embodiments with different control interfaces;
* mobile robots, robot arms and larger bodies behind one object-centric
  observation and action interface;
* reset distributions with graded jitter, to evaluate the same policy under
  increasing initial-state shift;
* vectorised environments for training one policy per task-embodiment pair or one
  policy shared across tasks, bodies, or both;
* MIRACLE-Real: perception, Franka control, autonomous resets and a 3D-printable
  arena that run the same tasks and scorer on a physical robot.

> This repository accompanies the paper [*MIRACLE: A Benchmark for Robot Imitation from Actionless Demonstrations under Embodiment Shift*](https://arxiv.org/abs/2612.16936)
> ([video](https://youtu.be/QmpJoKhQCB4)). The learning algorithms and the scripts that produce
> the paper's experiments are in the companion repository
> [Alfa-d](https://github.com/Alonso94/Alfa-d), which expects this repository to be checked out next to it.

<div>
<p float='center'>
    <img src="MIRACLE_figures/MIRACLE_logo.gif" alt="MIRACLE logo" width="800" />
</p>
</div>

<div align="center">
  <img src="miracle_images/overview.png" alt="MIRACLE overview" width="900" />
  <br>
  <em>Overview: task-specific actionless demonstrations are shared across target embodiments (A),
  the same policies are evaluated under graded initial-state shift (B), and policies trained in a
  calibrated point-mass simulation are deployed zero-shot on a Franka arm (C).</em>
</div>

## Tasks and embodiments

<div align="center">
  <img src="miracle_images/teaser_task_grid.png" alt="MIRACLE tasks" width="800" />
  <br>
  <em>Available tasks. The paper's benchmark uses MoveToRegion, FixColour and
  MoveToCorner, with MakeLine as a long-horizon condition.</em>
  <br><br>
  <img src="miracle_images/all_robots_grid.png" alt="MIRACLE embodiments" width="800" />
  <br>
  <em>Available embodiments. The paper's benchmark uses <code>discrete</code>, <code>continuous</code> and
  <code>panda</code>; <code>pointmass</code> is the calibrated simulation used for MIRACLE-Real.</em>
</div>

## Installation

Create a virtual environment and install the package inside it:
```bash
pip install uv
uv sync
source .venv/bin/activate
```
or install it into an existing Python (>= 3.10) environment:
```bash
pip install -e .
```

On macOS, use `mjpython` instead of `python` for interactive viewing.
```bash
# When `libpython3.10.dylib` is missing, run:
PYTHON_LIB_DIR=$(python3 -c 'from distutils.sysconfig import get_config_var; print(get_config_var("LIBDIR"))')
ln -s "$PYTHON_LIB_DIR/libpython3.10.dylib" ./.venv/lib/libpython3.10.dylib

# When `libz.1.dylib` is missing, run:
export DYLD_LIBRARY_PATH=/usr/lib:$DYLD_LIBRARY_PATH
```

## Basic Usage

A single environment through the Gymnasium API:
```python
import gymnasium as gym
import miracle  # registers Miracle-v0

env = gym.make('Miracle-v0', tasks=['FixColour'], robot_types=['panda'])
obs, info = env.reset(seed=0)
# obs['observation']: one 30-d state per entity (see below), plus 'task_embedding',
#   'robot_embedding', 'qpos' and 'qvel'
# actions are padded to 30-d; info['robot_action_dim'] is the number this robot uses
# info: task, robot, robot_action_dim, eval_score
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info['eval_score'])   # the task score in [0, 1]
env.close()
```

## Advanced Usage

```python
import miracle

print(miracle.AVAILABLE_TASKS)
# ['MoveToRegion', 'MoveToCorner', 'FixColour', 'FindDupe',
#  'MatchRegions', 'MakeLine', 'ClusterShape', 'ClusterColour']
print(miracle.AVAILABLE_ROBOT_TYPES)
# ['discrete', 'continuous', 'panda', 'xarm7',
#  'ur5e', 'ur10e', 'gen3', 'iiwa14', 'sawyer',
#  'fr3', 'tiago', 'tiago_dual', 'talos', 'g1',
#  'anymal_c', 'spot', 'cassie', 'go2', 'op3',
#  'h1', 'car', 'pointmass', 'realrobot']
print(miracle.ENV_CONFIGS['FixColour']['variants'].keys())
# ['Demo', 'TestJitter', 'TestColour', 'TestShape', 'TestLayout',
#  'TestCountPlus', 'TestDynamics', 'TestAll', 'RealResetJitter']
```

* **Tasks** follow the MAGICAL task families. Each task ships 24 actionless
  demonstrations (`miracle/tasks/demos/`) recorded on the nominal `Demo` layout.
* **Variants** define the reset distribution. `Demo` is the fixed nominal layout;
  `TestJitter` adds bounded per-episode jitter to object positions and
  orientations, and the variant key `jitter_scale` scales those bounds
  (`0` is exactly `Demo`, `1` is the nominal `TestJitter`). `RealResetJitter`
  perturbs every non-goal entity (objects, and the start pose of non-arm robots) by up to 8 mm in
  position and a uniform yaw.
* **Robots**: `discrete` and `continuous` are mobile pushers, the arms and
  larger bodies are built from MuJoCo Menagerie models (`robot_descriptions`),
  and `pointmass` is the calibrated point-mass simulation of the physical Franka
  pusher (see below). `realrobot` is the state container used on hardware.

The vectorized environment batches several sub-environments and builds
demonstration datasets and evaluations:
```python
import miracle

if __name__ == "__main__":   # sub-environments run in worker processes
    env = miracle.MiracleEnv(tasks=['MoveToRegion'], robot_types=['discrete'], num_envs=4)

    # demonstration dataloader: (entity states, task embedding)
    loader = env.create_dataloader(batch_size=32)
    states, task_emb = next(iter(loader))

    # evaluate a policy (None = random actions): {robot: {task: {variant: score}}}
    print(env.evaluate(policy=None, num_evaluations=10, variants=['Demo', 'TestJitter']))
    env.close()
```
Each entity state concatenates position (3), rotation, size (2) and semantic
shape/colour embeddings; the observation is the set of entity states, so the
same policy interface covers every task and body.

## Real-world hardware

<div align="center">
  <img src="miracle_images/miracle_real.jpg" alt="MIRACLE-Real setup" width="900" />
  <br>
  <em>MIRACLE-Real: Franka arm with a 3D-printed push tool, external ZED camera, wrist RealSense,
  ArUco-marked objects and goal regions. Policies trained in the calibrated point-mass simulation
  run zero-shot, and an autonomous reset restores the objects after each episode.</em>
</div>

An open-source, 3D-printable tabletop kit that mirrors the simulated arena lives
under [`real_world/arena_55cm/`](real_world/arena_55cm/). It provides:

* a parametric CAD generator with STL/STEP files (arena frame, objects with
  reset sockets, push pin, camera mounts), printable goal cards, ArUco marker
  sheets and a print pack;
* perception (`miracle/real_world/perception/`) that reconstructs the
  MIRACLE object-centric state from an external camera: the four arena-corner
  tags define the arena frame, and each object marker is back-projected to its
  own height plane;
* Franka control (`miracle/real_world/control/`) through `franky`, hosted in a
  torch-free robot-server process, with the attractor regime that the
  `pointmass` simulation is calibrated to, a wrist-camera hand-eye calibration, flange-down and
  play-surface safety, and an autonomous reset that drags displaced objects back
  through their sockets;
* `RealWorldMiracleEnv`, which writes the measured poses into the MuJoCo scene of
  the same task, so physical and simulated episodes are scored by the same code.

Install the extras and follow the build/run guide:
```bash
uv sync --extra realworld          # or: pip install -e ".[realworld]"
python -m miracle.real_world.tests.run_all   # hardware-free self-tests
```

See [`real_world/arena_55cm/INSTRUCTIONS.md`](real_world/arena_55cm/INSTRUCTIONS.md)
(full walkthrough), [`real_world/arena_55cm/README.md`](real_world/arena_55cm/README.md),
[`miracle/real_world/README.md`](miracle/real_world/README.md) (runtime) and
[`scripts/real_world/README.md`](scripts/real_world/README.md) (calibration and
rig check scripts).

## Citation

```bibtex
@article{younes2026miracle,
  title   = {MIRACLE: A Benchmark for Robot Imitation from Actionless Demonstrations under Embodiment Shift},
  author  = {Younes, Ali and Prasad, Vignesh and Tateo, Davide and Chalvatzaki, Georgia},
  journal = {arXiv preprint arXiv:2612.16936},
  year    = {2026}
}
```
