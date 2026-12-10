import argparse
import warnings

import gymnasium as gym
import numpy as np

import miracle
from miracle import ENV_CONFIGS


TASKS = [
    'MoveToRegion',
    'MoveToCorner',
    'FixColour',
    'FindDupe',
    'MatchRegions',
    'MakeLine',
]

REWARD_INFO_KEYS = [
    'eval_score',
    'success',
    'first_success',
    'reward_type',
    'reward_potential',
    'reward_potential_prev',
    'reward_progress',
    'reward_success',
    'reward_step_cost',
    'reward_total',
    'reward_control_alignment',
]


def make_action(env, policy):
    if policy == 'noop':
        return np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
    return env.action_space.sample()


def check_info(info, task, robot, variant):
    missing = [k for k in REWARD_INFO_KEYS if k not in info]
    if missing:
        raise AssertionError(f"{task}/{robot}/{variant} missing info keys: {missing}")
    if info['reward_type'] != 'dense':
        raise AssertionError(f"{task}/{robot}/{variant} bad reward_type: {info['reward_type']}")
    phi = float(info['reward_potential'])
    if not np.isfinite(phi) or not 0.0 <= phi <= 1.0:
        raise AssertionError(f"{task}/{robot}/{variant} bad potential: {phi}")
    reward_total = float(info['reward_total'])
    if not np.isfinite(reward_total):
        raise AssertionError(f"{task}/{robot}/{variant} bad reward_total: {reward_total}")


def rollout(task, robot, variant, policy, args):
    env = gym.make(
        'Miracle-v0',
        tasks=[task],
        robot_types=[robot],
        obs_type='state',
        dense_reward=True,
        physics_steps=args.physics_steps,
        settle_steps=args.settle_steps,
    )
    options = {
        'task_name': task,
        'robot_type': robot,
        'variant_config': ENV_CONFIGS[task]['variants'][variant],
    }
    _, info = env.reset(options=options)
    check_info(info, task, robot, variant)

    rewards = []
    progresses = []
    controls = []
    final_eval = float(info['eval_score'])
    for _ in range(args.steps):
        action = make_action(env, policy)
        _, reward, _, truncated, info = env.step(action)
        check_info(info, task, robot, variant)
        if not np.isfinite(reward):
            raise AssertionError(f"{task}/{robot}/{variant} bad reward: {reward}")
        rewards.append(float(reward))
        progresses.append(float(info['reward_progress']))
        controls.append(float(info['reward_control_alignment']))
        final_eval = float(info['eval_score'])
        if truncated:
            break
    env.close()
    return {
        'return': float(np.sum(rewards)),
        'mean_reward': float(np.mean(rewards)) if rewards else 0.0,
        'mean_progress': float(np.mean(progresses)) if progresses else 0.0,
        'mean_control': float(np.mean(controls)) if controls else 0.0,
        'final_eval': final_eval,
        'success': float(final_eval >= 0.99),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--rollouts', type=int, default=2)
    parser.add_argument('--physics-steps', type=int, default=1)
    parser.add_argument('--settle-steps', type=int, default=1)
    parser.add_argument('--include-arm', action='store_true')
    parser.add_argument('--include-clusters', action='store_true')
    args = parser.parse_args()

    tasks = list(TASKS)
    if args.include_clusters:
        tasks += ['ClusterColour', 'ClusterShape']
    robots = ['discrete', 'continuous']
    if args.include_arm:
        robots.append('panda')
    variants = ['Demo', 'TestJitter']

    for task in tasks:
        for robot in robots:
            for variant in variants:
                if variant not in ENV_CONFIGS[task]['variants']:
                    continue
                results = []
                results.append(rollout(task, robot, variant, 'noop', args))
                for _ in range(args.rollouts):
                    results.append(rollout(task, robot, variant, 'random', args))

                returns = np.asarray([r['return'] for r in results])
                evals = np.asarray([r['final_eval'] for r in results])
                mean_reward = np.mean([r['mean_reward'] for r in results])
                mean_progress = np.mean([r['mean_progress'] for r in results])
                mean_control = np.mean([r['mean_control'] for r in results])
                success_rate = np.mean([r['success'] for r in results])
                if len(results) > 1 and np.std(returns) > 1e-8 and np.std(evals) > 1e-8:
                    corr = float(np.corrcoef(returns, evals)[0, 1])
                    if corr < 0:
                        warnings.warn(
                            f"{task}/{robot}/{variant}: return/eval correlation is negative ({corr:.3f})"
                        )
                else:
                    corr = np.nan
                if results[0]['mean_reward'] > 0.25 and results[0]['final_eval'] < 0.99:
                    warnings.warn(
                        f"{task}/{robot}/{variant}: no-op mean reward is high "
                        f"({results[0]['mean_reward']:.3f})"
                    )

                print(
                    f"{task:14s} {robot:10s} {variant:10s} "
                    f"mean_reward={mean_reward: .3f} "
                    f"mean_progress={mean_progress: .3f} "
                    f"mean_control={mean_control: .3f} "
                    f"final_eval={float(np.mean(evals)): .3f} "
                    f"success_rate={success_rate: .2f} "
                    f"return_eval_corr={corr: .3f}"
                )


if __name__ == '__main__':
    main()
