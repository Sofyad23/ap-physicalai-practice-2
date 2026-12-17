"""Headless-инференс для Colab: использует функции inference.py без рендера mujoco.viewer.

Запуск из /content/ap-physicalai-1:
    python3 eval_headless.py --checkpoint /content/logs/<exp>/model_<N>.pt --episodes 10
"""
import argparse
import os
import sys

import jax
import torch

sys.path.insert(0, "/content/ap-physicalai-1")
os.chdir("/content/ap-physicalai-1")

from inference import SUCCESS_THRESHOLD, build_runner, rollout_single_episode  # noqa: E402
from config import ENV_NAME  # noqa: E402
from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device  # noqa: E402
from mujoco_playground import registry  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = default_torch_device(args.device)
    print(f"Загрузка чекпоинта: {args.checkpoint}")
    runner = build_runner(args.checkpoint, device)
    policy = runner.get_inference_policy(device=device)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = registry.load(ENV_NAME, config=env_cfg)
    is_dict_obs = isinstance(env.observation_size, dict)

    print(f"Среда:    {ENV_NAME}")
    print(f"Эпизодов: {args.episodes}")
    print()

    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    grasps = 0
    successes = 0
    total_rewards = []
    for ep in range(args.episodes):
        rng = jax.random.PRNGKey(args.seed + ep)
        _, total_reward, grasped, success, final_pos_err = rollout_single_episode(
            env, policy, rng, env_cfg.episode_length, is_dict_obs, jit_reset, jit_step
        )
        grasps += int(grasped)
        successes += int(success)
        total_rewards.append(total_reward)
        grasp_mark = "✔" if grasped else "✘"
        success_mark = "✔" if success else "✘"
        print(
            f"  Эпизод {ep + 1}/{args.episodes}: reward = {total_reward:.2f}, "
            f"захват: {grasp_mark}, успех: {success_mark} "
            f"(расстояние до цели = {final_pos_err:.3f} м, threshold = {SUCCESS_THRESHOLD:.2f} м)"
        )

    n = len(total_rewards)
    mean_reward = sum(total_rewards) / n
    print(f"\nИтого: захватов {grasps}/{n}, success rate = {successes}/{n}, средняя награда {mean_reward:.2f}")


if __name__ == "__main__":
    main()
