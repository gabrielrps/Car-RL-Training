"""
main.py — Training loop and video-recording entry point.

Usage
─────
  python main.py                       # start / auto-resume training
  python main.py --episodes 2000       # override max episodes
  python main.py --checkpoint path.pth # resume from a specific file
  python main.py --record              # record video of best_model.pth (3 episodes)
  python main.py --record --eps 5      # record 5 video episodes

Auto-resume
───────────
On startup the script checks checkpoints/checkpoint_latest.pth. If found
it restores the full agent state (weights, optimiser, epsilon, step counter)
and continues logging to the same TensorBoard directory.
"""

from __future__ import annotations
import argparse
import os
from collections import deque

import cv2
import numpy as np
import torch
from tqdm import tqdm

import config
from agent import DQNAgent
from checkpoint import (
    LATEST_PATH,
    find_latest_versioned,
    load_checkpoint,
    save_best_model,
    save_checkpoint,
    save_versioned_checkpoint,
)
from logger import TrainingLogger
from utils import make_env


# ─── CLI ──────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Super Mario Bros DQN")
    p.add_argument("--record",     action="store_true",
                   help="Record video of the trained agent and exit")
    p.add_argument("--eps",        type=int,   default=3,
                   help="Number of episodes to record (--record mode)")
    p.add_argument("--episodes",   type=int,   default=None,
                   help="Override config.MAX_EPISODES")
    p.add_argument("--checkpoint", type=str,   default=None,
                   help="Path to a specific checkpoint to resume from")
    p.add_argument("--no-resume",  action="store_true",
                   help="Ignore existing checkpoints and start fresh")
    return p.parse_args()


# ─── Checkpoint helpers ───────────────────────────────────────────────────────
def restore_agent(agent: DQNAgent, path: str) -> tuple[int, list, float]:
    data = load_checkpoint(path, config.DEVICE)
    if data is None:
        return 0, [], float("-inf")
    agent.load_state_dict(data["agent"])
    print(f"[resume] Loaded checkpoint → episode {data['episode']}  |  {path}")
    return data["episode"], data.get("episode_rewards", []), data.get("best_reward", float("-inf"))


# ─── Video recording ──────────────────────────────────────────────────────────
def record_video(agent: DQNAgent, n_episodes: int = 3) -> None:
    os.makedirs(config.VIDEO_DIR, exist_ok=True)
    # render_mode="rgb_array" must be set at creation time for CarRacing
    env = make_env(
        env_name=config.ENV_NAME,
        frame_size=config.FRAME_SIZE,
        frame_stack=config.FRAME_STACK,
        render_mode="rgb_array",
    )
    agent.epsilon = 0.0   # fully greedy for recording

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        frames: list[np.ndarray] = []
        done = truncated = False
        total_reward = 0.0

        while not (done or truncated):
            action = agent.select_action(obs)
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            raw_frame = env.render()
            if raw_frame is not None:
                frames.append(raw_frame)

        print(f"  Episode {ep}: reward = {total_reward:.1f}  frames = {len(frames)}")

        if frames:
            h, w = frames[0].shape[:2]
            out_path = os.path.join(config.VIDEO_DIR, f"episode_{ep:03d}.mp4")
            writer = cv2.VideoWriter(
                out_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                30,
                (w, h),
            )
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            print(f"  Saved → {out_path}")

    env.close()


# ─── Training ─────────────────────────────────────────────────────────────────
def train(args: argparse.Namespace) -> None:
    max_episodes = args.episodes or config.MAX_EPISODES

    env    = make_env(
        env_name=config.ENV_NAME,
        frame_size=config.FRAME_SIZE,
        frame_stack=config.FRAME_STACK,
        skip=config.FRAME_SKIP,
    )
    agent  = DQNAgent(env.observation_space.shape, env.action_space.n, config.DEVICE)
    logger = TrainingLogger(config.LOG_DIR)

    # ── Auto-resume ──────────────────────────────────────────────────────────
    start_episode   = 0
    episode_rewards: list[float] = []
    best_avg_reward = float("-inf")

    if not args.no_resume:
        ckpt_path = (
            args.checkpoint
            or (LATEST_PATH if os.path.isfile(LATEST_PATH) else None)
            or find_latest_versioned(config.CHECKPOINT_DIR)
        )
        if ckpt_path:
            start_episode, episode_rewards, best_avg_reward = restore_agent(agent, ckpt_path)

    # Seed the sliding window with prior history so avg is meaningful on resume
    reward_window: deque[float] = deque(maxlen=100)
    reward_window.extend(episode_rewards[-100:])

    print(f"\n{'─'*50}")
    print(f"  Device  : {config.DEVICE}")
    print(f"  Actions : {env.action_space.n}")
    print(f"  Obs     : {env.observation_space.shape}")
    print(f"  Network : {'Dueling' if config.USE_DUELING else 'DQN'}"
          f" + {'Double' if config.USE_DOUBLE_DQN else 'Standard'} DQN")
    print(f"  Resume  : episode {start_episode}")
    print(f"{'─'*50}\n")

    global_step = agent.steps_done   # restored from checkpoint

    try:
        for episode in tqdm(
            range(start_episode, max_episodes),
            desc="Training", unit="ep", initial=start_episode, total=max_episodes,
        ):
            obs, _ = env.reset()
            ep_reward = 0.0
            ep_losses: list[float] = []
            ep_steps  = 0

            for _ in range(config.MAX_STEPS_PER_EPISODE):
                action = agent.select_action(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                # Mild reward clipping keeps gradients stable without removing signal
                clipped = float(np.clip(reward, -15.0, 15.0))
                agent.store(obs, action, clipped, next_obs, done)
                obs = next_obs

                agent.steps_done += 1
                global_step       = agent.steps_done
                agent.decay_epsilon()

                # ── Gradient update ────────────────────────────────────────
                if agent.steps_done % config.TRAIN_FREQ == 0:
                    loss = agent.train_step()
                    if loss is not None:
                        ep_losses.append(loss)
                        logger.log_step(loss, agent.epsilon, global_step)

                # ── Hard target-net copy ───────────────────────────────────
                if agent.steps_done % config.TARGET_UPDATE_FREQ == 0:
                    agent.update_target()

                ep_reward += reward
                ep_steps  += 1
                if done:
                    break

            # ── End-of-episode bookkeeping ─────────────────────────────────
            episode_rewards.append(ep_reward)
            reward_window.append(ep_reward)
            avg_reward = float(np.mean(reward_window))

            logger.log_episode(episode, ep_reward, ep_steps, avg_reward)

            # ── Best model ────────────────────────────────────────────────
            if len(reward_window) == 100 and avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                save_best_model(
                    config.BEST_MODEL_PATH,
                    agent.online_net.state_dict(),
                    episode,
                    best_avg_reward,
                )
                logger.log_best(best_avg_reward, episode)
                tqdm.write(
                    f"  ★ New best avg-100 reward: {best_avg_reward:.2f}  (ep {episode})"
                )

            # ── Periodic checkpoint ───────────────────────────────────────
            if (episode + 1) % config.CHECKPOINT_FREQ == 0:
                agent_state = agent.state_dict()

                # Fast-resume checkpoint (always overwrite)
                save_checkpoint(
                    LATEST_PATH, episode + 1, agent_state, episode_rewards, best_avg_reward
                )
                # Versioned checkpoint (keeps last KEEP_LAST_N)
                save_versioned_checkpoint(
                    config.CHECKPOINT_DIR, episode + 1, agent_state,
                    episode_rewards, best_avg_reward, config.KEEP_LAST_N,
                )
                # Reward curve
                logger.plot_rewards(episode_rewards)

                avg_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
                tqdm.write(
                    f"  [ep {episode+1:6d}]  reward={ep_reward:7.1f}"
                    f"  avg100={avg_reward:7.2f}"
                    f"  loss={avg_loss:.4f}"
                    f"  ε={agent.epsilon:.4f}"
                    f"  steps={global_step:,}"
                )

    except KeyboardInterrupt:
        print("\nInterrupted — saving checkpoint …")
        save_checkpoint(
            LATEST_PATH, episode, agent.state_dict(), episode_rewards, best_avg_reward
        )

    finally:
        env.close()
        logger.plot_rewards(episode_rewards)
        logger.close()
        print("Training finished. Reward plot → reward_plot.png")


# ─── Entry point ──────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    if args.record:
        env   = make_env(
            env_name=config.ENV_NAME,
            frame_size=config.FRAME_SIZE,
            frame_stack=config.FRAME_STACK,
        )
        agent = DQNAgent(env.observation_space.shape, env.action_space.n, config.DEVICE)
        env.close()

        # Try best_model, then latest checkpoint
        model_path = args.checkpoint or config.BEST_MODEL_PATH
        if os.path.isfile(model_path):
            data = torch.load(model_path, map_location=config.DEVICE, weights_only=False)
            if "online_net" in data:
                agent.online_net.load_state_dict(data["online_net"])
            elif "agent" in data:
                agent.load_state_dict(data["agent"])
            print(f"Loaded model from '{model_path}'")
        else:
            print(f"No model at '{model_path}' — using untrained agent.")

        print(f"Recording {args.eps} episode(s) …")
        record_video(agent, n_episodes=args.eps)
    else:
        train(args)


if __name__ == "__main__":
    main()
