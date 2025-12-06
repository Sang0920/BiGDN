import argparse
import os
import sys
from datetime import datetime

import networkx as nx
import torch
from tqdm import tqdm

import utils
from agent import StudentAgent
from environment import GraphEnvironment
from models import QValueNet


def explore(env, agent, eps, replay_buffer, num_episodes, train=True, show_bar=True):
    """
    Run episodes and optionally collect replay.
    """
    agent.epsilon = eps

    if train:
        if show_bar:
            bar = tqdm(total=num_episodes, desc=f'Exploring {num_episodes} episodes with epsilon={eps}')

        for _ in range(num_episodes):
            state = env.reset()
            done = False
            episode_return = 0

            while not done:
                action = agent.take_action(state, env)
                reward, next_state, done = env.step(action)
                episode_return += reward
                state = next_state

            env.n_step_add_buffer(replay_buffer)
            env.on_episode_end()

            if show_bar:
                bar.update(1)

        if show_bar:
            bar.close()

    else:
        for _ in range(num_episodes):
            state = env.reset()
            done = False
            episode_return = 0

            while not done:
                action = agent.take_action(state, env)
                reward, next_state, done = env.step(action)
                episode_return += reward
                state = next_state

        return episode_return


def train(agent, num_epochs, train_graphs, env, test_env, replay_buffer, batch_size, folder_path):
    """
    Train loop.
    """
    explore(env, agent, 1, replay_buffer, 1)

    eps_start = 1
    eps_end = 0.05

    tbar = tqdm(total=num_epochs, desc=f'Training with {len(train_graphs)} subgraphs')

    for i in range(num_epochs):
        eps = eps_end + max(0.0, (eps_start - eps_end) * (num_epochs // 2 - i) / (num_epochs // 2))

        if i % 10 == 0:
            torch.save(agent.q_net.state_dict(), f'{folder_path}/q_net_{i // 10}.pth')
            explore(env, agent, eps, replay_buffer, 1, True, False)
            rewards = explore(test_env, agent, 0, None, 1, False, False)
            tbar.write(f'{i}/{num_epochs}: Seed set: {test_env.seeds}, Reward: {rewards}, Replay buffer length: {len(replay_buffer)}', file=sys.stdout)

        states, actions, rewards, next_states, dones, graphs = replay_buffer.sample(batch_size)
        agent.update(states, actions, rewards, next_states, graphs, dones)

        tbar.update(1)


def main(args):
    lr = args.lr
    gamma = args.gamma
    epsilon = 1
    target_update = args.target_update
    buffer_size = args.buffer_size
    batch_size = 16
    num_epochs = args.num_epochs
    k = args.k
    n_steps = args.n_steps
    num_features = args.num_features
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    replay_buffer = utils.ReplayBuffer(buffer_size)

    teacher_q_net = QValueNet(num_features).to(device)
    teacher_q_net.load_state_dict(torch.load('q_net.pth', map_location=device))

    agent = StudentAgent(num_features, gamma, epsilon, lr, device, teacher_q_net, target_update=target_update,
                         n_steps=n_steps)

    now = datetime.now()
    time_str = now.strftime("%Y-%m-%d_%H-%M-%S")
    folder_name = f"{time_str}"
    folder_path = os.path.join(os.getcwd(), 'my_model', folder_name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    g_folder_path = 'train_graphs'
    filenames = os.listdir(g_folder_path)
    train_graphs = []
    test_graphs = []
    for filename in filenames:
        if filename == '.ipynb_checkpoints':
            continue
        file_path = os.path.join(g_folder_path, filename)
        g = nx.read_edgelist(file_path, nodetype=int, create_using=nx.DiGraph)
        for u, v, a in g.edges(data=True):
            a['weight'] = 1 / len(list(g.predecessors(v)))
        if 'graph1.txt' == filename:
            test_graphs.append(g)
        train_graphs.append(g)

    env = GraphEnvironment(
        train_graphs, k, gamma, n_steps, R=args.R, num_workers=1,
        fairness_type=args.fairness_type, group_attr=args.group_attr, welfare_alpha=args.welfare_alpha,
        mm_normalize=not args.no_mm_normalize, fairness_threshold=args.fairness_threshold,
        lambda_lr=args.lambda_lr, num_groups=args.num_groups
    )
    test_env = GraphEnvironment(
        test_graphs, k, gamma, n_steps, R=args.R, num_workers=1,
        fairness_type=args.fairness_type, group_attr=args.group_attr, welfare_alpha=args.welfare_alpha,
        mm_normalize=not args.no_mm_normalize, fairness_threshold=args.fairness_threshold,
        lambda_lr=args.lambda_lr, num_groups=args.num_groups
    )

    train(agent, num_epochs, train_graphs, env, test_env, replay_buffer, batch_size, folder_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parameters required for student model training")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--n_steps", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target_update", type=int, default=100)
    parser.add_argument("--buffer_size", type=int, default=50000)
    parser.add_argument("--num_features", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=20000)
    parser.add_argument("--R", type=int, default=10000)
    parser.add_argument("--fairness_type", type=str, default="none", choices=["none", "welfare", "maximin", "lagrangian"])
    parser.add_argument("--group_attr", type=str, default="group")
    parser.add_argument("--welfare_alpha", type=float, default=0.5)
    parser.add_argument("--no_mm_normalize", action="store_true")
    parser.add_argument("--fairness_threshold", type=float, default=0.0)
    parser.add_argument("--lambda_lr", type=float, default=0.01)
    parser.add_argument("--num_groups", type=int, default=2)
    args = parser.parse_args()
    main(args)
