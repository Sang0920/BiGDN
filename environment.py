import multiprocessing
import random
import statistics
import math

import utils


class GraphEnvironment:
    def __init__(self, graphs, k, gamma=0.99, n_steps=2, method='MC', R=10000, num_workers=8,
                 fairness_type='none', group_attr='group', welfare_alpha=0.5, mm_normalize=True,
                 fairness_threshold=0.0, lambda_lr=0.01, num_groups=2):
        """
        graphs: list of networkx graphs
        k: seed set size
        n_steps: n-step target for returns
        method: reward estimator
        R: Monte Carlo trials
        num_workers: multiprocessing workers
        fairness_type: 'none'|'welfare'|'maximin'|'lagrangian'
        group_attr: node attribute name holding group id
        welfare_alpha: alpha in welfare utility
        mm_normalize: normalize by group size in fairness computation
        fairness_threshold: required min fraction per group for CMDP-style penalty
        lambda_lr: dual ascent step for Lagrangian multipliers
        num_groups: default number of groups when graph has no group attributes
        """
        self.graphs = graphs
        self.k = k
        self.gamma = gamma
        self.n_steps = n_steps
        self.method = method
        self.R = R
        self.num_workers = num_workers
        self.graph = None
        self.state = None
        self.preview_reward = 0
        self.states = []
        self.actions = []
        self.rewards = []
        self.seeds = []
        self.state_records = {}
        self.fairness_type = fairness_type
        self.group_attr = group_attr
        self.welfare_alpha = welfare_alpha
        self.mm_normalize = mm_normalize
        self.fairness_threshold = fairness_threshold
        self.lambda_lr = lambda_lr
        self.num_groups = num_groups
        self.node2group = {}
        self.group_sizes = {}
        self.group_list = []
        self.lambdas = {}
        self.last_group_frac = None
        self.use_cache = self.fairness_type in ('none', 'welfare', 'maximin')

    def reset(self):
        """
        Reset the environment.
        """
        self.graph = random.choice(self.graphs)
        self._build_group_mapping()
        self.seeds = []
        self.state = [0] * self.graph.number_of_nodes()
        self.preview_reward = 0
        self.states = []
        self.actions = []
        self.rewards = []
        self.last_group_frac = None
        return self.state

    def step(self, action):
        """
        Execute one action.
        """
        self.states.append(self.state.copy())
        self.state[action] = 1
        self.seeds.append(action)
        reward = self.compute_reward()

        done = False
        if len(self.seeds) == self.k:
            done = True

        if done:
            self.states.append(self.state.copy())

        self.actions.append(action)
        self.rewards.append(reward)
        return reward, self.state, done

    def compute_reward(self):
        key = str(id(self.graph)) + str(sorted(self.seeds))
        if self.method != 'MC':
            return 0.0

        if self.use_cache and key in self.state_records:
            current_obj = self.state_records[key]
            r = current_obj - self.preview_reward
            self.preview_reward = current_obj
            return r

        if self.fairness_type == 'none':
            with multiprocessing.Pool(self.num_workers) as pool:
                args = [[self.graph, self.seeds, int(self.R / self.num_workers)] for _ in range(self.num_workers)]
                results = pool.starmap(utils.computeMC, args)
            total = statistics.mean(results)
            current_obj = total
            r = current_obj - self.preview_reward
            self.preview_reward = current_obj
            if self.use_cache:
                self.state_records[key] = current_obj
            return r

        with multiprocessing.Pool(self.num_workers) as pool:
            args = [[self.graph, self.seeds, int(self.R / self.num_workers), self.node2group] for _ in range(self.num_workers)]
            res_dicts = pool.starmap(utils.computeMC_fair, args)

        agg = {g: 0.0 for g in self.group_list}
        for d in res_dicts:
            for g, v in d.items():
                agg[g] += v
        for g in agg:
            agg[g] /= len(res_dicts)

        totals = sum(agg.values())
        if self.mm_normalize:
            fracs = {g: (agg[g] / max(1, self.group_sizes[g])) for g in self.group_list}
        else:
            fracs = {g: agg[g] for g in self.group_list}
        self.last_group_frac = fracs

        if self.fairness_type == 'welfare':
            weights = {g: 1.0 / len(self.group_list) for g in self.group_list}
            current_obj = sum(weights[g] * (max(0.0, agg[g]) ** self.welfare_alpha) for g in self.group_list)
        elif self.fairness_type == 'maximin':
            current_obj = min(fracs[g] for g in self.group_list)
        elif self.fairness_type == 'lagrangian':
            penalty = 0.0
            for g in self.group_list:
                vio = max(0.0, self.fairness_threshold - fracs[g])
                lam = self.lambdas.get(g, 0.0)
                penalty += lam * vio
            current_obj = totals - penalty
        else:
            current_obj = totals

        r = current_obj - self.preview_reward
        self.preview_reward = current_obj
        if self.use_cache:
            self.state_records[key] = current_obj
        return r

    def n_step_add_buffer(self, buffer):
        states = self.states
        rewards = self.rewards
        n = self.n_steps
        gamma = self.gamma
        for i in range(len(states) - n):
            done = (i + n) == (len(states) - 1)
            next_state = states[i + n]
            n_reward = sum(rewards[i + j] * (gamma ** j) for j in range(n))
            buffer.add(states[i], self.actions[i], n_reward, next_state, done, self.graph)

    def on_episode_end(self):
        if self.fairness_type != 'lagrangian':
            return
        if self.last_group_frac is None:
            return
        for g in self.group_list:
            if g not in self.lambdas:
                self.lambdas[g] = 0.0
            vio = max(0.0, self.fairness_threshold - self.last_group_frac[g])
            self.lambdas[g] = max(0.0, self.lambdas[g] + self.lambda_lr * vio)

    def _build_group_mapping(self):
        node2group = {}
        sizes = {}
        for n, attrs in self.graph.nodes(data=True):
            gid = attrs.get(self.group_attr, None)
            if gid is None:
                gid = int(n) % self.num_groups
            node2group[n] = gid
            sizes[gid] = sizes.get(gid, 0) + 1
        self.node2group = node2group
        self.group_sizes = sizes
        self.group_list = sorted(list(sizes.keys()))
        for g in self.group_list:
            if g not in self.lambdas:
                self.lambdas[g] = 0.0
