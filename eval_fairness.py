import argparse
import json
import networkx as nx
import torch
import models
from agent import get_q_net_input
import utils

def read_graph(path):
    g = nx.read_edgelist(path, create_using=nx.DiGraph, nodetype=int)
    for u, v, a in g.edges(data=True):
        indeg = g.in_degree(v)
        a['weight'] = 1.0 / indeg if indeg > 0 else 0.0
    return g

def build_node2group(g, num_groups, group_attr):
    node2group = {}
    have_attr = any(group_attr in d for _, d in g.nodes(data=True))
    if have_attr:
        for n, d in g.nodes(data=True):
            node2group[n] = d.get(group_attr, 0)
    else:
        for i, n in enumerate(sorted(g.nodes())):
            node2group[n] = i % num_groups
    return node2group

@torch.no_grad()
def select_seeds(q_net, g, k, device):
    data = get_q_net_input([g], 64, device)
    states = torch.zeros(g.number_of_nodes(), dtype=torch.float, device=device)
    seeds = []
    for _ in range(k):
        q = q_net(data.x, data.edge_index, data.edge_weight, data.batch, states)
        while True:
            s = q.argmax().item()
            if s not in seeds:
                seeds.append(s)
                break
            q[s] = -1e6
        states[s] = 1.0
    return seeds

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--R', type=int, default=10000)
    p.add_argument('--test_graph_path', required=True)
    p.add_argument('--num_groups', type=int, default=2)
    p.add_argument('--group_attr', type=str, default='group')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    g = read_graph(args.test_graph_path)
    node2group = build_node2group(g, args.num_groups, args.group_attr)

    q_net = models.QValueNet(64).to(device)
    q_net.load_state_dict(torch.load(args.model, map_location=device))
    q_net.eval()

    seeds = select_seeds(q_net, g, args.k, device)

    num_workers = 1
    res = utils.computeMC_fair(g, seeds, args.R, node2group)
    total = sum(res.values())
    group_sizes = {}
    for n in g.nodes():
        group_sizes[node2group[n]] = group_sizes.get(node2group[n], 0) + 1
    fracs = {gk: (res[gk] / group_sizes[gk]) for gk in res}
    out = {
        'model': args.model,
        'k': args.k,
        'seeds': seeds,
        'total_spread': total,
        'group_spread': res,
        'group_sizes': group_sizes,
        'group_fractions': fracs,
        'min_fraction': min(fracs.values())
    }
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
