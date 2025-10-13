import networkx as nx

# Read the graph from the edgelist and convert node labels to integers starting from 0
g = nx.read_edgelist('test_data/Wiki-2.txt', nodetype=int, create_using=nx.Graph)
g = nx.convert_node_labels_to_integers(g, first_label=0)

# Print graph information
print(f"Graph with {g.number_of_nodes()} nodes and {g.number_of_edges()} edges")

# Convert the graph to a directed graph
g = g.to_directed()
print(f"DiGraph with {g.number_of_nodes()} nodes and {g.number_of_edges()} edges")

# Write all edges of the directed graph to a file
with open('test_graphs/Wiki-2_directed', 'w') as f:
    for u, v in g.edges():
        f.write(f'{u} {v}\n')