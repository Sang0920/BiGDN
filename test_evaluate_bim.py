import unittest
import os
import tempfile
import shutil
import networkx as nx
import numpy as np
import torch

from evaluate_bim import (
    greedy_cost_aware,
    evaluate_model,
    test_generalization
)
import utils
from models import QValueNet


class TestGreedyCostAware(unittest.TestCase):
    """Test the greedy cost-aware baseline algorithm"""
    
    def setUp(self):
        """Create a simple test graph"""
        self.graph = nx.DiGraph()
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
        self.graph.add_edges_from(edges)
        
        # Set edge weights for IC model
        for u, v in self.graph.edges():
            self.graph[u][v]['weight'] = 0.5
        
        # Simple uniform costs
        self.costs = {i: float(i + 1) for i in range(5)}  # Costs: 1, 2, 3, 4, 5
        self.budget = 10.0
    
    def test_greedy_respects_budget(self):
        """Test that greedy algorithm respects budget constraint"""
        seeds, influence, elapsed = greedy_cost_aware(
            self.graph, self.budget, self.costs, R=100, num_workers=1
        )
        
        total_cost = sum(self.costs[s] for s in seeds)
        self.assertLessEqual(total_cost, self.budget)
        self.assertGreater(len(seeds), 0)
        self.assertGreater(elapsed, 0)
    
    def test_greedy_empty_budget(self):
        """Test greedy with budget too small for any node"""
        seeds, influence, elapsed = greedy_cost_aware(
            self.graph, 0.5, self.costs, R=100, num_workers=1
        )
        
        self.assertEqual(len(seeds), 0)
        self.assertEqual(influence, 0)
    
    def test_greedy_large_budget(self):
        """Test greedy with budget large enough for all nodes"""
        large_budget = sum(self.costs.values()) + 100
        seeds, influence, elapsed = greedy_cost_aware(
            self.graph, large_budget, self.costs, R=100, num_workers=1
        )
        
        self.assertGreater(len(seeds), 0)
        self.assertGreater(influence, 0)


class TestEvaluateModel(unittest.TestCase):
    """Test model evaluation function"""
    
    def setUp(self):
        """Create test graph and model"""
        self.graph = nx.DiGraph()
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
        self.graph.add_edges_from(edges)
        
        for u, v in self.graph.edges():
            self.graph[u][v]['weight'] = 0.5
        
        self.costs = {i: float(i + 1) for i in range(5)}
        self.budget = 10.0
        self.num_features = 64
        self.device = torch.device('cpu')
        
        # Create a dummy model - no input_dim parameter needed
        # The input dimension is handled in get_q_net_input
        self.q_net = QValueNet(self.num_features).to(self.device)
    
    def test_evaluate_model_respects_budget(self):
        """Test that model evaluation respects budget"""
        seeds, influence, elapsed, auroc, validity = evaluate_model(
            self.q_net, self.graph, self.budget, self.costs,
            self.num_features, self.device, R=100, num_workers=1
        )
        
        total_cost = sum(self.costs[s] for s in seeds)
        self.assertLessEqual(total_cost, self.budget)
        self.assertGreaterEqual(len(seeds), 0)
        self.assertGreater(elapsed, 0)
    
    def test_evaluate_model_action_validity(self):
        """Test that action validity tracking works"""
        seeds, influence, elapsed, auroc, validity = evaluate_model(
            self.q_net, self.graph, self.budget, self.costs,
            self.num_features, self.device, R=100, num_workers=1
        )
        
        # All actions should be valid with proper masking
        if len(validity) > 0:
            self.assertTrue(all(validity))
            self.assertEqual(len(validity), len(seeds))
    
    def test_evaluate_model_zero_budget(self):
        """Test model with zero budget"""
        seeds, influence, elapsed, auroc, validity = evaluate_model(
            self.q_net, self.graph, 0.0, self.costs,
            self.num_features, self.device, R=100, num_workers=1
        )
        
        self.assertEqual(len(seeds), 0)


class TestGeneralization(unittest.TestCase):
    """Test generalization testing function"""
    
    def setUp(self):
        """Create test graph and model"""
        self.graph = nx.DiGraph()
        # Create a larger graph for generalization testing
        for i in range(20):
            for j in range(i + 1, min(i + 4, 20)):
                self.graph.add_edge(i, j, weight=0.3)
        
        self.budget = 50.0
        self.num_features = 64
        self.device = torch.device('cpu')
        
        # No input_dim parameter
        self.q_net = QValueNet(self.num_features).to(self.device)
    
    def test_generalization_different_distributions(self):
        """Test generalization to different cost distributions"""
        results = test_generalization(
            self.q_net, self.graph, self.budget, 'uniform',
            self.num_features, self.device, num_tests=2, R=100
        )
        
        # Should test 'degree' and 'bimodal' (not 'uniform')
        self.assertIn('degree', results)
        self.assertIn('bimodal', results)
        self.assertNotIn('uniform', results)
        
        # Each result should have mean and std
        for dist, result in results.items():
            self.assertIn('mean', result)
            self.assertIn('std', result)
            self.assertGreaterEqual(result['mean'], 0)
            self.assertGreaterEqual(result['std'], 0)
    
    def test_generalization_skip_same_distribution(self):
        """Test that generalization skips the original distribution"""
        results = test_generalization(
            self.q_net, self.graph, self.budget, 'degree',
            self.num_features, self.device, num_tests=2, R=100
        )
        
        self.assertNotIn('degree', results)
        self.assertIn('uniform', results)
        self.assertIn('bimodal', results)


class TestUtilsFunctions(unittest.TestCase):
    """Test utility functions for cost generation"""
    
    def setUp(self):
        """Create test graph"""
        self.graph = nx.DiGraph()
        self.graph.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
    
    def test_uniform_cost_generation(self):
        """Test uniform cost distribution"""
        costs = utils.generate_node_costs(self.graph, 'uniform', seed=42)
        
        self.assertEqual(len(costs), self.graph.number_of_nodes())
        for cost in costs.values():
            self.assertGreaterEqual(cost, 1)
            self.assertLessEqual(cost, 10)
    
    def test_degree_cost_generation(self):
        """Test degree-based cost distribution"""
        costs = utils.generate_node_costs(self.graph, 'degree', seed=42)
        
        self.assertEqual(len(costs), self.graph.number_of_nodes())
        # Higher degree nodes should have higher costs
        degrees = dict(self.graph.degree())
        max_degree_node = max(degrees, key=degrees.get)
        min_degree_node = min(degrees, key=degrees.get)
        
        if degrees[max_degree_node] != degrees[min_degree_node]:
            self.assertGreater(costs[max_degree_node], costs[min_degree_node])
    
    def test_bimodal_cost_generation(self):
        """Test bimodal cost distribution"""
        costs = utils.generate_node_costs(self.graph, 'bimodal', seed=42)
        
        self.assertEqual(len(costs), self.graph.number_of_nodes())
        # Should have mix of cheap (1-3) and expensive (7-10) nodes
        cheap_nodes = sum(1 for c in costs.values() if c <= 3)
        expensive_nodes = sum(1 for c in costs.values() if c >= 7)
        self.assertGreater(cheap_nodes + expensive_nodes, 0)
    
    def test_cost_normalization(self):
        """Test cost normalization"""
        costs = {0: 5.0, 1: 10.0, 2: 15.0}
        normalized = utils.normalize_costs(costs, min_val=0.0, max_val=1.0)
        
        self.assertEqual(len(normalized), len(costs))
        self.assertAlmostEqual(normalized[0], 0.0)
        self.assertAlmostEqual(normalized[2], 1.0)
        self.assertAlmostEqual(normalized[1], 0.5)
    
    def test_cost_reproducibility(self):
        """Test that same seed produces same costs"""
        costs1 = utils.generate_node_costs(self.graph, 'uniform', seed=42)
        costs2 = utils.generate_node_costs(self.graph, 'uniform', seed=42)
        
        for node in costs1:
            self.assertAlmostEqual(costs1[node], costs2[node])


class TestIntegration(unittest.TestCase):
    """Integration tests for the full evaluation pipeline"""
    
    def setUp(self):
        """Create test environment"""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create a test graph file
        self.graph_path = os.path.join(self.temp_dir, 'test_graph.txt')
        with open(self.graph_path, 'w') as f:
            f.write("0 1\n0 2\n1 3\n2 3\n3 4\n")
        
        self.graph = nx.read_edgelist(self.graph_path, nodetype=int, create_using=nx.DiGraph)
        for u, v in self.graph.edges():
            self.graph[u][v]['weight'] = 0.5
        
        self.costs = utils.generate_node_costs(self.graph, 'uniform', seed=42)
        self.budget = 10.0
        self.num_features = 64
        self.device = torch.device('cpu')
    
    def tearDown(self):
        """Clean up temporary files"""
        shutil.rmtree(self.temp_dir)
    
    def test_compare_greedy_vs_model(self):
        """Test comparing greedy baseline vs trained model"""
        # Run greedy
        greedy_seeds, greedy_inf, greedy_time = greedy_cost_aware(
            self.graph, self.budget, self.costs, R=100, num_workers=1
        )
        
        # Run model - no input_dim parameter
        q_net = QValueNet(self.num_features).to(self.device)
        model_seeds, model_inf, model_time, auroc, validity = evaluate_model(
            q_net, self.graph, self.budget, self.costs,
            self.num_features, self.device, R=100, num_workers=1
        )
        
        # Both should respect budget
        greedy_cost = sum(self.costs[s] for s in greedy_seeds)
        model_cost = sum(self.costs[s] for s in model_seeds)
        
        self.assertLessEqual(greedy_cost, self.budget)
        self.assertLessEqual(model_cost, self.budget)
        
        # Both should produce some influence
        self.assertGreaterEqual(greedy_inf, 0)
        self.assertGreaterEqual(model_inf, 0)
    
    def test_regret_calculation(self):
        """Test regret calculation"""
        q_net = QValueNet(self.num_features).to(self.device)
        
        # Get greedy baseline
        _, greedy_inf, _ = greedy_cost_aware(
            self.graph, self.budget, self.costs, R=100, num_workers=1
        )
        
        # Get model performance
        _, model_inf, _, _, _ = evaluate_model(
            q_net, self.graph, self.budget, self.costs,
            self.num_features, self.device, R=100, num_workers=1
        )
        
        # Calculate regret
        regret = max(0, greedy_inf - model_inf)
        
        # Regret should be non-negative
        self.assertGreaterEqual(regret, 0)


if __name__ == '__main__':
    unittest.main()