import networkx as nx
from typing import List, Set, Dict
from subkv.graph import SubKVGraph

class CommunityDetector:
    """
    Identifies 'reasoning episodes' by running community detection 
    on the attention flow graph.
    """
    
    def __init__(self, resolution: float = 1.0):
        self.resolution = resolution
        
    def detect_episodes(self, graph: SubKVGraph) -> List[Set[int]]:
        """
        Runs the Louvain algorithm to partition the graph into communities.
        
        Returns:
            A list of communities, where each community is a set of node IDs.
            Each community represents a coherent reasoning episode.
        """
        if not graph._built:
            raise ValueError("Graph must be built before detecting communities.")
            
        if graph.G.number_of_nodes() == 0:
            return []
            
        # Louvain requires an undirected graph.
        # We create an undirected copy where edge weights are the sum of directed weights.
        undirected_G = graph.G.to_undirected(reciprocal=False)
        
        # Run Louvain community detection
        communities = nx.algorithms.community.louvain_communities(
            undirected_G, 
            weight='weight',
            resolution=self.resolution,
            seed=42 # fixed seed for deterministic behavior in evaluation
        )
        
        return communities
        
    def score_episodes(
        self, 
        graph: SubKVGraph, 
        communities: List[Set[int]]
    ) -> Dict[int, float]:
        """
        Scores each episode (community) based on the total importance 
        of its constituent nodes.
        
        Returns:
            A dictionary mapping community index (0 to N-1) to its aggregate score.
        """
        scores = {}
        for idx, community in enumerate(communities):
            total_score = 0.0
            for node_id in community:
                total_score += graph.nodes[node_id].importance_score
            scores[idx] = total_score
        return scores
