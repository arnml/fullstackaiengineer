import heapq
from math import inf

def dijkstra(n, adj, start):
    """
    Implements Dijkstra's algorithm for finding shortest paths from a source node.
    
    Args:
        n (int): Number of nodes in the graph
        adj (list): Adjacency list where adj[u] contains (neighbor, weight) pairs
        start (int): Starting node index
        
    Returns:
        list: List of shortest distances from start node to all other nodes
    """
    dist = [inf] * n
    dist[start] = 0
    min_heap = [(0, start)] # (distance, node)

    while min_heap:
        current_dist, node = heapq.heappop(min_heap)
        print(f"current_dist:{current_dist}, node:{node}")
        # if current_dist != dist[node]:
        #     continue
        for neighbor, weight in adj[node]:
            # relax edge
            new_distance = dist[node] + weight
            print(f"neighbor:{neighbor}, weight:{weight}, new_distance:{new_distance}")
            if (new_distance < dist[neighbor]):
                dist[neighbor] = new_distance
                print(f"added to heap: ({new_distance},{neighbor})")
                heapq.heappush(min_heap, (new_distance, neighbor))

    return dist

def base_graph():
    """
    Creates the base graph for testing.
    Graph (0-based nodes):
    Edges:
    0 → 1 (4)
    0 → 2 (2)
    2 → 1 (1)
    1 → 3 (5)
    2 → 3 (8)
    """
    n = 4  # nodes 0, 1, 2, 3
    adj = [[] for _ in range(n)]
    
    # Add edges
    adj[0].append((1, 4))
    adj[0].append((2, 2))
    adj[2].append((1, 1))
    adj[1].append((3, 5))
    adj[2].append((3, 8))
    
    return n, adj

if __name__ == '__main__':
    n, adj = base_graph()
    start = 0
    
    print(f"Running Dijkstra from node {start}")
    print(f"Graph has {n} nodes")
    print("\nAdjacency list:")
    for i, neighbors in enumerate(adj):
        print(f"  Node {i}: {neighbors}")
    print("\n" + "="*50)
    
    distances = dijkstra(n, adj, start)
    
    print("="*50)
    print(f"\nShortest distances from node {start}:")
    for i, d in enumerate(distances):
        print(f"  Node {i}: {d}")
