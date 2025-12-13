use crate::types::{edge::MemoryEdge, enums::MemoryState, memory::Memory, node::MemoryNode};
use std::collections::{HashMap, HashSet, VecDeque};

/// Graph Traversal \- BFS/DFS for multi\-hop reasoning.
///
/// Pure graph algorithms for exploring relationships.
/// Rust equivalent: petgraph traversal algorithms.
pub struct GraphTraversal {
    /// Maximum traversal depth
    pub max_depth: i32,
    /// Maximum nodes to return
    pub max_nodes: usize,
}

impl Default for GraphTraversal {
    fn default() -> Self {
        GraphTraversal {
            max_depth: 3,
            max_nodes: 100,
        }
    }
}

impl GraphTraversal {
    /// Initialize traversal.
    ///
    /// Args:
    ///     max_depth: Maximum traversal depth
    ///     max_nodes: Maximum nodes to return
    pub fn new(max_depth: Option<i32>, max_nodes: Option<usize>) -> Self {
        GraphTraversal {
            max_depth: max_depth.unwrap_or(GraphTraversal::default().max_depth),
            max_nodes: max_nodes.unwrap_or(GraphTraversal::default().max_nodes),
        }
    }

    /// Breadth\-first search from starting nodes.
    ///
    /// Args:
    ///     start_ids: Starting node IDs
    ///     memory: Memory to traverse
    ///     max_depth: Maximum depth (default: self.max_depth)
    ///     filter_relation_types: Only follow these relation types
    ///
    /// Returns:
    ///     Dict mapping node_id \-\> distance from start
    pub fn bfs(
        &self,
        start_ids: &Vec<String>,
        memory: &Memory,
        max_depth: Option<i32>,
        filter_relation_types: Option<&HashSet<String>>,
    ) -> HashMap<String, i32> {
        let max_depth: i32 = max_depth.unwrap_or(self.max_depth);
        let mut visited: HashMap<String, i32> = HashMap::new();
        let mut queue: VecDeque<(String, i32)> = VecDeque::new();

        // Initialize with start nodes
        for start_id in start_ids {
            if memory.nodes.contains_key(start_id) {
                visited.insert(start_id.clone(), 0);
                queue.push_back((start_id.clone(), 0));
            }
        }

        while let Some((current_id, depth)) = queue.pop_front() {
            if visited.len() >= self.max_nodes {
                break;
            }

            if depth >= max_depth {
                continue;
            }

            // Get neighbors via edges
            for edge in memory.edges.values() {
                // Skip deleted/archived edges
                if edge.state == MemoryState::DELETED || edge.state == MemoryState::ARCHIVED {
                    continue;
                }

                // Filter by relation type
                if let Some(filter) = filter_relation_types {
                    if !filter.contains(&edge.relation_type) {
                        continue;
                    }
                }

                let mut neighbor_id: Option<String> = None;
                if edge.source_id == current_id {
                    neighbor_id = Some(edge.target_id.clone());
                } else if edge.target_id == current_id {
                    neighbor_id = Some(edge.source_id.clone());
                }

                if let Some(nid) = neighbor_id {
                    if !visited.contains_key(&nid) {
                        if memory.nodes.contains_key(&nid) {
                            visited.insert(nid.clone(), depth + 1);
                            queue.push_back((nid, depth + 1));
                        }
                    }
                }
            }
        }

        visited
    }

    /// Depth\-first search from starting node.
    ///
    /// Args:
    ///     start_id: Starting node ID
    ///     memory: Memory to traverse
    ///     max_depth: Maximum depth
    ///
    /// Returns:
    ///     List of visited node IDs in DFS order
    pub fn dfs(&self, start_id: &String, memory: &Memory, max_depth: Option<i32>) -> Vec<String> {
        let max_depth: i32 = max_depth.unwrap_or(self.max_depth);
        let mut visited: Vec<String> = Vec::new();
        let mut stack: Vec<(String, i32)> = vec![(start_id.clone(), 0)];
        let mut seen: HashSet<String> = HashSet::new();

        while let Some((current_id, depth)) = stack.pop() {
            if visited.len() >= self.max_nodes {
                break;
            }

            if seen.contains(&current_id) {
                continue;
            }

            if !memory.nodes.contains_key(&current_id) {
                continue;
            }

            seen.insert(current_id.clone());
            visited.push(current_id.clone());

            if depth >= max_depth {
                continue;
            }

            // Add neighbors to stack
            let mut neighbors: Vec<(String, i32)> = Vec::new();
            for edge in memory.edges.values() {
                if edge.state == MemoryState::DELETED || edge.state == MemoryState::ARCHIVED {
                    continue;
                }

                let mut neighbor_id: Option<String> = None;
                if edge.source_id == current_id {
                    neighbor_id = Some(edge.target_id.clone());
                } else if edge.target_id == current_id {
                    neighbor_id = Some(edge.source_id.clone());
                }

                if let Some(nid) = neighbor_id {
                    if !seen.contains(&nid) && memory.nodes.contains_key(&nid) {
                        neighbors.push((nid, depth + 1));
                    }
                }
            }

            // Add in reverse order for consistent DFS
            for neighbor in neighbors.into_iter().rev() {
                stack.push(neighbor);
            }
        }

        visited
    }

    /// Get nodes and edges within N hops of starting nodes.
    ///
    /// Args:
    ///     start_ids: Starting node IDs
    ///     memory: Memory to traverse
    ///     hops: Number of hops
    ///
    /// Returns:
    ///     Tuple of (nodes, edges) within range
    pub fn multi_hop(
        &self,
        start_ids: &Vec<String>,
        memory: &Memory,
        hops: i32,
    ) -> (Vec<MemoryNode>, Vec<MemoryEdge>) {
        let visited_distances: HashMap<String, i32> = self.bfs(start_ids, memory, Some(hops), None);

        let mut nodes: Vec<MemoryNode> = Vec::new();
        let mut edges: Vec<MemoryEdge> = Vec::new();
        let mut edge_ids: HashSet<String> = HashSet::new();

        for node_id in visited_distances.keys() {
            if let Some(node) = memory.nodes.get(node_id) {
                nodes.push(node.clone());
            }
        }

        let node_ids: HashSet<String> = visited_distances.keys().cloned().collect();

        for edge in memory.edges.values() {
            if edge.state == MemoryState::DELETED || edge.state == MemoryState::ARCHIVED {
                continue;
            }

            if node_ids.contains(&edge.source_id) && node_ids.contains(&edge.target_id) {
                if !edge_ids.contains(&edge.id) {
                    edges.push(edge.clone());
                    edge_ids.insert(edge.id.clone());
                }
            }
        }

        (nodes, edges)
    }

    /// Find shortest path between two nodes using BFS.
    ///
    /// Args:
    ///     start_id: Starting node ID
    ///     end_id: Target node ID
    ///     memory: Memory to traverse
    ///     max_depth: Maximum search depth
    ///
    /// Returns:
    ///     List of node IDs in path, or None if no path
    pub fn find_path(
        &self,
        start_id: &String,
        end_id: &String,
        memory: &Memory,
        max_depth: Option<i32>,
    ) -> Option<Vec<String>> {
        if start_id.as_str() == end_id {
            return Some(vec![start_id.clone()]);
        }

        let max_depth: i32 = max_depth.unwrap_or(self.max_depth);

        // BFS with parent tracking
        let mut visited: HashMap<String, Option<String>> = HashMap::new();
        visited.insert(start_id.clone(), None);
        let mut queue: VecDeque<(String, i32)> = VecDeque::new();
        queue.push_back((start_id.clone(), 0));

        while let Some((current_id, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            for edge in memory.edges.values() {
                if edge.state == MemoryState::DELETED || edge.state == MemoryState::ARCHIVED {
                    continue;
                }

                let mut neighbor_id: Option<String> = None;
                if edge.source_id == current_id {
                    neighbor_id = Some(edge.target_id.clone());
                } else if edge.target_id == current_id {
                    neighbor_id = Some(edge.source_id.clone());
                }

                if let Some(nid) = neighbor_id {
                    if !visited.contains_key(&nid) && memory.nodes.contains_key(&nid) {
                        visited.insert(nid.clone(), Some(current_id.clone()));

                        if nid.as_str() == end_id {
                            // Reconstruct path
                            let mut path: Vec<String> = vec![end_id.clone()];
                            let mut current: String = end_id.clone();
                            while let Some(parent_opt) = visited.get(&current) {
                                if let Some(parent) = parent_opt {
                                    current = parent.clone();
                                    path.push(current.clone());
                                } else {
                                    break;
                                }
                            }
                            path.reverse();
                            return Some(path);
                        }

                        queue.push_back((nid, depth + 1));
                    }
                }
            }
        }

        None
    }

    /// Get all nodes in the same connected component.
    ///
    /// Args:
    ///     start_id: Starting node ID
    ///     memory: Memory to traverse
    ///
    /// Returns:
    ///     Set of node IDs in the component
    pub fn get_connected_component(&self, start_id: &String, memory: &Memory) -> HashSet<String> {
        // Use BFS with no depth limit
        let start_ids: Vec<String> = vec![start_id.clone()];
        let visited = self.bfs(&start_ids, memory, Some(1000), None);
        visited.keys().cloned().collect()
    }

    /// Extract a subgraph containing only specified nodes.
    ///
    /// Args:
    ///     node_ids: Set of node IDs to include
    ///     memory: Source memory
    ///
    /// Returns:
    ///     Tuple of (nodes dict, edges dict)
    pub fn get_subgraph(
        &self,
        node_ids: &HashSet<String>,
        memory: &Memory,
    ) -> (HashMap<String, MemoryNode>, HashMap<String, MemoryEdge>) {
        let mut nodes: HashMap<String, MemoryNode> = HashMap::new();
        for nid in node_ids {
            if let Some(node) = memory.nodes.get(nid) {
                nodes.insert(nid.clone(), node.clone());
            }
        }

        let mut edges: HashMap<String, MemoryEdge> = HashMap::new();
        for (edge_id, edge) in memory.edges.iter() {
            if node_ids.contains(&edge.source_id) && node_ids.contains(&edge.target_id) {
                if edge.state != MemoryState::DELETED && edge.state != MemoryState::ARCHIVED {
                    edges.insert(edge_id.clone(), edge.clone());
                }
            }
        }

        (nodes, edges)
    }
}
