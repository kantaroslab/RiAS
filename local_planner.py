import networkx as nx
import numpy as np
import math
from scipy.spatial import KDTree
from model_training.inter_agent_model import InterAgentNet
from model_training.collision_model import CollisionNet
import torch

class LocalOptimalPlanner:
    def __init__(self, idx, system, bounds, obstacles, coll_model, inter_model):
        self.id = idx
        self.system = system
        self.bounds = bounds
        self.obstacles = obstacles
        interckpt = inter_model
        self.inter_model = InterAgentNet()
        self.inter_model.load_state_dict(torch.load(interckpt))
        self.inter_model.eval()
        collckpt = coll_model
        self.coll_model = CollisionNet()
        self.coll_model.load_state_dict(torch.load(collckpt))
        self.coll_model.eval()

    def check_bounds(self, x):
        if self.bounds[0] <= x[0] <= self.bounds[2] and self.bounds[1] <= x[1] <= self.bounds[3]:
            return True
        return False
    
    def in_obstacle(self, x):
    
        obstacles = np.array(self.obstacles)  # (N_obs, 4)
        
        inside_x = (x[0] >= obstacles[:, 0] - obstacles[:, 2]) & (x[0] <= obstacles[:, 0] + obstacles[:, 2])
        inside_y = (x[1] >= obstacles[:, 1] - obstacles[:, 3]) & (x[1] <= obstacles[:, 1] + obstacles[:, 3])
        in_obs = np.any(inside_x & inside_y)
        return in_obs
    
    def both_on_one_side(self, x, x_prev):
        for obstacle in self.obstacles:
            cx, cy, width, breadth = obstacle

            left = cx - width
            right = cx + width
            bottom = cy - breadth
            top = cy + breadth

            x1, y1 = x[0], x[1]
            x2, y2 = x_prev[0], x_prev[1]

            if not((x1 <= left and x2 <= left) or
                   (x1 >= right and x2 >= right) or
                   (y1 <= bottom and y2 <= bottom) or
                   (y1 >= top and y2 >= top)):
                return False
        return True
    
    def compute_alpha_nn(self, x):
        mean = np.array(x[0])[:2]
        cov = np.array(x[1])[:2, :2]

        alpha = 0
        for obstacle in self.obstacles:
            obs_center = np.array([obstacle[0], obstacle[1]])
            obs_width, obs_height = obstacle[2], obstacle[3]

            features = np.concatenate([mean, cov.flatten(), obs_center, [obs_width, obs_height]]).astype(np.float32)
            features_tensor = torch.tensor(features).unsqueeze(0)
            with torch.no_grad():
                alpha += self.coll_model(features_tensor).item()
        
        return alpha
    
    def compute_beta_nn(self, x, adj_x):
        beta = 0
        mean_1 = np.array(x[0])[:2]
        cov_1 = np.array(x[1])[:2, :2]

        for pt in adj_x:
            mean_neighbor = np.array(pt[0])[:2]
            cov_neighbor = np.array(pt[1])[:2, :2]

            features = np.concatenate([mean_1, mean_neighbor, cov_1.flatten(), cov_neighbor.flatten()]).astype(np.float32)
            features_tensor = torch.tensor(features).unsqueeze(0)

            with torch.no_grad():
                beta += self.inter_model(features_tensor).item()
        return beta

    def compute_risk(self, x_path, cov_path, adj_x):
        delta = 0
        if x_path.shape[1] == 1:
            x_check = (tuple(x_path[:, 0]), tuple(map(tuple, cov_path[:, :, 0])))
            alpha_nn = self.compute_alpha_nn(x_check)
            if adj_x is None:
                return alpha_nn
            else:
                adjacent_x = []
                for pt in adj_x:
                    pos = np.array(pt[0])
                    cov = np.array(pt[1])
                    x_add = (tuple(pos[:, 0]), tuple(map(tuple, cov[:, :, 0])))
                    adjacent_x.append(x_add)
                
                beta_nn = self.compute_beta_nn(x_check, adjacent_x)
                delta = alpha_nn + beta_nn
                return delta
        
        else:
            for i in range(1, x_path.shape[1]):
                x_check = (tuple(x_path[:, i]), tuple(map(tuple, cov_path[:, :, i])))
                alpha_nn = self.compute_alpha_nn(x_check)
                if adj_x is None:
                    delta += alpha_nn
                else:
                    adjacent_x = []
                    for pt in adj_x:
                        pos = np.array(pt[0])
                        cov = np.array(pt[1])
                        x_add = (tuple(pos[:, i]), tuple(map(tuple, cov[:, :, i])))
                        adjacent_x.append(x_add)

                    beta_nn = self.compute_beta_nn(x_check, adjacent_x)
                    delta_point = alpha_nn + beta_nn
                    delta += delta_point
            return delta

    def compute_obj(self, x, delta, x_prev):
        dist = np.linalg.norm(np.array(x[0:2, -1])-np.array(x_prev[0:2, -1]))
        return 1 + 100 * delta

    # Find the path with the minimum overall minimum objective
    def find_min_obj_path(self, tree, start, end):
        memo = {}

        def dfs(node):
            if node == end:
                return node[6], [node], node[5]
            
            if node in memo:
                return memo[node]
            
            min_cost = float('inf')
            min_risk = float('inf')
            min_path = []

            for neighbor in tree.neighbors(node):
                if neighbor[-1] > node[-1]:
                    cost, path, risk = dfs(neighbor)
                    total_cost = node[6] + cost
                    total_risk = node[5] + risk
                    if total_cost < min_cost:
                        min_risk = total_risk
                        min_cost = total_cost
                        min_path = [node] + path

            memo[node] = (min_cost, min_path, min_risk)
            return memo[node]
        
        return dfs(start)

    def init_path(self):
        tree = nx.Graph()
        init_path = np.zeros((len(self.system.x_init), 1))
        init_cov_path = np.zeros((len(self.system.x_init), len(self.system.x_init), 1))
        init_path[:,-1] = self.system.x_init
        init_cov_path[:, :, -1] = self.system.cov_init
        init_delta = self.compute_risk(init_path, init_cov_path, adj_x=None)
        x_tuple = tuple(tuple(v) for v in init_path)
        cov_tuple = tuple(tuple(tuple(v) for v in row) for row in init_cov_path)
        u_path = np.zeros((self.system.B.shape[1], 1))
        target_path = np.zeros((self.system.A.shape[0], 1))
        K_path = np.zeros((self.system.B.shape[1], self.system.A.shape[0], 1))

        start_node = (x_tuple, cov_tuple, tuple(tuple(v) for v in u_path), tuple(tuple(v) for v in target_path), tuple(tuple(tuple(v) for v in row) for row in K_path), init_delta, init_delta, 0)
        tree.add_node(start_node)
        tree_goal = None

        # RRT* algorithm starts here
        while True:
            # Biased sampling
            p = 0.0
            num = np.random.uniform(0, 1)
            if num<p:
                x_rand = self.system.x_end
            else:
                x_rand = np.random.uniform([self.bounds[0], self.bounds[1], 0, 0], [self.bounds[2], self.bounds[3], 1.0, 1.0], size=(4,))
            positions = np.array([np.array(node[0])[:2, -1] for node in tree.nodes])
            tree_kd = KDTree(positions)
            nearest_idx = tree_kd.query(x_rand[:2])[1]
            x_nearest_node = list(tree.nodes)[nearest_idx]
            
            # Now compute x_new
            x_path, cov_path, u_path, target_path, K_path = self.system.plan(np.array(x_nearest_node[0])[:, -1], np.array(x_nearest_node[1])[:, :, -1], x_rand, T=10)

            if self.in_obstacle(x_path[:, -1]) or not self.check_bounds(x_path[:, -1]) or not self.both_on_one_side(x_path[:, -1], np.array(x_nearest_node[0])[:, -1]):
                continue
            delta_point = self.compute_risk(x_path, cov_path, adj_x=None)     # Set adj_X = None for initial paths
            obj_point = self.compute_obj(x_path, delta_point, np.array(x_nearest_node[0]))

            gamma = 2
            n_tree = len(list(tree.nodes))
            r = min(1.98, gamma*(math.log(n_tree)/n_tree)**(1/3))

            min_point_obj = obj_point + x_nearest_node[6]
            parent_idxs = tree_kd.query_ball_point(x_path[:2, -1], r)
            best_x = None
            best_cov = None
            best_u = None
            best_delta = 0
            best_target = None
            best_K = None

            for idx in parent_idxs:
                parent = list(tree.nodes)[idx]
                x_check_path, cov_check_path, u_check_path, target_check_path, K_check_path = self.system.plan(np.array(parent[0])[:, -1], np.array(parent[1])[:, :, -1], x_path[:, -1], T=10)
                if self.in_obstacle(x_check_path[:, -1]) or not self.check_bounds(x_check_path[:, -1]) or not self.both_on_one_side(x_check_path[:, -1], np.array(parent[0])[:, -1]):
                    continue
                delta_candidate = self.compute_risk(x_check_path, cov_check_path, adj_x=None)
                obj_candidate = self.compute_obj(x_check_path, delta_candidate, np.array(parent[0]))
                if min_point_obj > obj_candidate + parent[6]:
                    min_point_obj = obj_candidate + parent[6]
                    x_nearest_node = parent
                    best_x = x_check_path
                    best_cov = cov_check_path
                    best_delta = delta_candidate
                    best_u = u_check_path
                    best_target = target_check_path
                    best_K = K_check_path

            if best_x is None:
                x_new_node = (tuple(tuple(v) for v in x_path), tuple(tuple(tuple(v) for v in row) for row in cov_path), tuple(tuple(v) for v in u_path), tuple(tuple(v) for v in target_path), tuple(tuple(tuple(v) for v in row) for row in K_path), delta_point, obj_point+x_nearest_node[6], x_nearest_node[-1]+1)

            else:
                x_new_node = (tuple(tuple(v) for v in best_x), tuple(tuple(tuple(v) for v in row) for row in best_cov), tuple(tuple(v) for v in best_u), tuple(tuple(v) for v in best_target), tuple(tuple(tuple(v) for v in row) for row in best_K), best_delta, min_point_obj, x_nearest_node[-1]+1)
            
            tree.add_node(x_new_node)
            tree.add_edge(x_nearest_node, x_new_node)
            
            x_new_pos = np.array(x_new_node[0])
            if np.linalg.norm(np.array(x_new_pos[0:2, -1])-np.array(self.system.x_end[0:2])) < 0.5:
                tree_goal = x_new_node
                break

            # Rewiring
            p_rewire = 0.2
            rand_rewire = np.random.uniform(0, 1)
            if rand_rewire < p_rewire:
                goal_flag = False
                for idx in parent_idxs:
                    successor = list(tree.nodes)[idx]
                    if successor is x_nearest_node:
                        continue
                    x_successor_path, cov_successor_path, u_successor_path, target_successor_path, K_successor_path = self.system.plan(np.array(x_new_node[0])[:, -1], np.array(x_new_node[1])[:, :, -1], np.array(successor[0])[:, -1], T=10)
                    if self.in_obstacle(x_successor_path[:, -1]) or not self.check_bounds(x_successor_path[:, -1]) or not self.both_on_one_side(x_successor_path[:, -1], np.array(x_new_node[0])[:, -1]):
                        continue
                    delta_successor = self.compute_risk(x_successor_path, cov_successor_path, adj_x=None)
                    obj_successor = self.compute_obj(x_successor_path, delta_successor, np.array(x_new_node[0]))
                    remove_edges = [edge for edge in tree.edges if edge[1] == successor]
                    if obj_successor + x_new_node[6] < successor[6] and len(remove_edges) > 0 and np.linalg.norm(np.array(successor[0])[:, -1] - x_successor_path[:, -1]) == 0:
                        for edge in remove_edges:
                            tree.remove_edge(edge[0], edge[1])
                        x_add_tuple = tuple(tuple(v) for v in x_successor_path)
                        cov_add_tuple = tuple(tuple(tuple(v) for v in row) for row in cov_successor_path)
                        x_add_node = (x_add_tuple, cov_add_tuple, tuple(tuple(v) for v in u_successor_path), tuple(tuple(v) for v in target_successor_path), tuple(tuple(tuple(v) for v in row) for row in K_successor_path), delta_successor, obj_successor + x_new_node[6], x_new_node[-1]+1)
                        tree.add_node(x_add_node)
                        tree.add_edge(x_new_node, x_add_node)

                        if np.linalg.norm(x_successor_path[:2, -1] - self.system.x_end[:2]) < 0.25:
                            tree_goal = x_add_node
                            goal_flag=True
                            break

                if goal_flag:
                    break

        _, path, risk = self.find_min_obj_path(tree, start_node, tree_goal)
        return tree, path, risk
    
    def recompute_delta(self, paths):
        risk = 0
        for i in range(1, len(paths[self.id])):
            point = paths[self.id][i]
            point_prev = paths[self.id][i-1]
            x = np.array(point[0])
            cov = np.array(point[1])
            x_prev = np.array(point_prev[0])
            adj_x = [pt for i, path in enumerate(paths) if i != self.id for pt in path if pt[-1] == point[-1]]
            delta_point = self.compute_risk(x, cov, adj_x)
            obj_point = self.compute_obj(x, delta_point, x_prev)
            point = (point[0], point[1], point[2], point[3], point[4], delta_point, obj_point, point[-1])
            risk += delta_point
            paths[self.id][i] = point
            
        return paths[self.id], risk

    def build_tree(self, paths, agents):
        tree = nx.Graph()
        init_path = np.zeros((len(self.system.x_init), 1))
        init_cov_path = np.zeros((len(self.system.x_init), len(self.system.x_init), 1))
        init_path[:,-1] = self.system.x_init
        init_cov_path[:, :, -1] = self.system.cov_init
        init_u = np.zeros((self.system.B.shape[1], 1))
        adj_x = []
        for i in range(len(paths)):
            if i == self.id:
                continue
            path = paths[i]
            for point in path:
                if point[-1] == 0:
                    adj_x.append(point)
        init_delta = self.compute_risk(init_path, init_cov_path, adj_x)
        x_tuple = tuple(tuple(v) for v in init_path)
        cov_tuple = tuple(tuple(tuple(v) for v in row) for row in init_cov_path)
        target_path = np.zeros((self.system.A.shape[0], 1))
        K_path = np.zeros((self.system.B.shape[1], self.system.A.shape[0], 1))

        start_node = (x_tuple, cov_tuple, tuple(tuple(v) for v in init_u), tuple(tuple(v) for v in target_path), tuple(tuple(tuple(v) for v in row) for row in K_path), init_delta, init_delta, 0)
        tree.add_node(start_node)
        tree_goal = None

        while True:
            # Biased sampling
            p = 0.0
            num = np.random.uniform(0, 1)
            if num<p:
                x_rand = self.system.x_end
            else:
                x_rand = np.random.uniform([self.bounds[0], self.bounds[1], 0, 0], [self.bounds[2], self.bounds[3], 1.0, 1.0], size=(4,))
            positions = np.array([np.array(node[0])[:2, -1] for node in tree.nodes])
            tree_kd = KDTree(positions)
            nearest_idx = tree_kd.query(x_rand[:2])[1]
            x_nearest_node = list(tree.nodes)[nearest_idx]

            x_path, cov_path, u_path, target_path, K_path = self.system.plan(np.array(x_nearest_node[0])[:, -1], np.array(x_nearest_node[1])[:, :, -1], x_rand, T=10)
            if self.in_obstacle(x_path[:, -1]) or not self.check_bounds(x_path[:, -1]) or not self.both_on_one_side(x_path[:, -1], np.array(x_nearest_node[0])[:, -1]):
                continue
            adj_x = []
            for i in range(len(paths)):
                if i == self.id:
                    continue
                path = paths[i]
                for point in path:
                    if point[-1] == x_nearest_node[-1] + 1:
                        adj_x.append(point)
            delta_point = self.compute_risk(x_path, cov_path, adj_x)
            obj_point = self.compute_obj(x_path, delta_point, np.array(x_nearest_node[0]))
            gamma = 2
            r = min(1.98, gamma*(math.log(len(list(tree.nodes)))/len(list(tree.nodes)))**(1/3))

            min_point_obj = obj_point + x_nearest_node[6]
            parent_idxs = tree_kd.query_ball_point(x_path[:2, -1], r)
            best_x = None
            best_cov = None
            best_delta = 0
            best_u = None
            best_target = None
            best_K = None

            for idx in parent_idxs:
                parent = list(tree.nodes)[idx]
                x_check_path, cov_check_path, u_check_path, target_check_path, K_check_path = self.system.plan(np.array(parent[0])[:, -1], np.array(parent[1])[:, :, -1], x_path[:, -1], T=10)
                if self.in_obstacle(x_check_path[:, -1]) or not self.check_bounds(x_check_path[:, -1]) or not self.both_on_one_side(x_check_path[:, -1], np.array(parent[0])[:, -1]):
                    continue
                adj_x = []
                for i in range(len(paths)):
                    if i == self.id:
                        continue
                    path = paths[i]
                    for point in path:
                        if point[-1] == parent[-1] + 1:
                            adj_x.append(point)
                    if len(path) <= parent[-1] + 1:
                        adj_x.append(path[-1])
                delta_candidate = self.compute_risk(x_check_path, cov_check_path, adj_x)
                obj_candidate = self.compute_obj(x_check_path, delta_candidate, np.array(parent[0]))
                if min_point_obj > obj_candidate + parent[6]:
                    min_point_obj = obj_candidate + parent[6]
                    x_nearest_node = parent
                    best_x = x_check_path
                    best_cov = cov_check_path
                    best_delta = delta_candidate
                    best_u = u_check_path
                    best_target = target_check_path
                    best_K = K_check_path

            if best_x is None:
                x_new_node = (tuple(tuple(v) for v in x_path), tuple(tuple(tuple(v) for v in row) for row in cov_path), tuple(tuple(v) for v in u_path), tuple(tuple(v) for v in target_path), tuple(tuple(tuple(v) for v in row) for row in K_path), delta_point, obj_point+x_nearest_node[6], x_nearest_node[-1]+1)
            else:
                x_new_node = (tuple(tuple(v) for v in best_x), tuple(tuple(tuple(v) for v in row) for row in best_cov), tuple(tuple(v) for v in best_u), tuple(tuple(v) for v in best_target), tuple(tuple(tuple(v) for v in row) for row in best_K), best_delta, min_point_obj, x_nearest_node[-1]+1)
            
            tree.add_node(x_new_node)
            tree.add_edge(x_nearest_node, x_new_node)
            x_new_pos = np.array(x_new_node[0])
            if np.linalg.norm(np.array(x_new_pos[:2, -1]) - np.array(self.system.x_end[:2])) < 0.5:
                tree_goal = x_new_node
                break

            # Rewiring
            p_rewire = 0.2
            rand_rewire = np.random.uniform(0, 1)
            if rand_rewire < p_rewire:
                goal_flag = False
                for idx in parent_idxs:
                    successor = list(tree.nodes)[idx]
                    if successor is x_nearest_node:
                        # print(f"Skipping the parent...")
                        continue
                    x_successor_path, cov_successor_path, u_successor_path, target_successor_path, K_successor_path = self.system.plan(np.array(x_new_node[0])[:, -1], np.array(x_new_node[1])[:, :, -1], np.array(successor[0])[:, -1], T=10)

                    if self.in_obstacle(x_successor_path[:, -1]) or not self.check_bounds(x_successor_path[:, -1]) or not self.both_on_one_side(x_successor_path[:, -1], np.array(x_new_node[0])[:, -1]):
                        continue
                    adj_x = []
                    for i in range(len(paths)):
                        if i == self.id:
                            continue
                        path = paths[i]
                        for point in path:
                            if point[-1] == x_new_node[-1]+1:
                                adj_x.append(point)
                        if len(path) <= parent[-1] + 1:
                            adj_x.append(path[-1])
                    delta_successor = self.compute_risk(x_successor_path, cov_successor_path, adj_x)
                    obj_successor = self.compute_obj(x_successor_path, delta_successor, np.array(x_new_node[0]))
                    remove_edges = [edge for edge in tree.edges if edge[1] == successor]

                    if obj_successor + x_new_node[6] < successor[6] and len(remove_edges) > 0 and np.linalg.norm(np.array(successor[0])[:, -1] - x_successor_path[:, -1]) == 0:
                        for edge in remove_edges:
                            tree.remove_edge(edge[0], edge[1])
                        x_add_tuple = tuple(tuple(v) for v in x_successor_path)
                        cov_add_tuple = tuple(tuple(tuple(v) for v in row) for row in cov_successor_path)
                        x_add_node = (x_add_tuple, cov_add_tuple, tuple(tuple(v) for v in u_successor_path), tuple(tuple(v) for v in target_successor_path), tuple(tuple(tuple(v) for v in row) for row in K_successor_path), delta_successor, obj_successor+x_new_node[6], x_new_node[-1]+1)
                        tree.add_node(x_add_node)
                        tree.add_edge(x_new_node, x_add_node)

                        if np.linalg.norm(x_successor_path[:2, -1] - self.system.x_end[:2]) < 0.25:
                            tree_goal = x_add_node
                            goal_flag = True
                            break
                    
                if goal_flag:
                    break

        _, path, _ = self.find_min_obj_path(tree, start_node, tree_goal)
        # Recompute risk and set of paths
        paths_recompute = []
        risk_recompte = []
        for i in range(len(paths)):
            if i == self.id:
                paths_recompute.append(path)
            else:
                paths_recompute.append(paths[i])
        paths_add = []
        for i in range(len(paths)):
            if i == self.id:
                path_agent, risk_agent = self.recompute_delta(paths_recompute)
                paths_add.append(path_agent)
                risk_recompte.append(risk_agent)
            else:
                path_agent, risk_agent = agents[i].recompute_delta(paths_recompute)
                paths_add.append(path_agent)
                risk_recompte.append(risk_agent)
        
        return tree, paths_add, risk_recompte