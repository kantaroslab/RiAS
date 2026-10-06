"""Local planner that generates a path for each robot.
It moves the robot to the goal while the robot state means
avoid the obstacles and reach the goal region. We try to compute the path with
the lowest overall risk possible.
"""

import math

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

import risk_models

class _AdjList(list):
    """ A neighbor list that carries its column-stacked arrays"""

def _stack_adj(adj, cols, width):
    stacked = getattr(adj, 'stacked', None)
    if stacked is not None and stacked[0] == width:
        return stacked[1], stacked[2]
    k = len(cols)
    npos = np.stack([p[:, cols].T for p, _ in adj])
    ncov = np.stack([c[:, :, cols].transpose(2, 0, 1).reshape(k, 4) for _, c in adj])
    if isinstance(adj, _AdjList):
        adj.stacked = (width, npos, ncov)
    return npos, ncov

def _as_tuple2(a):
    return tuple(map(tuple, a.tolist()))

def _as_tuple3(a):
    return tuple(tuple(map(tuple, row)) for row in a.tolist())

def _length(x_path):
    d = np.diff(x_path[:2], axis=1)
    return float(np.sqrt((d * d).sum(axis=0)).sum())

def _node_arrays(point, cache):
    xs, cs = point[0], point[1]
    hit = cache.get(id(xs))
    if hit is not None and hit[0] is xs and hit[1] is cs:
        return hit[2], hit[3]
    pos2 = np.array(xs)[:2]
    cov22 = np.array(cs)[:2, :2]
    cache[id(xs)] = (xs, cs, pos2, cov22)
    return pos2, cov22

_PARKED_WIDTH = 11

def _parked_arrays(point, cache):
    xs = point[0]
    key = ('parked', id(xs))
    hit = cache.get(key)
    if hit is not None and hit[0] is xs:
        return hit[1], hit[2]
    pos2, cov22 = _node_arrays(point, cache)
    pos = np.repeat(pos2[:, -1:], _PARKED_WIDTH, axis=1)
    cov = np.repeat(cov22[:, :, -1:], _PARKED_WIDTH, axis=2)
    cache[key] = (xs, pos, cov)
    return pos, cov

def _others_at(paths, own_id, depth, cache):
    found = _AdjList()
    for i, path in enumerate(paths):
        if i == own_id:
            continue
        matched = False
        for point in path:
            if point[-1] == depth:
                found.append(_node_arrays(point, cache))
                matched = True
        if not matched and depth > path[-1][-1]:
            found.append(_parked_arrays(path[-1], cache))
    return found

class _Neighbors:
    def __init__(self, paths, own_id, cache):
        self.paths = paths
        self.own_id = own_id
        self.cache = cache
        self.memo = {}

    def at(self, depth):
        found = self.memo.get(depth)
        if found is None:
            found = _others_at(self.paths, self.own_id, depth, self.cache)
            self.memo[depth] = found
        return found

class LocalOptimalPlanner:
    def __init__(self, idx, system, bounds, obstacles, p_sampling=0.25, n_nodes=200, 
                 risk_weight=1000.0, max_radius=3.0, goal_radius=0.5, connect_tol=0.25, 
                 goal_tolerance=1.0, robot_separation=0.5):
        self.id = idx
        self.system = system
        self.bounds = bounds
        self.p_sampling = p_sampling
        self.risk_weight = risk_weight
        self.n_nodes = n_nodes
        self.goal_radius = goal_radius
        self.goal_tolerance = goal_tolerance
        self.risk_models = risk_models
        self.robot_separation = robot_separation

        self._obs_centre = np.array(obstacles, dtype=float).reshape(-1, 4)
        self._obs_box = [(o[0] - o[2], o[0] + o[2], o[1] - o[3], o[1] + o[3])
                         for o in obstacles]
        self._obs_box_array = np.array(self._obs_box, dtype=float).reshape(-1, 4)

    def _obstacle_values(self, mean, cov4):
        c, k, _ = mean.shape
        n_obs = self._obs_centre.shape[0]
        return risk_models.obsatcle_prob_exact(mean.reshape(-1, 2), cov4.reshape(-1, 2, 2),
                                               self._obs_centre).reshape(c, k, n_obs)

    def _outside_values(self, mean, cov4):
        c, k, _ = mean.shape
        return risk_models.outside_prob_exact(mean.reshape(-1, 2), cov4.reshape(-1, 2, 2),
                                              self.bounds).reshape(c, k)

    def _pair_values(self, rows):
        return risk_models.pair_prob_exact(rows[:, 0:2], rows[:, 4:8].reshape(-1, 2, 2),
                                           rows[:, 2:4], rows[:, 8:12].reshape(-1, 2, 2),
                                           r=self.robot_separation)

    def _risk_values(self, items):
        width = items[0][0].shape[1]
        if any(it[0].shape[1] != width for it in items):
            return [self._risk_values([it])[0] for it in items]
        cols = np.arange(1) if width == 1 else np.arange(1, width)
        k = len(cols)
        c = len(items)
        n_obs = self._obs_centre.shape[0]

        mean = np.stack([it[0] for it in items])[:, :, cols].transpose(0, 2, 1)
        cov4 = (np.stack([it[1] for it in items])[:, :, :, cols]
                .transpose(0, 3, 1, 2).reshape(c, k, 4))
        
        alpha = np.zeros((c, k))
        if n_obs:
            out = self._obstacle_values(mean, cov4)
            for o in range(n_obs):
                alpha = alpha + out[:, :, o]
        
        beta = self._outside_values(mean, cov4)
        gamma = np.zeros((c, k))
        rows, spans = [], []
        for ci, (_, _, adj) in enumerate(items):
            if adj:
                npos, ncov = _stack_adj(adj, cols, width)
                n = npos.shape[0]
                bf = np.empty((n, k, 12))
                bf[:, :, 0:2] = mean[ci]
                bf[:, :, 2:4] = npos
                bf[:, :, 4:8] = cov4[ci]
                bf[:, :, 8:12] = ncov
                rows.append(bf.reshape(n * k, 12))
                spans.append((ci, n))
        if rows:
            bout = self._pair_values(np.concatenate(rows))
            at = 0
            for ci, n in spans:
                block = bout[at:at + n * k].reshape(n, k)
                at += n * k
                acc = np.zeros(k)
                for j in range(n):
                    acc = acc + block[j]
                gamma[ci] = acc

        terms = alpha + beta + gamma
        if width == 1:
            return terms[:, 0].tolist()
        delta = np.zeros(c)
        for t in range(k):
            delta = delta + terms[:, t]
        return delta.tolist()

    def _root(self, neighbors):
        n = len(self.system.x_init)
        init_path = np.zeros((n, 1))
        init_cov_path = np.zeros((n, n, 1))
        init_path[:, -1] = self.system.x_init
        init_cov_path[:, :, -1] = self.system.cov_init
        adj = None if neighbors is None else neighbors.at(0)
        init_delta = self._risk_values([(init_path[:2], init_cov_path[:2, :2], adj)])[0]
        u_path = np.zeros((self.system.B.shape[1], 1))
        target_path = np.zeros((self.system.A.shape[0], 1))
        K_path = np.zeros((self.system.B.shape[1], self.system.A.shape[0], 1))
        start_node = (_as_tuple2(init_path), _as_tuple3(init_cov_path), _as_tuple2(u_path),
                      _as_tuple2(target_path), _as_tuple3(K_path), init_delta, init_delta, 0)
        return start_node, init_path, init_cov_path

    def in_obstacle(self, x):
        x0, x1 = float(x[0]), float(x[1])
        for left, right, bottom, top in self._obs_box:
            if left <= x0 <= right and bottom <= x1 <= top:
                return True
        return False
    
    def check_bounds(self, x):
        if self.bounds[0] <= x[0] <= self.bounds[2] and self.bounds[1] <= x[1] <=self.bounds[3]:
            return True
        return False

    def both_on_one_side(self, x, x_prev):
        x1, y1 = float(x[0]), float(x[1])
        x2, y2 = float(x_prev[0]), float(x_prev[1])
        for left, right, bottom, top in self._obs_box:
            if not((x1 <= left and x2<= left) or
                   (x1 >= right and x2 >= right) or
                   (y1 <= bottom and y2 <= bottom) or
                   (y1 >= top and y2 >= top)):
                return False
        return True

    def _blocked(self, end, prev_end):
        return (self.in_obstacle(end) or not self.check_bounds(end)
                or not self.both_on_one_side(end, prev_end))

    def _edge_ok(self, x_path, prev_end):
        if self._blocked(x_path[:, -1], prev_end):
            return False
        px, py = x_path[0, 1:], x_path[1, 1:]
        if (px.min() < self.bounds[0] or px.max() > self.bounds[2]
            or py.min() < self.bounds[1] or py.max() > self.bounds[3]):
            return False
        if len(self._obs_box_array):
            b = self._obs_box_array
            inside = ((b[:, 0:1] <= px) & (px <= b[:, 1:2])
                      & (b[:, 2:3] <= py) & (py <= b[:, 3:4]))
            if inside.any():
                return False
        return True

    def goal_miss(self, pos2, cov22):
        return float(risk_models.goal_miss_prob(pos2[:, -1], cov22[:, :, -1],
                                                self.system.x_end[0:2], self.goal_tolerance))

    def compute_obj(self, x, delta):
        return _length(np.asarray(x)) + self.risk_weight * delta

    def _grow(self, neighbors):
        """ Risk aware RRT based on CC-RRT
        Returns treem path, risk
        """
        system = self.system
        T = 10
        start_node, init_path, init_cov_path = self._root(neighbors)
        adj = (lambda d: None) if neighbors is None else neighbors.at

        X, C = [init_path], [init_cov_path]
        U, TG, KK = [None], [None], [None]
        delta, cost, depth = [start_node[5]], [start_node[6]], [0]
        parent = [-1]
        positions = np.empty((max(256, 2 * self.n_nodes), 2))
        positions[0] = init_path[:2, -1]
        goals = set()

        x_end = system.x_end
        goal2 = np.array(x_end[0:2])
        low = [self.bounds[0], self.bounds[1], 0, 0]
        high = [self.bounds[2], self.bounds[3], 1.0, 1.0]

        def steer(i, target):
            return system.plan(X[i][:, -1], C[i][:, :, -1], target, T=T)
        
        def score(entries):
            if not entries:
                return []
            return self._risk_values([(x[:2], c[:2, :2], adj(d)) for x, c, d in entries])

        def edge_cost(seg, d):
            return _length(seg[0]) + self.risk_weight * d

        def add(p, seg, d, c):
            nonlocal positions
            i = len(X)
            for lst, value in zip((X, C, U, TG, KK), seg):
                lst.append(value)
            delta.append(d)
            cost.append(c)
            depth.append(depth[p]+1)
            parent.append(p)
            if i == positions.shape[0]:
                grown = np.empty((2 * i, 2))
                grown[:i] = positions[:i]
                positions = grown
            positions[i] = seg[0][:2, -1]
            if np.linalg.norm(seg[0][:2, -1] - goal2) < self.goal_radius:
                goals.add(i)
            return i

        tree_kd, kd_size, ext = None, -1, []
        while len(X) < self.n_nodes or not goals:
            if np.random.uniform(0, 1) < self.p_sampling:
                x_rand = x_end
            else:
                x_rand = np.random.uniform(low, high, size=(4,))
            n_tree = len(X)
            if n_tree != kd_size:
                ext = [i for i in range(n_tree) if i == 0 or i not in goals]
                tree_kd = cKDTree(positions[ext], leafsize=10)
                kd_size = n_tree
            near_i = ext[int(tree_kd.query(x_rand[:2])[1])]

            first = steer(near_i, x_rand)
            if not self._edge_ok(first[0], X[near_i][:, -1]):
                continue
            
            d = score([(first[0], first[1], depth[near_i] + 1)])[0]
            new = add(near_i, first, d, cost[near_i] + edge_cost(first, d))

            if new not in goals:
                gseg = steer(new, x_end)
                if (np.linalg.norm(gseg[0][:2, -1] - goal2) < self.goal_radius
                    and self._edge_ok(gseg[0], X[new][:, -1])):
                    d = score([(gseg[0], gseg[1], depth[new] + 1)])[0]
                    add(new, gseg, d, cost[new] + edge_cost(gseg, d))

        best = min(goals, key=lambda g: (cost[g] + self.risk_weight * self.goal_miss(X[g][:2], C[g][:2, :2]), g))

        chain = []
        i = best
        while i != -1:
            chain.append(i)
            i = parent[i]
        chain.reverse()
        path = [start_node] + [(_as_tuple2(X[i]), _as_tuple3(C[i]), _as_tuple2(U[i]),
                                _as_tuple2(TG[i]), _as_tuple3(KK[i]), delta[i], cost[i], depth[i])
                                for i in chain[1:]]
        risk = sum(delta[i] for i in chain)

        tree = nx.DiGraph()
        tree.add_nodes_from(range(len(X)))
        tree.add_edges_from((parent[i], i) for i in range(1, len(X)))
        return tree, path, risk
            
    
    def init_path(self):
        return self._grow(None)

    def recompute_delta(self, paths, _cache=None):
        cache = {} if _cache is None else _cache
        own = list(paths[self.id])
        items = []
        for i in range(1, len(own)):
            point = own[i]
            pos2, cov22 = _node_arrays(point, cache)
            items.append((pos2, cov22, _others_at(paths, self.id, point[-1], cache)))
        deltas = self._risk_values(items) if items else []

        risk = 0
        for i, delta_point in zip(range(1, len(own)), deltas):
            point = own[i]
            obj_point = self.compute_obj(point[0], delta_point)
            own[i] = (point[0], point[1], point[2], point[3], point[4], delta_point, obj_point, point[-1])
            risk += delta_point

        risk += self.goal_miss(*_node_arrays(own[-1], cache))

        return own, risk

    def build_tree(self, paths, agents):
        cache = {}
        tree, path, _ = self._grow(_Neighbors(paths, self.id, cache))
        paths_recompute = []
        risk_recompute = []
        for i in range(len(paths)):
            if i == self.id:
                paths_recompute.append(path)
            else:
                paths_recompute.append(paths[i])
        paths_add = []
        for i in range(len(paths)):
            if i == self.id:
                path_agent, risk_agent = self.recompute_delta(paths_recompute, cache)
            else:
                path_agent, risk_agent = agents[i].recompute_delta(paths_recompute, cache)
            paths_add.append(path_agent)
            risk_recompute.append(risk_agent)
        
        return tree, paths_add, risk_recompute