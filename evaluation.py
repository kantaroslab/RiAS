import numpy as np

def _psd_factor(cov):
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    return vecs * np.sqrt(np.clip(vals, 0.0, None))

def mean_positions(paths, T=10):
    n_steps = (max(len(p) for p in paths) - 1) * T
    out = np.empty((len(paths), n_steps + 1, 2))
    for k, path in enumerate(paths):
        pts = [np.array(path[0][0], dtype=float)[:2, -1][None]]
        pts += [np.array(node[0], dtype=float)[:2, 1:T + 1].T for node in path[1:]]
        traj = np.concatenate(pts)
        out[k, :len(traj)] = traj
        out[k, len(traj):] = traj[-1]
    return out

def nominal_collision(paths, obstacles, T=10, min_dist=0.5):
    pos = mean_positions(paths, T)[:, 1:]
    if pos.shape[1] == 0:
        return False
    pairs_i, pairs_j = np.triu_indices(len(paths), k=1)
    if len(pairs_i):
        diff = pos[pairs_i] - pos[pairs_j]
        if np.any(np.sqrt((diff ** 2).sum(axis=-1)) < min_dist):
            return True
    for cx, cy, w, h in obstacles:
        if np.any((cx - w <=pos[..., 0]) & (pos[..., 0] <= cx + w)
                 &(cy - h <= pos[..., 1]) & (pos[..., 1] <= cy + h)):
            return True
    return False

def empirical_failure_rate(paths, systems, x_start, Cov0, W0, obstacles,
                           n_rollouts=1000, T=10, min_dist=0.5, goal_tolerance=1.0, 
                           seed=None, bounds=None):
    
    rng = np.random.default_rng(seed)
    n_robots = len(paths)
    lengths = [len(p) for p in paths]
    max_length = max(lengths)
    if max_length <= 1:
        return 0.0
    
    A = np.stack([np.asarray(s.A, dtype=float) for s in systems])
    B = np.stack([np.asarray(s.B, dtype=float) for s in systems])
    init_factor = _psd_factor(Cov0)
    noise_factor = _psd_factor(W0)
    x0 = np.asarray(x_start, dtype=float)

    boxes = np.array([[o[0] - o[2], o[0] + o[2], o[1] - o[3], o[1] + o[3]]
                      for o in obstacles], dtype=float).reshape(-1, 4)
    pairs_i, pairs_j = np.triu_indices(n_robots, k=1)

    X = x0[None] + rng.standard_normal((n_rollouts, n_robots, 4)) @ init_factor.T
    failures = 0

    for j in range(1, max_length):
        moving = np.array([j < L for L in lengths])
        idx = np.flatnonzero(moving)
        targets = np.stack([np.array(paths[k][j][3], dtype=float) for k in idx])
        gains = np.stack([np.array(paths[k][j][4], dtype=float) for k in idx])
        A_m, B_m = A[idx], B[idx]

        for t in range(T):
            Xm = X[:, idx]
            val = Xm - targets[None, :, :, t]
            inp = -np.einsum('nij,mnj->mni', gains[:, :, :, t], val)
            noise = rng.standard_normal((len(X), len(idx), 4)) @ noise_factor.T
            X[:, idx] = (np.einsum('nij,mnj->mni', A_m, Xm)
                         + np.einsum('nij,mnj->mni', B_m, inp) + noise)

            collided = np.zeros(len(X), dtype=bool)
            if len(pairs_i):
                diff = X[:, pairs_i, :2] - X[:, pairs_j, :2]
                collided |= (np.sqrt((diff ** 2).sum(axis=-1)) < min_dist).any(axis=1)
            if len(boxes):
                px = X[:, :, 0][:, :, None]
                py = X[:, :, 1][:, :, None]
                inside = ((boxes[:, 0] <= px) & (px <= boxes[:, 1])
                        & (boxes[:, 2] <= py) & (py <= boxes[:, 3]))
                collided |= inside.any(axis=(1, 2))
            if bounds is not None:
                px, py = X[:, :, 0], X[:, :, 1]
                collided |= ((px < bounds[0]) | (px > bounds[2])
                            | (py  < bounds[1]) | (py > bounds[3])).any(axis=1)

            if collided.any():
                failures += int(collided.sum())
                X = X[~collided]
                if len(X) == 0:
                    return failures / n_rollouts


    goals = np.array([np.asarray(s.x_end, dtype=float)[:2] for s in systems])
    missed = (np.linalg.norm(X[:, :, :2] - goals[None], axis=-1) >=goal_tolerance).any(axis=1)
    failures += int(missed.sum())
    return failures / n_rollouts