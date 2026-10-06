import numpy as np
from scipy.linalg import solve_discrete_are

class systemDescription():
    def __init__(self, x_init, x_end, cov_init, W, dt):
        self.x_init = x_init
        self.x_end = x_end
        self.cov_init = cov_init
        self.W = W
        self.R = np.eye(2) * 0.1
        self.dt = dt

        self.A = np.array([[1, 0, self.dt, 0],
                           [0, 1, 0, self.dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])
        self.B = np.array([[self.dt**2/2, 0],
                           [0, self.dt**2/2],
                           [self.dt, 0],
                           [0, self.dt]])

        self.Q = np.diag([0.5, 0.5, 0.1, 0.1]) # x, y penalized more than vx, vy
        self.Q_disc = 0.01 * np.eye(4)
        self.QT = 4.0 * np.eye(4)
        self._lqr_K = self._solve_lqr_gain()
        self._neg_K = -self._lqr_K
        self._A_cl = self.A - self.B @ self._lqr_K
        self._cov_cache = {}
        self._cov_cache_W = self.W

    def _solve_lqr_gain(self):
        P = solve_discrete_are(self.A, self.B, self.Q, self.R)
        return np.linalg.inv(self.B.T @ P @ self.B + self.R) @ (self.B.T @ P @ self.A)

    def steer_to_target(self, x_start, cov_start, x_target, T):
        n = self.A.shape[0]
        m = self.B.shape[1]
        A, B, W = self.A, self.B, self.W
        K = self._lqr_K
        neg_K = self._neg_K
        A_cl = self._A_cl

        x_path = np.zeros((n, T+1))
        u_path = np.zeros((m, T))
        x_path[:, 0] = x_start.flatten()

        for t in range(T):
            e = x_path[:, t] - x_target
            u_path[:, t] = neg_K @ e

            x_path[:, t+1] = A @ x_path[:, t] + B @ u_path[:, t]
        
        # Covariance depends only on how far the robot is from the initial state and not on the state x
        # since we assume full state feedback
        cov_start = np.asarray(cov_start, dtype=float)
        if self.W is not self._cov_cache_W or len(self._cov_cache) > 4096:
            self._cov_cache = {}
            self._cov_cache_W = self.W
        key = (T, cov_start.tobytes())
        cached = self._cov_cache.get(key)
        if cached is None:
            cached = np.zeros((n, n, T+1))
            cached[:, :, 0] = cov_start
            for t in range(T):
                cached[:, :, t+1] = A_cl @ cached[:, :, t] @ A_cl.T + W
            self._cov_cache[key] = cached
        cov_path = cached.copy()

        K_path = np.repeat(K[:, :, None], T, axis=2)
        target_path = np.repeat(np.asarray(x_target, dtype=float).reshape(n, 1), T, axis=1)

        return x_path, cov_path, u_path, target_path, K_path

    def plan(self, x_start, cov_start, x_target, T):
        return self.steer_to_target(x_start, cov_start, x_target, T)