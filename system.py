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
        self.B = np.array([[self.dt**2 / 2, 0],
                           [0, self.dt**2 / 2],
                           [self.dt, 0],
                           [0,  self.dt]])
        
        self.Q = np.diag([0.5, 0.5, 0.1, 0.1])  # x, y penalized more than vx, vy
        self.Q_disc = 0.01 * np.eye(4)
        self.QT =  4.0 * np.eye(4)

    def compute_lqr_gain(self):
        # Infinite-horizon LQR
        P = solve_discrete_are(self.A, self.B, self.Q, self.R)
        K = np.linalg.inv(self.B.T @ P @ self.B + self.R) @ (self.B.T @ P @ self.A)
        return K
    
    def compute_gains(self, x_end, T):
        # x_end = x_end.reshape(-1, 1)

        n = self.A.shape[0]
        m = self.B.shape[1]

        # Initialize the P, q, K, and g matrices
        P = np.zeros((n, n, T+1))
        P[:, :, -1] = self.QT
        q = np.zeros((n, T+1))
        q[:, -1] = (-self.QT @ x_end).flatten()
        K = np.zeros((m, n, T))
        g = np.zeros((m, T))

        # Backward pass for solving the Riccati equation
        for t in range(T-1, -1, -1):
            P[:, :, t] = self.Q_disc + np.matmul(np.matmul(self.A.T, P[:, :, t+1]), self.A) - np.matmul(np.matmul(np.matmul(np.matmul(np.matmul(np.matmul(self.A.T, P[:, :, t+1]), self.B), np.linalg.inv(self.R + np.matmul(np.matmul(self.B.T, P[:, :, t+1]), self.B))), self.B.T), P[:, :, t+1]), self.A)
            K[:, :, t] = -np.matmul(np.matmul(np.matmul(np.linalg.inv(self.R + np.matmul(np.matmul(self.B.T, P[:, :, t+1]), self.B)), self.B.T), P[:, :, t+1]), self.A)
            g[:, t] = -np.matmul(np.matmul(np.linalg.inv(self.R + np.matmul(np.matmul(self.B.T, P[:, :, t+1]), self.B)), self.B.T), q[:, t+1])
            q[:, t] = np.matmul(self.A.T, q[:, t+1]) - (np.matmul(self.Q, x_end)).flatten() + (np.matmul(np.matmul(K[:, :, t].T, self.B.T), q[:, t+1])).flatten() + (np.matmul(np.matmul(np.matmul(self.A.T, P[:, :, t+1]), self.B), g[:, t])).flatten() + np.matmul(np.matmul(K[:, :, t].T, (self.R + np.matmul(np.matmul(self.B.T, P[:, :, t+1]), self.B))), g[:, t])

        return K, g

    def steer_to_target(self, x_start, cov_start, x_target, T):
        n = self.A.shape[0]
        m = self.B.shape[1]
        K_gain, g = self.compute_gains(x_end=x_target, T=T)
        x_path = np.zeros((n, T+1))
        cov_path = np.zeros((n, n, T+1))
        u_path = np.zeros((m, T))
        u_create = np.full((self.B.shape[1], T), 2)

        x_path[:, 0] = x_start.flatten()
        cov_path[:, :, 0] = cov_start

        K = self.compute_lqr_gain()
        K_path = np.zeros((m, n, T))
        target_path = np.zeros((n, T))

        for t in range(T):
            # Compute error to target
            e = x_path[:, t] - x_target
            u = - K @ e
            # print(f"The K inside the class is {K} and the error is {e} and the input is {u}")
            u_check = K_gain[:, :, t] @ x_path[:, t] + g[:, t]
            # print(f'The gain is {K_gain[:, :, t]}')
            u_path[:, t] = u
            # u_path[:, t] = u_create[:, t]

            # Propagate state
            x_path[:, t+1] = self.A @ x_path[:, t] + self.B @ u_path[:, t]

            # Propagate covariance under closed-loop
            A_cl = self.A - self.B @ K
            cov_path[:, :, t+1] = A_cl @ cov_path[:, :, t] @ A_cl.T + self.W
            # cov_path[:, :, t+1] = self.A @ cov_path[:, :, t] @ self.A.T + self.W
            K_path[:, :, t] = K
            target_path[:, t] = x_target


        return x_path, cov_path, u_path, target_path, K_path

    def plan(self, x_start, cov_start, x_target, T):
        return self.steer_to_target(x_start, cov_start, x_target, T)