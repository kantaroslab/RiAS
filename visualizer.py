import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

class Visualizer():
    def __init__(self, obstacles, bounds=(0, 0, 30, 30)):
        self.obstacles = obstacles
        self.bounds = bounds          # (x_min, y_min, x_max, y_max) of the map

    def plot_path_and_tree(self, paths, trees=None, interval=100, show=True, save_as=None):
        """Animate the plans; `save_as` (e.g. plan.gif or plan.mp4) writes the animation to a file."""
        colors = [
            ['#FF7F0E', '#D62728'],
            ['#9467BD', '#1F77B4'],
            ['#BCBD22', '#2CA02C'],
            ['#8C564B', '#7F7F7F'],
            ['#E377C2', '#17BECF'],
        ] * 2

        fig, ax = plt.subplots(figsize=(8, 8))

        for obs in self.obstacles:
            cx, cy, w, h = obs
            rect = patches.Rectangle(
                (cx - w, cy - h),
                2 * w,
                2 * h,
                linewidth=1,
                edgecolor='black',
                facecolor='gray',
                alpha=0.5
            )
            ax.add_patch(rect)

        def flatten_path(path):
            means = []
            covs = []

            for segment in path:
                x_seg = np.asarray(segment[0], dtype=float)
                cov_seg = np.asarray(segment[1], dtype=float)

                # x_seg shape: (4, T+1)
                # cov_seg shape: (4, 4, T+1)
                T_seg = x_seg.shape[1]

                for t in range(T_seg):
                    means.append(x_seg[0:2, t])
                    covs.append(cov_seg[0:2, 0:2, t])

            return np.array(means), np.array(covs)

        flat_paths = []
        max_len = 0

        for path in paths:
            means, covs = flatten_path(path)
            flat_paths.append((means, covs))
            max_len = max(max_len, len(means))

        lines, starts, goals, ellipses = [], [], [], []

        for i, (means, covs) in enumerate(flat_paths):
            color = colors[i % len(colors)][1]

            line, = ax.plot([], [], color=color, linewidth=3, label=f'Agent {i+1} Path')
            start_scatter = ax.scatter([], [], color=color, marker='o')
            goal_scatter = ax.scatter([], [], color=color, marker='x')

            lines.append(line)
            starts.append(start_scatter)
            goals.append(goal_scatter)

            agent_ellipses = []
            for _ in range(len(means)):
                e = patches.Ellipse(
                    (0, 0),
                    0,
                    0,
                    edgecolor=color,
                    facecolor=color,
                    alpha=0.2
                )
                e.set_visible(False)
                ax.add_patch(e)
                agent_ellipses.append(e)

            ellipses.append(agent_ellipses)

        ax.set_xlim(self.bounds[0], self.bounds[2])
        ax.set_ylim(self.bounds[1], self.bounds[3])
        ax.set_aspect('equal', adjustable='box')
        ax.autoscale(enable=False)
        ax.set_title("Multi-Agent Paths and Covariance Ellipses")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(True)
        ax.legend()

        def update(frame):
            artists_to_return = []

            for i, (means, covs) in enumerate(flat_paths):
                if len(means) == 0:
                    continue

                frame_i = min(frame, len(means) - 1)

                shown_means = means[:frame_i + 1]
                shown_covs = covs[:frame_i + 1]

                lines[i].set_data(shown_means[:, 0], shown_means[:, 1])
                artists_to_return.append(lines[i])

                starts[i].set_offsets(shown_means[0])
                goals[i].set_offsets(shown_means[-1])
                artists_to_return.extend([starts[i], goals[i]])

                for j, (mean, cov) in enumerate(zip(shown_means, shown_covs)):
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    eigvals = np.maximum(eigvals, 0.0)

                    order = eigvals.argsort()[::-1]
                    eigvals = eigvals[order]
                    eigvecs = eigvecs[:, order]

                    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

                    width = 2 * 2.0 * np.sqrt(eigvals[0])
                    height = 2 * 2.0 * np.sqrt(eigvals[1])

                    e = ellipses[i][j]
                    e.center = mean
                    e.width = width
                    e.height = height
                    e.angle = angle
                    e.set_visible(True)

                    artists_to_return.append(e)

            return artists_to_return

        ani = FuncAnimation(
            fig,
            update,
            frames=max_len,
            interval=interval,
            blit=False
        )

        if save_as:
            ani.save(save_as, writer="pillow" if str(save_as).endswith(".gif") else None)
        if show:
            plt.show()
        return ani