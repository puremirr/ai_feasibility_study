"""
CBF QP Safety Filter - Optimized version using raw OSQP for sub-ms solve.
Direct OSQP formulation without CVXPY overhead.
"""
import numpy as np
import osqp
from scipy import sparse
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


class FastCBFSafetyFilter:
    """
    Fast CBF safety filter using direct OSQP (no CVXPY overhead).

    QP formulation:
    min 0.5 * u^T * P * u + q^T * u
    s.t. A * u >= l  (CBF + bounds)

    where P = 2*I, q = -2*u_des
    """

    def __init__(self, workspace_bounds=(-1, 1, -1, 1), u_max=1.0, alpha=1.0):
        self.workspace_bounds = workspace_bounds
        self.u_max = u_max
        self.alpha = alpha
        self.obstacles = []
        self._solver = None

    def add_obstacle(self, cx, cy, radius):
        self.obstacles.append((cx, cy, radius))

    def _setup_solver(self):
        """Pre-configure OSQP solver for warm starting."""
        n_constraints = len(self.obstacles) + 4 + 2  # CBF + workspace + bounds

        # P matrix (objective Hessian): 2*I
        P = sparse.eye(2, format='csc') * 2.0

        # A matrix placeholder (will be updated each call)
        A = sparse.eye(n_constraints, 2, format='csc')

        # Bounds placeholder
        l = np.zeros(n_constraints)
        u = np.inf * np.ones(n_constraints)

        self._solver = osqp.OSQP()
        self._solver.setup(
            P, np.zeros(2), A, l, u,
            verbose=False,
            warm_starting=True,
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=100,
            polish=False,
            adaptive_rho=False,
        )
        self._n_constraints = n_constraints

    def filter_action(self, x, u_des):
        """Filter action using pre-configured OSQP."""
        n_obs = len(self.obstacles)
        n_constraints = n_obs + 4 + 2  # CBF + workspace boundaries + input bounds

        # q = -2 * u_des
        q = -2.0 * u_des

        # Build constraint matrix and bounds
        A_rows = []
        l_vals = []
        u_vals = []

        # CBF constraints: grad_h^T * u >= -alpha * h(x)
        for cx, cy, r in self.obstacles:
            h = (x[0] - cx) ** 2 + (x[1] - cy) ** 2 - r ** 2
            grad_h = np.array([2 * (x[0] - cx), 2 * (x[1] - cy)])
            A_rows.append(grad_h)
            l_vals.append(-self.alpha * h)
            u_vals.append(np.inf)

        # Workspace boundary constraints
        xmin, xmax, ymin, ymax = self.workspace_bounds
        margin = 0.05
        # u[0] >= -alpha*(x[0]-xmin-margin)  =>  [1,0]*u >= ...
        A_rows.append(np.array([1.0, 0.0]))
        l_vals.append(-self.alpha * (x[0] - xmin - margin))
        u_vals.append(np.inf)
        # -u[0] >= -alpha*(xmax-x[0]-margin)  =>  [-1,0]*u >= ...
        A_rows.append(np.array([-1.0, 0.0]))
        l_vals.append(-self.alpha * (xmax - x[0] - margin))
        u_vals.append(np.inf)
        # u[1] >= -alpha*(x[1]-ymin-margin)
        A_rows.append(np.array([0.0, 1.0]))
        l_vals.append(-self.alpha * (x[1] - ymin - margin))
        u_vals.append(np.inf)
        # -u[1] >= -alpha*(ymax-x[1]-margin)
        A_rows.append(np.array([0.0, -1.0]))
        l_vals.append(-self.alpha * (ymax - x[1] - margin))
        u_vals.append(np.inf)

        # Input bounds: -u_max <= u <= u_max  as identity rows
        A_rows.append(np.array([1.0, 0.0]))
        l_vals.append(-self.u_max)
        u_vals.append(self.u_max)
        A_rows.append(np.array([0.0, 1.0]))
        l_vals.append(-self.u_max)
        u_vals.append(self.u_max)

        A = sparse.csc_matrix(np.array(A_rows))
        l = np.array(l_vals)
        u = np.array(u_vals)

        if self._solver is None:
            self._solver = osqp.OSQP()
            P = sparse.eye(2, format='csc') * 2.0
            self._solver.setup(
                P, q, A, l, u,
                verbose=False, warm_starting=True,
                eps_abs=1e-4, eps_rel=1e-4,
                max_iter=100, polish=False, adaptive_rho=False,
            )
        else:
            self._solver.update(q=q, Ax=A.data, l=l, u=u)

        t0 = time.perf_counter()
        result = self._solver.solve()
        solve_time = time.perf_counter() - t0

        if result.info.status == 'solved':
            u_safe = result.x
            modified = np.linalg.norm(u_safe - u_des) > 1e-4
            return u_safe, solve_time, modified
        else:
            return np.zeros(2), solve_time, True


def run_demo():
    print("=" * 60)
    print("Fast CBF QP Safety Filter (Direct OSQP)")
    print("=" * 60)

    cbf = FastCBFSafetyFilter(workspace_bounds=(-1, 1, -1, 1), u_max=0.5, alpha=2.0)
    cbf.add_obstacle(0.3, 0.3, 0.2)
    cbf.add_obstacle(-0.2, -0.1, 0.15)
    cbf.add_obstacle(0.5, -0.3, 0.18)

    x = np.array([-0.8, -0.8])
    goal = np.array([0.8, 0.8])
    dt = 0.05
    trajectory = [x.copy()]
    solve_times = []
    modifications = 0

    # Warm-up run
    cbf.filter_action(x, np.array([0.1, 0.1]))

    print(f"\nStart: {x}, Goal: {goal}")
    print(f"Obstacles: {cbf.obstacles}")

    for step in range(200):
        direction = goal - x
        dist = np.linalg.norm(direction)
        if dist < 0.02:
            break
        u_des = np.clip(direction / dist * 0.3, -0.5, 0.5)

        u_safe, solve_time, modified = cbf.filter_action(x, u_des)
        solve_times.append(solve_time)
        if modified:
            modifications += 1

        x = x + u_safe * dt
        trajectory.append(x.copy())

    trajectory = np.array(trajectory)
    solve_times_ms = np.array(solve_times) * 1000

    print(f"\n{'='*60}")
    print("PERFORMANCE REPORT")
    print(f"{'='*60}")
    print(f"Steps:              {len(trajectory)}")
    print(f"Actions modified:   {modifications}/{len(solve_times)} ({100*modifications/max(len(solve_times),1):.1f}%)")
    print(f"QP solve time (ms): mean={solve_times_ms.mean():.4f}, "
          f"median={np.median(solve_times_ms):.4f}, "
          f"max={solve_times_ms.max():.4f}")
    print(f"  p95={np.percentile(solve_times_ms, 95):.4f}ms, "
          f"p99={np.percentile(solve_times_ms, 99):.4f}ms")
    print(f"Target < 1ms:       {'PASS' if np.percentile(solve_times_ms, 99) < 1.0 else 'FAIL'}")

    safe = True
    for pos in trajectory:
        for obs in cbf.obstacles:
            if (pos[0] - obs[0])**2 + (pos[1] - obs[1])**2 < obs[2]**2:
                safe = False
    print(f"Safety maintained:  {'PASS' if safe else 'FAIL'}")
    print(f"Reached goal:       {'PASS' if np.linalg.norm(trajectory[-1] - goal) < 0.1 else 'FAIL'}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('CBF QP Safety Filter - Fast OSQP', fontsize=14, fontweight='bold')

    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, edgecolor='black', linewidth=2))

    for obs in cbf.obstacles:
        ax.add_patch(Circle((obs[0], obs[1]), obs[2], color='red', alpha=0.3))
        ax.add_patch(Circle((obs[0], obs[1]), obs[2], fill=False, edgecolor='red', linewidth=2))

    ax.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=2, alpha=0.8)
    ax.plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=15, label='Start', zorder=5)
    ax.plot(goal[0], goal[1], 'r*', markersize=20, label='Goal', zorder=5)
    ax.plot(trajectory[-1, 0], trajectory[-1, 1], 'bs', markersize=12, label='Final', zorder=5)
    ax.legend(fontsize=12)

    save_path = '/Users/jsy/work/AI/feasibility_study/runs/cbf_fast_demo.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot: {save_path}")


if __name__ == '__main__':
    run_demo()
