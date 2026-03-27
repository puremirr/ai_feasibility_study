"""
CBF (Control Barrier Function) QP Safety Filter
STARK Physical AI - RAIL Layer Core Component

Implements obstacle avoidance in 2D workspace using CBF + QP.
Goal: QP solve time < 1ms for real-time safety filtering.
"""
import numpy as np
import cvxpy as cp
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


class CBFSafetyFilter:
    """
    Control Barrier Function based safety filter using QP optimization.

    Given a desired control input u_des from the AI policy,
    find the closest safe input u* that satisfies CBF constraints:

    min  ||u - u_des||^2
    s.t. Lf*h(x) + Lg*h(x)*u + alpha*h(x) >= 0  (CBF constraint)
         u_min <= u <= u_max                       (input bounds)

    where h(x) > 0 defines the safe set (barrier function).
    """

    def __init__(self, workspace_bounds=(-1, 1, -1, 1), u_max=1.0, alpha=1.0):
        self.workspace_bounds = workspace_bounds  # (x_min, x_max, y_min, y_max)
        self.u_max = u_max
        self.alpha = alpha  # CBF class-K function parameter
        self.obstacles = []  # list of (cx, cy, radius)

    def add_obstacle(self, cx, cy, radius):
        """Add circular obstacle to the workspace."""
        self.obstacles.append((cx, cy, radius))

    def barrier_function(self, x, obstacle):
        """
        h(x) = ||x - x_obs||^2 - r^2
        h(x) > 0 means safe (outside obstacle)
        """
        cx, cy, r = obstacle
        return (x[0] - cx) ** 2 + (x[1] - cy) ** 2 - r ** 2

    def barrier_gradient(self, x, obstacle):
        """
        grad_h(x) = 2 * (x - x_obs)
        For single integrator: dx/dt = u, so Lf*h = 0, Lg*h = grad_h
        """
        cx, cy, r = obstacle
        return np.array([2 * (x[0] - cx), 2 * (x[1] - cy)])

    def filter_action(self, x, u_des):
        """
        Solve QP to find the safe control input closest to u_des.

        For single integrator dynamics (dx/dt = u):
        - Lf*h = 0 (no drift)
        - Lg*h = grad_h
        - CBF constraint: grad_h^T * u + alpha * h(x) >= 0

        Args:
            x: current state [x, y]
            u_des: desired control input [ux, uy]

        Returns:
            u_safe: safe control input
            solve_time: QP solve time in seconds
            modified: whether the input was modified
        """
        u = cp.Variable(2)
        objective = cp.Minimize(cp.sum_squares(u - u_des))

        constraints = []

        # CBF constraints for each obstacle
        for obs in self.obstacles:
            h = self.barrier_function(x, obs)
            grad_h = self.barrier_gradient(x, obs)
            # grad_h^T * u + alpha * h(x) >= 0
            constraints.append(grad_h @ u + self.alpha * h >= 0)

        # Input bounds
        constraints.append(u >= -self.u_max)
        constraints.append(u <= self.u_max)

        # Workspace boundary CBF constraints
        xmin, xmax, ymin, ymax = self.workspace_bounds
        margin = 0.05
        constraints.append(u[0] + self.alpha * (x[0] - xmin - margin) >= 0)  # left
        constraints.append(-u[0] + self.alpha * (xmax - x[0] - margin) >= 0)  # right
        constraints.append(u[1] + self.alpha * (x[1] - ymin - margin) >= 0)  # bottom
        constraints.append(-u[1] + self.alpha * (ymax - x[1] - margin) >= 0)  # top

        prob = cp.Problem(objective, constraints)

        t0 = time.perf_counter()
        prob.solve(solver=cp.OSQP, warm_start=True, verbose=False,
                   eps_abs=1e-5, eps_rel=1e-5, max_iter=200)
        solve_time = time.perf_counter() - t0

        if prob.status == 'optimal':
            u_safe = u.value
            modified = np.linalg.norm(u_safe - u_des) > 1e-4
            return u_safe, solve_time, modified
        else:
            # Fallback: stop
            return np.zeros(2), solve_time, True


def run_demo():
    """Demonstrate CBF safety filter with trajectory simulation."""
    print("=" * 60)
    print("CBF QP Safety Filter - STARK RAIL Layer Demo")
    print("=" * 60)

    # Setup
    cbf = CBFSafetyFilter(workspace_bounds=(-1, 1, -1, 1), u_max=0.5, alpha=2.0)
    cbf.add_obstacle(0.3, 0.3, 0.2)
    cbf.add_obstacle(-0.2, -0.1, 0.15)
    cbf.add_obstacle(0.5, -0.3, 0.18)

    # Simulate trajectory
    x = np.array([-0.8, -0.8])  # start
    goal = np.array([0.8, 0.8])  # goal
    dt = 0.05
    trajectory_safe = [x.copy()]
    trajectory_unsafe = [x.copy()]
    solve_times = []
    modifications = 0

    x_unsafe = x.copy()

    print(f"\nStart: {x}, Goal: {goal}")
    print(f"Obstacles: {cbf.obstacles}")
    print(f"\nSimulating {200} steps...")

    for step in range(200):
        # Simple proportional controller (desired action)
        direction = goal - x
        dist = np.linalg.norm(direction)
        if dist < 0.02:
            break
        u_des = np.clip(direction / dist * 0.3, -0.5, 0.5)

        # CBF safety filter
        u_safe, solve_time, modified = cbf.filter_action(x, u_des)
        solve_times.append(solve_time)
        if modified:
            modifications += 1

        # Update safe trajectory
        x = x + u_safe * dt
        trajectory_safe.append(x.copy())

        # Unsafe trajectory (no safety filter)
        u_unsafe_dir = goal - x_unsafe
        u_unsafe_dist = np.linalg.norm(u_unsafe_dir)
        if u_unsafe_dist > 0.02:
            u_unsafe = np.clip(u_unsafe_dir / u_unsafe_dist * 0.3, -0.5, 0.5)
            x_unsafe = x_unsafe + u_unsafe * dt
        trajectory_unsafe.append(x_unsafe.copy())

    trajectory_safe = np.array(trajectory_safe)
    trajectory_unsafe = np.array(trajectory_unsafe)

    # Performance report
    solve_times_ms = np.array(solve_times) * 1000
    print(f"\n{'='*60}")
    print("PERFORMANCE REPORT")
    print(f"{'='*60}")
    print(f"Steps completed:    {len(trajectory_safe)}")
    print(f"Actions modified:   {modifications}/{len(solve_times)} ({100*modifications/max(len(solve_times),1):.1f}%)")
    print(f"QP solve time (ms): mean={solve_times_ms.mean():.3f}, "
          f"median={np.median(solve_times_ms):.3f}, "
          f"max={solve_times_ms.max():.3f}, "
          f"p99={np.percentile(solve_times_ms, 99):.3f}")
    print(f"Target < 1ms:       {'PASS' if np.percentile(solve_times_ms, 99) < 1.0 else 'FAIL'} "
          f"(p99 = {np.percentile(solve_times_ms, 99):.3f}ms)")

    # Check safety
    safe = True
    for pos in trajectory_safe:
        for obs in cbf.obstacles:
            if (pos[0] - obs[0]) ** 2 + (pos[1] - obs[1]) ** 2 < obs[2] ** 2:
                safe = False
                break
    print(f"Safety maintained:  {'PASS' if safe else 'FAIL'}")
    print(f"Reached goal:       {'PASS' if np.linalg.norm(trajectory_safe[-1] - goal) < 0.1 else 'FAIL'}")

    # Check unsafe trajectory collisions
    collisions = 0
    for pos in trajectory_unsafe:
        for obs in cbf.obstacles:
            if (pos[0] - obs[0]) ** 2 + (pos[1] - obs[1]) ** 2 < obs[2] ** 2:
                collisions += 1
                break
    print(f"Unsafe collisions:  {collisions} steps inside obstacles")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, title, traj in zip(
        axes,
        ['WITH CBF Safety Filter', 'WITHOUT Safety Filter (Unsafe)'],
        [trajectory_safe, trajectory_unsafe]
    ):
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Workspace
        ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, edgecolor='black', linewidth=2))

        # Obstacles
        for obs in cbf.obstacles:
            circle = Circle((obs[0], obs[1]), obs[2], color='red', alpha=0.4)
            ax.add_patch(circle)
            ax.add_patch(Circle((obs[0], obs[1]), obs[2], fill=False,
                               edgecolor='red', linewidth=2))

        # Trajectory
        ax.plot(traj[:, 0], traj[:, 1], 'b-', linewidth=1.5, alpha=0.7)
        ax.plot(traj[0, 0], traj[0, 1], 'go', markersize=12, label='Start')
        ax.plot(goal[0], goal[1], 'r*', markersize=15, label='Goal')
        ax.plot(traj[-1, 0], traj[-1, 1], 'bs', markersize=10, label='Final')
        ax.legend(fontsize=10)

    plt.tight_layout()
    save_path = '/Users/jsy/work/AI/feasibility_study/runs/cbf_safety_demo.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved: {save_path}")

    # Solve time distribution
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.hist(solve_times_ms, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    ax2.axvline(1.0, color='red', linestyle='--', linewidth=2, label='1ms target')
    ax2.axvline(solve_times_ms.mean(), color='green', linestyle='--', linewidth=2,
               label=f'Mean: {solve_times_ms.mean():.3f}ms')
    ax2.set_xlabel('Solve Time (ms)', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('CBF QP Solve Time Distribution', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    plt.tight_layout()
    save_path2 = '/Users/jsy/work/AI/feasibility_study/runs/cbf_solve_times.png'
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"Solve time plot saved: {save_path2}")

    return solve_times_ms


if __name__ == '__main__':
    run_demo()
