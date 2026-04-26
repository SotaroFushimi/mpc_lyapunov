"""
Evaluation & ROA (Region of Attraction) visualization.

Computes the multi-step decrease condition F(x) on a dense grid over
the state space and plots:
  1. V(x) level sets
  2. F(x) heatmap (green = verified stable, red = violation)
  3. ROA boundary: {x : V(x) <= rho  AND  F(x) < 0}
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from config import Config
from verifier import CTBaB_Wrapper, build_models


def make_grid(cfg: Config, device: torch.device):
    """Create a 2D grid over the state space."""
    theta = torch.linspace(cfg.state_lower[0], cfg.state_upper[0],
                           cfg.grid_resolution, device=device)
    theta_dot = torch.linspace(cfg.state_lower[1], cfg.state_upper[1],
                               cfg.grid_resolution, device=device)
    grid_theta, grid_theta_dot = torch.meshgrid(theta, theta_dot, indexing="ij")
    x_grid = torch.stack([grid_theta.reshape(-1), grid_theta_dot.reshape(-1)], dim=-1)
    return x_grid, grid_theta.cpu().numpy(), grid_theta_dot.cpu().numpy()


@torch.no_grad()
def evaluate_grid(wrapper: CTBaB_Wrapper,
                  x_grid: torch.Tensor, batch_size: int = 4096):
    """Evaluate F(x) and V(x) on the grid in batches."""
    F_vals = []
    V_vals = []
    n = x_grid.shape[0]
    for i in range(0, n, batch_size):
        x_batch = x_grid[i:i + batch_size]
        out = wrapper(x_batch)
        F_vals.append(out[:, 0])
        V_vals.append(out[:, 1])
    return torch.cat(F_vals), torch.cat(V_vals)


def plot_roa(cfg: Config, wrapper: CTBaB_Wrapper,
             save_dir: str = "outputs/figures"):
    """Generate the ROA visualization."""
    os.makedirs(save_dir, exist_ok=True)
    device = next(wrapper.parameters()).device

    x_grid, grid_theta, grid_theta_dot = make_grid(cfg, device)
    F_vals, V_vals = evaluate_grid(wrapper, x_grid)

    res = cfg.grid_resolution
    F_grid = F_vals.cpu().numpy().reshape(res, res)
    V_grid = V_vals.cpu().numpy().reshape(res, res)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- V(x) level sets ---
    ax = axes[0]
    cs = ax.contourf(grid_theta, grid_theta_dot, V_grid, levels=50, cmap="viridis")
    ax.contour(grid_theta, grid_theta_dot, V_grid, levels=[cfg.rho],
               colors="red", linewidths=2, linestyles="--")
    plt.colorbar(cs, ax=ax, label="V(x)")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$\dot{\theta}$")
    ax.set_title(f"Lyapunov V(x),  rho={cfg.rho}")

    # --- F(x) heatmap ---
    ax = axes[1]
    vmax = max(abs(F_grid.min()), abs(F_grid.max()), 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cs2 = ax.contourf(grid_theta, grid_theta_dot, F_grid, levels=50,
                       cmap="RdYlGn_r", norm=norm)
    ax.contour(grid_theta, grid_theta_dot, F_grid, levels=[0.0],
               colors="black", linewidths=2)
    ax.contour(grid_theta, grid_theta_dot, V_grid, levels=[cfg.rho],
               colors="red", linewidths=2, linestyles="--")
    plt.colorbar(cs2, ax=ax, label="F(x)")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$\dot{\theta}$")
    ax.set_title("Decrease F(x) (green=stable)")

    # --- ROA (binary) ---
    ax = axes[2]
    roa = ((F_grid < 0) & (V_grid <= cfg.rho)).astype(float)
    ax.contourf(grid_theta, grid_theta_dot, roa, levels=[0.5, 1.5],
                colors=["#2ecc71"], alpha=0.6)
    ax.contour(grid_theta, grid_theta_dot, V_grid, levels=[cfg.rho],
               colors="red", linewidths=2, linestyles="--")
    ax.contourf(grid_theta, grid_theta_dot, 1.0 - roa, levels=[0.5, 1.5],
                colors=["#e74c3c"], alpha=0.2)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$\dot{\theta}$")
    ax.set_title(f"ROA (green region, m={cfg.horizon} steps)")
    ax.plot(0, 0, "k*", markersize=12, label="Equilibrium")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "roa_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved ROA plot to {path}")

    # Print statistics
    inside_mask = V_grid <= cfg.rho
    if inside_mask.any():
        roa_ratio = roa[inside_mask].mean()
        print(f"ROA coverage (F<0 within V<=rho): {roa_ratio*100:.1f}%")
        print(f"Max F(x) inside sublevel set: {F_grid[inside_mask].max():.6f}")
        print(f"Mean F(x) inside sublevel set: {F_grid[inside_mask].mean():.6f}")


def simulate_trajectory(wrapper: CTBaB_Wrapper, x0: torch.Tensor,
                        n_receding: int = 50, save_dir: str = "outputs/figures"):
    """Simulate closed-loop trajectory using receding-horizon policy."""
    os.makedirs(save_dir, exist_ok=True)
    device = next(wrapper.parameters()).device
    x0 = x0.to(device)

    xs = [x0.cpu().numpy()]
    x = x0.unsqueeze(0)

    with torch.no_grad():
        for _ in range(n_receding):
            u_flat = wrapper.policy(x)
            # Apply first action only (receding horizon)
            u_0 = u_flat[:, :wrapper.action_dim]
            x_next = wrapper.dynamics.step(x, u_0)
            xs.append(x_next.squeeze(0).cpu().numpy())
            x = x_next

    xs = np.array(xs)  # (T+1, 2)

    # Unique filename per initial condition
    tag = f"x0_{x0[0].item():.2f}_{x0[1].item():.2f}".replace("-", "m").replace(".", "p")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    t = np.arange(len(xs))

    axes[0].plot(t, xs[:, 0], "b-", label=r"$\theta$")
    axes[0].plot(t, xs[:, 1], "r-", label=r"$\dot{\theta}$")
    axes[0].axhline(0, color="k", linestyle="--", alpha=0.3)
    axes[0].set_xlabel("Time step")
    axes[0].set_ylabel("State")
    axes[0].legend()
    axes[0].set_title(f"Trajectory from x0=[{x0[0]:.2f}, {x0[1]:.2f}]")

    axes[1].plot(xs[:, 0], xs[:, 1], "b.-", alpha=0.7)
    axes[1].plot(xs[0, 0], xs[0, 1], "ro", markersize=10, label="Start")
    axes[1].plot(0, 0, "k*", markersize=12, label="Equilibrium")
    axes[1].set_xlabel(r"$\theta$")
    axes[1].set_ylabel(r"$\dot{\theta}$")
    axes[1].legend()
    axes[1].set_title("Phase portrait")

    plt.tight_layout()
    path = os.path.join(save_dir, f"trajectory_{tag}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved trajectory plot to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/final_model.pt")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]

    policy, lyapunov, dynamics, wrapper = build_models(cfg, device)
    policy.load_state_dict(ckpt["policy"])
    lyapunov.load_state_dict(ckpt["lyapunov"])
    wrapper.eval()

    # ROA plot
    plot_roa(cfg, wrapper)

    # Trajectory simulation from a few initial conditions
    for x0 in [torch.tensor([0.5, 0.0]), torch.tensor([-0.3, 1.0]),
               torch.tensor([0.8, -1.5])]:
        simulate_trajectory(wrapper, x0)


if __name__ == "__main__":
    main()
