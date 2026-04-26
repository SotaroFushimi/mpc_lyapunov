"""
Training loop: joint empirical + verified (CT-BaB) learning.

Two loss components are combined:
  1. Empirical loss -- sampled/adversarial points, fast, approximate.
  2. Verified loss -- auto_LiRPA upper bounds on F(x), sound but looser.
  3. Rho loss -- encourages sublevel set coverage.
"""

import os
import argparse
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from config import Config
from dynamics import rollout
from loss import MultiStepLyapunovLoss
from verifier import build_models, create_bounded_model, get_verified_bounds
from attack import pgd_attack


def sample_states(cfg: Config, batch_size: int, device: torch.device) -> torch.Tensor:
    """Uniformly sample states from the domain."""
    lower = torch.tensor(cfg.state_lower, device=device)
    upper = torch.tensor(cfg.state_upper, device=device)
    return lower + (upper - lower) * torch.rand(batch_size, cfg.state_dim, device=device)


def sample_subdomains(cfg: Config, batch_size: int, device: torch.device,
                      subdomain_ratio: float = 0.05):
    """Sample sub-regions [x_L, x_U] for verification."""
    lower = torch.tensor(cfg.state_lower, device=device)
    upper = torch.tensor(cfg.state_upper, device=device)
    half_width = (upper - lower) * subdomain_ratio / 2

    centers = sample_states(cfg, batch_size, device)
    x_L = torch.max(centers - half_width, lower.unsqueeze(0))
    x_U = torch.min(centers + half_width, upper.unsqueeze(0))
    return x_L, x_U


def compute_empirical_loss(policy, lyapunov, dynamics, loss_fn, x, cfg):
    """Compute empirical multi-step decrease loss on given states."""
    u_flat = policy(x)
    traj = rollout(dynamics, x, u_flat,
                   action_dim=cfg.action_dim, horizon=cfg.horizon)
    # Evaluate V at each trajectory point (list of tensors, no stack)
    V_list = [lyapunov(xk) for xk in traj]
    V_traj = torch.stack(V_list, dim=1)  # (batch, m+1, 1) — OK here, not in verifier
    return loss_fn.empirical_loss(V_traj), V_list[0]


def train(cfg: Config, output_dir: str = "outputs"):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")

    # --- Build models (single factory) ---
    policy, lyapunov, dynamics, wrapper = build_models(cfg, device)

    # BoundedModule for verification
    bounded_model = create_bounded_model(wrapper, cfg.state_dim, device)

    # Loss & optimizer
    loss_fn = MultiStepLyapunovLoss(gamma=cfg.gamma, kappa=cfg.kappa, rho=cfg.rho)
    params = list(policy.parameters()) + list(lyapunov.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # Logging
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    print(f"Training for {cfg.epochs} epochs, horizon={cfg.horizon}, "
          f"gamma={cfg.gamma}, kappa={cfg.kappa}")

    for epoch in range(1, cfg.epochs + 1):
        wrapper.train()

        # --- 1) Empirical loss on random samples ---
        x_sample = sample_states(cfg, cfg.batch_size, device)
        ret_emp, V_0 = compute_empirical_loss(
            policy, lyapunov, dynamics, loss_fn, x_sample, cfg)
        loss_emp = ret_emp["loss"]

        # --- 2) PGD adversarial loss ---
        x_L_pgd, x_U_pgd = sample_subdomains(cfg, cfg.batch_size // 4, device, 0.1)
        x_adv = pgd_attack(wrapper, x_L_pgd, x_U_pgd,
                           steps=cfg.pgd_steps, restarts=cfg.pgd_restarts)
        ret_adv, _ = compute_empirical_loss(
            policy, lyapunov, dynamics, loss_fn, x_adv, cfg)
        loss_adv = ret_adv["loss"]

        # --- 3) Verified (CROWN) loss ---
        x_L_ver, x_U_ver = sample_subdomains(cfg, cfg.batch_size // 4, device, 0.05)
        with torch.enable_grad():
            ub = get_verified_bounds(bounded_model, x_L_ver, x_U_ver,
                                    method=cfg.bound_method)
        ub_F = ub[:, 0]
        ub_V0 = ub[:, 1]
        inside_ver = ub_V0 <= cfg.rho
        loss_ver = (F.relu(ub_F) * inside_ver.float()).mean()

        # --- 4) Rho loss ---
        loss_rho = loss_fn.rho_loss(V_0)

        # --- Total ---
        loss = (cfg.w_empirical * (loss_emp + loss_adv)
                + cfg.w_verified * loss_ver
                + cfg.w_rho * loss_rho)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        # --- Logging ---
        if epoch % cfg.log_interval == 0:
            n_inside = ret_emp["inside"].sum().item()
            n_verified_safe = (ub_F[inside_ver] < 0).sum().item() if inside_ver.any() else 0
            n_inside_ver = inside_ver.sum().item()

            print(f"[Epoch {epoch:4d}] loss={loss.item():.4f}  "
                  f"emp={loss_emp.item():.4f}  adv={loss_adv.item():.4f}  "
                  f"ver={loss_ver.item():.4f}  rho={loss_rho.item():.4f}  "
                  f"inside={n_inside}/{cfg.batch_size}  "
                  f"verified_safe={n_verified_safe}/{max(n_inside_ver, 1)}")

            writer.add_scalar("loss/total", loss.item(), epoch)
            writer.add_scalar("loss/empirical", loss_emp.item(), epoch)
            writer.add_scalar("loss/adversarial", loss_adv.item(), epoch)
            writer.add_scalar("loss/verified", loss_ver.item(), epoch)
            writer.add_scalar("loss/rho", loss_rho.item(), epoch)
            writer.add_scalar("metric/inside_ratio", n_inside / cfg.batch_size, epoch)

        if epoch % cfg.save_interval == 0:
            ckpt_dir = os.path.join(output_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save({
                "epoch": epoch,
                "policy": policy.state_dict(),
                "lyapunov": lyapunov.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg,
            }, os.path.join(ckpt_dir, f"ckpt_epoch{epoch}.pt"))

    writer.close()
    print("Training complete.")

    # Save final
    os.makedirs(output_dir, exist_ok=True)
    torch.save({
        "policy": policy.state_dict(),
        "lyapunov": lyapunov.state_dict(),
        "config": cfg,
    }, os.path.join(output_dir, "final_model.pt"))

    return policy, lyapunov, dynamics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dir", dest="output_dir", type=str, default="outputs",
                        help="Output directory for checkpoints, logs, and final model")
    args = parser.parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.horizon is not None:
        cfg.horizon = args.horizon
    if args.gamma is not None:
        cfg.gamma = args.gamma
    if args.device is not None:
        cfg.device = args.device

    train(cfg, output_dir=args.output_dir)
