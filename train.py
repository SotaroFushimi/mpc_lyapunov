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
    """Compute empirical Lyapunov-decrease loss on given states.

    Returns (loss_dict, V_0). Dispatches on cfg.mode:
      "block":     single chunk -> MultiStepLyapunovLoss.empirical_loss
      "receding":  two chunks   -> RecedingHorizonULoss.empirical_loss
    """
    mode = getattr(cfg, "mode", "block")
    u_flat_1 = policy(x)
    traj1 = rollout(dynamics, x, u_flat_1,
                    action_dim=cfg.action_dim, horizon=cfg.horizon)
    V_chunk1 = torch.stack([lyapunov(xk) for xk in traj1], dim=1)  # (B, m+1, 1)

    if mode == "block":
        ret = loss_fn.empirical_loss(V_chunk1)
        return ret, V_chunk1[:, 0, :]
    elif mode == "receding":
        x_tp1 = traj1[1]
        u_flat_2 = policy(x_tp1)
        traj2 = rollout(dynamics, x_tp1, u_flat_2,
                        action_dim=cfg.action_dim, horizon=cfg.horizon)
        V_chunk2 = torch.stack([lyapunov(xk) for xk in traj2], dim=1)
        ret = loss_fn.empirical_loss(V_chunk1, V_chunk2)
        return ret, V_chunk1[:, 0, :]
    else:
        raise ValueError(f"unknown cfg.mode={mode!r}")


def train(cfg: Config, output_dir: str = "outputs"):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")

    # --- Build models (single factory) ---
    policy, lyapunov, dynamics, wrapper = build_models(cfg, device)

    # BoundedModule for verification
    bounded_model = create_bounded_model(wrapper, cfg.state_dim, device)

    # Loss & optimizer (dispatched on cfg.mode)
    mode = getattr(cfg, "mode", "block")
    if mode == "block":
        loss_fn = MultiStepLyapunovLoss(
            gamma=cfg.gamma, kappa=cfg.kappa, rho=cfg.rho,
            sigma_weights=getattr(cfg, "sigma_weights", None),
            alpha=getattr(cfg, "alpha", 0.02),
        )
    elif mode == "receding":
        from loss import RecedingHorizonULoss
        sigma = getattr(cfg, "sigma_weights", None)
        if sigma is None:
            raise ValueError("mode='receding' requires cfg.sigma_weights")
        loss_fn = RecedingHorizonULoss(
            sigma_weights=sigma, kappa=cfg.kappa, rho=cfg.rho,
            epsilon_inner=getattr(cfg, "epsilon_inner", 0.05),
        )
    else:
        raise ValueError(f"unknown cfg.mode={mode!r}")
    params = list(policy.parameters()) + list(lyapunov.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # Logging
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    if mode == "receding":
        print(f"Training (receding-U) for {cfg.epochs} epochs, "
              f"horizon={cfg.horizon}, "
              f"sigma_weights={list(cfg.sigma_weights)}, kappa={cfg.kappa}, "
              f"epsilon_inner={cfg.epsilon_inner}")
    elif getattr(cfg, "sigma_weights", None) is not None:
        print(f"Training (block σ) for {cfg.epochs} epochs, "
              f"horizon={cfg.horizon}, "
              f"sigma_weights={list(cfg.sigma_weights)}, alpha={cfg.alpha}")
    else:
        print(f"Training (block γ) for {cfg.epochs} epochs, "
              f"horizon={cfg.horizon}, "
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
        if mode == "receding":
            # (P') only requires F<0 outside the eps-ball. Sub-regions whose
            # entire upper bound on V already lies in [eps, rho] keep
            # contributing; regions with ub_V0 <= eps are dropped because
            # decrease isn't required there. ub_V0 > eps is conservative:
            # it keeps any region that *might* contain a point with V>eps.
            inside_ver = inside_ver & (ub_V0 > cfg.epsilon_inner)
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
            # In receding mode, the dict has 'mask' (V in (eps, rho]); in block
            # mode, 'inside' (V <= rho). Both keys exist in receding mode -- 'mask'
            # is the certifying-band count which is the more informative number.
            inside_key = "mask" if "mask" in ret_emp else "inside"
            n_inside = int(ret_emp[inside_key].sum().item())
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
