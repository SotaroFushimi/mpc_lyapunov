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


def train(cfg: Config, output_dir: str = "outputs", resume_from: str | None = None):
    """Top-level training entry. Dispatches between three paths:

    * mode='block'                                     -> _train_legacy (block γ/σ)
    * mode='receding', wrapper_output_format='compact' -> _train_legacy
                                                         (V1 receding-U)
    * mode='receding', wrapper_output_format='ctbab'   -> _train_receding_bab
                                                         (V2 + CT-BaB-style
                                                          verified loss /
                                                          rho_loss / PGD;
                                                          BaB hooks land in
                                                          Task 5)

    ``resume_from`` only takes effect on the receding-BaB path; other paths
    raise NotImplementedError when set.

    Returning ``(policy, lyapunov, dynamics)`` is preserved for both paths.
    """
    fmt = getattr(cfg, "wrapper_output_format", "compact")
    if cfg.mode == "receding" and fmt == "ctbab":
        return _train_receding_bab(cfg, output_dir, resume_from=resume_from)
    if resume_from is not None:
        raise NotImplementedError(
            "resume_from is only supported for mode='receding' + ctbab wrapper")
    return _train_legacy(cfg, output_dir)


def _train_legacy(cfg: Config, output_dir: str = "outputs"):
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


def _train_receding_bab(cfg: Config, output_dir: str = "outputs",
                        resume_from: str | None = None):
    """Receding-U with CT-BaB-style verified loss + PGD attacker.

    Pipeline per training step (mirrors ``CT-BaB/train.py:train_step``):

      1. rho_loss on uniform samples in ``rho_size * ROI``
      2. Verified loss: BoundedTensor at box midpoint -> CROWN ub
      3. Empirical loss: PGD adversaries inside (x_L, x_U)
      4. total = w_v * verified.mean + w_e * empirical.mean + w_rho * rho

    The dataset is the InputDomainDataset pool tessellated over the ROI.
    Task 4 keeps the pool **static** (initial tessellation only); Task 5
    will add the input_split call after each epoch to refine unsafe sub-
    boxes.
    """
    from auto_LiRPA import BoundedTensor, PerturbationLpNorm

    from loss import RecedingHorizonULossV2
    from dataset import prepare_dataset, get_data_loader
    from bound_utils import get_bounds
    from attack import PGD
    from split import input_split

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"[receding-bab] device={device}, output_dir={output_dir}")

    # --- models ---
    policy, lyapunov, dynamics, wrapper = build_models(cfg, device)
    bounded_model = create_bounded_model(wrapper, cfg.state_dim, device)

    # --- loss & PGD ---
    loss_fn = RecedingHorizonULossV2(
        valid_lower=cfg.state_lower, valid_upper=cfg.state_upper,
        rho=cfg.rho, rho_size=cfg.rho_size, rho_ratio=cfg.rho_ratio,
        margin=cfg.margin, epsilon_inner=cfg.epsilon_inner,
        kappa=cfg.kappa, x_dim=cfg.state_dim,
    ).to(device)
    pgd = PGD(
        model=wrapper, loss_func=loss_fn,
        alpha=cfg.pgd_alpha,
        restarts=cfg.pgd_restarts, steps=cfg.pgd_steps,
    )

    # --- dataset (input-box pool over the ROI) ---
    dataset = prepare_dataset(
        lower_limit=cfg.state_lower, upper_limit=cfg.state_upper,
        hole_size=cfg.hole_size, max_init_size=cfg.max_init_size,
    )

    # --- optimizer / scheduler ---
    # Param groups: sigma on its own LR multiplier + weight decay.
    # wrapper.named_parameters() recurses through self.policy, self.lyapunov,
    # and the sigma params owned directly by RecedingU_Wrapper. dynamics has
    # buffers only (no parameters), so this single sweep covers everything.
    sigma_param_names = ("sigma_raw", "gamma_logit", "sigma_deltas")
    sigma_params, base_params = [], []
    for name, p in wrapper.named_parameters():
        if not p.requires_grad:
            continue
        if any(tag in name for tag in sigma_param_names):
            sigma_params.append(p)
        else:
            base_params.append(p)
    params = base_params + sigma_params  # for grad_clip below
    param_groups = [{"params": base_params, "lr": cfg.lr}]
    if sigma_params:
        param_groups.append({
            "params": sigma_params,
            "lr": cfg.lr * cfg.sigma_lr_multiplier,
            "weight_decay": cfg.sigma_l2,
        })
        print(f"[receding-bab] sigma param group: "
              f"{sum(p.numel() for p in sigma_params)} params, "
              f"lr={cfg.lr * cfg.sigma_lr_multiplier}, "
              f"weight_decay={cfg.sigma_l2}")
    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1),
    )

    # --- ROI sampling helpers (rho_loss uniform box) ---
    state_lo = torch.as_tensor(cfg.state_lower, dtype=torch.float32, device=device)
    state_hi = torch.as_tensor(cfg.state_upper, dtype=torch.float32, device=device)
    box_center = (state_hi + state_lo) / 2
    box_radius = (state_hi - state_lo) / 2

    # --- logging ---
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    print(f"[receding-bab] dataset size={len(dataset)}, "
          f"epochs={cfg.epochs}, batch_size={cfg.batch_size}, "
          f"sigma={list(cfg.sigma_weights)}, kappa={cfg.kappa}, "
          f"eps={cfg.epsilon_inner}, rho={cfg.rho}")

    start_epoch = 1
    if resume_from is not None:
        st = torch.load(resume_from, map_location=device, weights_only=False)
        policy.load_state_dict(st["policy"])
        lyapunov.load_state_dict(st["lyapunov"])
        if "optimizer" in st:
            optimizer.load_state_dict(st["optimizer"])
        start_epoch = int(st.get("epoch", 0)) + 1
        # Cosine scheduler tracks epoch index; advance it to match.
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"[receding-bab] resumed from {resume_from}: "
              f"start_epoch={start_epoch} (dataset pool restarts fresh; "
              f"original split history is not persisted)")

    step = 0
    sigma_freeze_until = int(cfg.epochs * cfg.sigma_freeze_until_epoch_ratio)
    for epoch in range(start_epoch, cfg.epochs + 1):
        # Sigma freeze schedule: freeze sigma for first floor(ratio*epochs) epochs
        # so V and pi reach a stable shape before sigma adapts.
        if sigma_params:
            freeze = epoch <= sigma_freeze_until
            for p in sigma_params:
                p.requires_grad_(not freeze)
        loader = get_data_loader(
            dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=0,
        )

        last_loss = last_loss_v = last_loss_e = last_loss_rho = 0.0
        last_loss_cons = 0.0
        last_n_safe = last_n_in = 0
        epoch_n_unsafe_split = 0
        do_split = (
            epoch >= cfg.bab_split_start_epoch
            and (cfg.bab_split_end_epoch < 0
                 or epoch <= cfg.bab_split_end_epoch)
            and (epoch % cfg.bab_split_interval == 0)
        )
        for x_L_cpu, x_U_cpu, idx_cpu in loader:
            step += 1
            x_L = x_L_cpu.to(device)
            x_U = x_U_cpu.to(device)

            # 1) rho_loss on uniform samples
            x_rho = ((torch.rand(cfg.batch_size, cfg.state_dim, device=device)
                      * 2 - 1) * cfg.rho_size * box_radius + box_center)
            out_rho = wrapper(x_rho)
            ret_rho = loss_fn("rho", y=out_rho)

            # 2) Verified loss on (x_L, x_U)
            x_M = (x_L + x_U) / 2
            x_ptb = BoundedTensor(x_M, PerturbationLpNorm(x_L=x_L, x_U=x_U))
            output_M = bounded_model(x_ptb)
            ub = get_bounds(bounded_model, bound_method=cfg.bound_method)
            ret_ver = loss_fn("verified", y=ub, y_M=output_M)

            # 3) Empirical loss on PGD adversaries
            x_adv = pgd.attack(x_L, x_U)
            out_adv = wrapper(x_adv)
            out_adv = out_adv.view(
                x_L.shape[0], -1, out_adv.shape[-1],
            )                                                  # (B, restarts*adv_dim, out)
            ret_emp = loss_fn("empirical", y=out_adv)

            # 4) Chunk-consistency regularizer (Task 6, training-only)
            if cfg.chunk_consistency_weight > 0.0:
                residuals = wrapper.compute_chunk_residuals(x_M)
                loss_cons = loss_fn.consistency_loss(residuals)
            else:
                loss_cons = torch.tensor(0.0, device=device)

            # Aggregate
            in_v = ret_ver["inside"]
            in_e = ret_emp["inside"]
            loss_v = (ret_ver["loss"][in_v].mean()
                      if in_v.any() else
                      torch.tensor(0.0, device=device))
            loss_e = (ret_emp["loss"][in_e].mean()
                      if in_e.any() else
                      torch.tensor(0.0, device=device))
            loss_rho_v = ret_rho["loss"]

            loss = (cfg.w_verified * loss_v
                    + cfg.w_empirical * loss_e
                    + cfg.w_rho * cfg.rho_penalty * loss_rho_v
                    + cfg.chunk_consistency_weight * loss_cons)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            optimizer.step()

            # ----- training-time BaB ----------------------------------- #
            # Queue input-domain splits for unsafe in-band rows. Splits
            # are accumulated across the whole epoch and realised by a
            # single dataset.commit_split() at epoch end (mirrors
            # CT-BaB/train.py: line 320-336 + 355-356).
            if do_split:
                unsafe = (~ret_ver["safe"]) & ret_ver["inside"]
                if unsafe.any():
                    cap = (cfg.bab_max_num_domains - len(dataset)
                           - dataset.pending_domains)
                    schedule = getattr(cfg, "bab_split_schedule", None)
                    per_epoch_cap = -1
                    matched = False
                    if schedule:
                        # schedule = sorted list of (end_epoch, cap_per_epoch).
                        # Use the cap of the first phase whose end_epoch >= epoch.
                        for end_e, cap_e in schedule:
                            if epoch <= end_e:
                                per_epoch_cap = cap_e
                                matched = True
                                break
                    elif (cfg.bab_split_warmup_epochs > 0
                          and epoch <= cfg.bab_split_warmup_epochs
                          and cfg.bab_split_warmup_per_epoch > 0):
                        per_epoch_cap = cfg.bab_split_warmup_per_epoch
                        matched = True
                    if not matched:
                        if cfg.bab_max_splits_per_epoch > 0:
                            per_epoch_cap = cfg.bab_max_splits_per_epoch
                        else:
                            per_epoch_cap = -1
                    if per_epoch_cap > 0:
                        cap = min(cap, per_epoch_cap - epoch_n_unsafe_split)
                    n_split = min(int(unsafe.sum().item()), cap)
                    if n_split > 0:
                        idx_dev = idx_cpu.to(device)
                        # Worst-N pick under cap saturation: rank unsafe rows
                        # by ret_ver["loss"] (= violation_V + violation_next
                        # for in-band rows) descending so the largest
                        # violations split first.
                        unsafe_idx = unsafe.nonzero(as_tuple=True)[0]
                        scores = ret_ver["loss"][unsafe_idx]
                        order = torch.argsort(scores, descending=True)
                        unsafe_pos = unsafe_idx[order[:n_split]]
                        mask = torch.zeros_like(unsafe)
                        mask[unsafe_pos] = True
                        input_split(
                            dataset, x_L=x_L, x_U=x_U, idx=idx_dev,
                            model=bounded_model, loss_func=loss_fn,
                            unsafe=mask,
                            split_max_bf_domains=cfg.split_max_bf_domains,
                            split_loss=cfg.split_loss,
                            split_batch_size=cfg.split_batch_size,
                            batch_size=cfg.batch_size,
                            bound_method=cfg.bound_method,
                        )
                        epoch_n_unsafe_split += n_split

            last_loss = loss.item()
            last_loss_v = loss_v.item()
            last_loss_e = loss_e.item()
            last_loss_rho = loss_rho_v.item()
            last_loss_cons = loss_cons.item()
            last_n_in = int(in_v.sum().item())
            last_n_safe = int(ret_ver["safe"][in_v].sum().item()) if in_v.any() else 0

        # Realise queued splits before next epoch's data_loader is built.
        # CT-BaB calls this in the for/else block; we use an unconditional
        # call because pending_domains == 0 makes commit_split a no-op.
        dataset.commit_split()

        scheduler.step()

        if epoch % cfg.log_interval == 0:
            print(f"[Epoch {epoch:4d}] loss={last_loss:.4f}  "
                  f"ver={last_loss_v:.4f}  emp={last_loss_e:.4f}  "
                  f"rho={last_loss_rho:.4f}  cons={last_loss_cons:.4f}  "
                  f"in_band(ver)={last_n_in}/{cfg.batch_size}  "
                  f"ver_safe={last_n_safe}/{max(last_n_in, 1)}  "
                  f"pool={len(dataset)}  split={epoch_n_unsafe_split}")
            writer.add_scalar("loss/total", last_loss, epoch)
            writer.add_scalar("loss/verified", last_loss_v, epoch)
            writer.add_scalar("loss/empirical", last_loss_e, epoch)
            writer.add_scalar("loss/rho", last_loss_rho, epoch)
            writer.add_scalar("loss/consistency", last_loss_cons, epoch)
            writer.add_scalar("metric/pool_size", len(dataset), epoch)
            writer.add_scalar("metric/splits_per_epoch", epoch_n_unsafe_split, epoch)
            if last_n_in > 0:
                writer.add_scalar(
                    "metric/ver_safe_ratio", last_n_safe / last_n_in, epoch,
                )
            if hasattr(wrapper, "sigma"):
                with torch.no_grad():
                    sig_now = wrapper.sigma.detach().cpu().tolist()
                sig_str = ",".join(f"{s:.4f}" for s in sig_now)
                writer.add_text("sigma/values", sig_str, epoch)
                for kk, s in enumerate(sig_now):
                    writer.add_scalar(f"sigma/k{kk+1}", s, epoch)

        if epoch % cfg.save_interval == 0:
            ckpt_dir = os.path.join(output_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save({
                "epoch": epoch, "step": step,
                "policy": policy.state_dict(),
                "lyapunov": lyapunov.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg,
            }, os.path.join(ckpt_dir, f"ckpt_epoch{epoch}.pt"))

    writer.close()
    os.makedirs(output_dir, exist_ok=True)
    torch.save({
        "policy": policy.state_dict(),
        "lyapunov": lyapunov.state_dict(),
        "config": cfg,
    }, os.path.join(output_dir, "final_model.pt"))
    print(f"[receding-bab] done; final model -> "
          f"{os.path.join(output_dir, 'final_model.pt')}")
    return policy, lyapunov, dynamics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dir", dest="output_dir", type=str, default="outputs",
                        help="Output directory for checkpoints, logs, and final model")
    parser.add_argument("--use_taylor", action="store_true",
                        help="Use Taylor linearized rollout in V_cand loop")
    parser.add_argument("--taylor_anchor", choices=["x_t", "per_step"],
                        default=None)
    parser.add_argument("--taylor_quadratic_residual",
                        choices=["true", "false"], default=None)
    parser.add_argument("--sigma_trainable", action="store_true")
    parser.add_argument("--sigma_param_form",
                        choices=["free", "gamma", "monotone"], default=None)
    parser.add_argument("--sigma_lr_mul", type=float, default=None)
    parser.add_argument("--sigma_l2", type=float, default=None)
    parser.add_argument("--sigma_freeze_ratio", type=float, default=None)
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
    if args.use_taylor:
        cfg.use_taylor = True
    if args.taylor_anchor is not None:
        cfg.taylor_anchor = args.taylor_anchor
    if args.taylor_quadratic_residual is not None:
        cfg.taylor_include_quadratic_residual = (
            args.taylor_quadratic_residual == "true"
        )
    if args.sigma_trainable:
        cfg.sigma_trainable = True
    if args.sigma_param_form is not None:
        cfg.sigma_param_form = args.sigma_param_form
    if args.sigma_lr_mul is not None:
        cfg.sigma_lr_multiplier = args.sigma_lr_mul
    if args.sigma_l2 is not None:
        cfg.sigma_l2 = args.sigma_l2
    if args.sigma_freeze_ratio is not None:
        cfg.sigma_freeze_until_epoch_ratio = args.sigma_freeze_ratio

    train(cfg, output_dir=args.output_dir)
