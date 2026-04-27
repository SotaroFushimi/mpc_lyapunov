"""PGD adversarial attacks.

Two implementations live here:

* ``pgd_attack`` (function, legacy): single output column F. Used by the
  block / receding-compact training paths. Kept for backward compatibility
  with the existing M2-geom / M2-σ / M2′(no-BaB) runs.

* ``PGD`` (class, CT-BaB style): finds adversaries for every violation
  output column independently (one restart axis per channel) using
  ``loss_func.get_adv_loss``. Used by the receding-ctbab training path
  introduced in PLAN_RECEDING_U_BAB.md Task 4.
"""

import torch


def pgd_attack(wrapper, x_L: torch.Tensor, x_U: torch.Tensor,
               steps: int = 50, restarts: int = 5) -> torch.Tensor:
    """
    PGD attack to find states maximizing F(x) (the decrease condition).

    Args:
        wrapper:  CTBaB_Wrapper module.
        x_L, x_U: (batch, state_dim) bounds.
        steps:    Number of PGD steps.
        restarts: Number of random restarts.
    Returns:
        best_x: (batch, state_dim) adversarial states.
    """
    best_x = None
    best_val = None

    for _ in range(restarts):
        x = x_L + (x_U - x_L) * torch.rand_like(x_L)
        x.requires_grad_(True)

        for _ in range(steps):
            out = wrapper(x)
            F_val = out[:, 0]
            loss = F_val.sum()
            loss.backward()

            with torch.no_grad():
                step_size = (x_U - x_L) / (steps * 2)
                x = x + step_size * x.grad.sign()
                x = torch.max(torch.min(x, x_U), x_L)
            x = x.detach().requires_grad_(True)

        with torch.no_grad():
            out = wrapper(x)
            F_val = out[:, 0]
            if best_val is None:
                best_val = F_val
                best_x = x.detach()
            else:
                improved = F_val > best_val
                best_val = torch.where(improved, F_val, best_val)
                best_x = torch.where(improved.unsqueeze(-1), x.detach(), best_x)

    return best_x


class PGD:
    """CT-BaB-style PGD attacker for the multi-channel ctbab output.

    Direct port of ``CT-BaB/attack.py``. Maintains one adversarial restart
    axis per violation channel (``adv_dim``); each channel's adversary
    optimises its own column of the wrapper output independently. The
    ``loss_func.get_adv_loss`` does the per-channel diagonal extraction
    and the eps-band remapping (see ``loss.py:RecedingHorizonULossV2``).

    Attack output shape: ``(batch * restarts * adv_dim, x_dim)``. The
    consumer (``train.py`` receding-ctbab path) reshapes to
    ``(batch, restarts*adv_dim, x_dim)`` before passing to
    ``loss_func("empirical", y=...)``.

    Parameters
    ----------
    model:
        Either the raw wrapper or its ``BoundedModule`` — we just call
        ``model(x)``. Using the raw wrapper avoids storing CROWN bound
        traces during attack, saving memory.
    loss_func:
        Loss object exposing ``.get_adv_loss(y)`` and ``.adv_dim``.
    alpha:
        Step size as a fraction of the box half-width. CT-BaB default
        is 0.1 → step = 0.05 * (x_U - x_L).
    restarts:
        Number of independent random restarts per attack.
    steps:
        Number of PGD iterations per restart.
    """

    def __init__(self, model, loss_func, alpha: float = 0.1,
                 restarts: int = 1, steps: int = 20):
        self.model = model
        self.loss_func = loss_func
        self.alpha = alpha
        self.restarts = restarts
        self.steps = steps

    def attack(self, x_L: torch.Tensor, x_U: torch.Tensor,
               loss_func=None) -> torch.Tensor:
        if loss_func is None:
            loss_func = self.loss_func.get_adv_loss
            adv_dim = self.loss_func.adv_dim
        else:
            adv_dim = 1

        # Freeze model parameters for the attack pass
        grad_status = {}
        for p in self.model.parameters():
            grad_status[p] = p.requires_grad
            p.requires_grad_(False)

        batch_size = x_L.shape[0]
        x_L_ = x_L.unsqueeze(1).unsqueeze(1).expand(
            batch_size, self.restarts, adv_dim, -1,
        )
        x_U_ = x_U.unsqueeze(1).unsqueeze(1).expand(
            batch_size, self.restarts, adv_dim, -1,
        )
        x = (x_L_ + torch.rand_like(x_L_) * (x_U_ - x_L_)).requires_grad_()
        alpha = (x_U_ - x_L_) / 2 * self.alpha

        for _ in range(self.steps):
            y = self.model(x.view(-1, x.shape[-1]))
            loss = loss_func(y).mean()
            loss.backward()
            grad = x.grad.detach()
            x.data = x + alpha * torch.sign(grad)
            x.data = torch.max(x_L_, torch.min(x, x_U_))
            x.grad.zero_()

        x_adv = x.detach().view(-1, x.shape[-1])

        # Restore parameter requires_grad / clear residual grads
        for p in self.model.parameters():
            p.requires_grad_(grad_status[p])
            p.grad = None

        return x_adv
