"""PGD adversarial attack for finding worst-case states."""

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
