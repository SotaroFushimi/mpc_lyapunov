"""Single source of truth: small-torque inverted pendulum benchmark parameters.

These values are imported by `method1_ctbab.py` (which uses them only to
sanity-check that CT-BaB's `pendulum_small_torque.yaml` has not drifted)
and by `method2_mpc_chunked.py` (which configures the MPC chunked method
to operate on identical physics and the same ROI grid).

Source of truth:
- Physics:  CT-BaB/models/control.py:get_dynamics("pendulum_small_torque")
            -> PendulumDynamics(max_u=0.75) wrapped with dt=0.05 ExplicitEuler
- ROI:      CT-BaB/configs/pendulum_small_torque.yaml
            -> lower_limit=[-12, -12], upper_limit=[12, 12]
- Lyapunov / controller capacities: same yaml above.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class PendulumParams:
    """Locked physics, ROI, and ROA-grid spec for the benchmark."""

    # Physics
    mass: float = 0.15
    length: float = 0.5
    damping: float = 0.1
    gravity: float = 9.81
    dt: float = 0.05
    max_torque: float = 0.75   # small-torque variant

    # ROI (state-space domain on which CT-BaB / MPC verify)
    state_lower: Tuple[float, float] = (-12.0, -12.0)
    state_upper: Tuple[float, float] = (12.0, 12.0)

    # ROA grid spec (used by both overlay_roa.py and per-method export)
    roa_grid_resolution: int = 200

    # Capacities held fixed across methods so neither benefits from
    # extra parameters. These match CT-BaB's pendulum_small_torque.yaml.
    controller_depth: int = 4
    controller_width: int = 8
    controller_activation: str = "relu"
    lyapunov_depth: int = 4
    lyapunov_width: Tuple[int, int, int] = (16, 16, 8)
    lyapunov_R_rows: int = 3
    lyapunov_eps: float = 0.01
    lyapunov_activation: str = "leaky_relu"
    lyapunov_psd_form: str = "L1"

    @property
    def state_dim(self) -> int:
        return 2

    @property
    def action_dim(self) -> int:
        return 1


# Module-level singleton so both drivers import the *same* object.
PARAMS = PendulumParams()


def assert_consistent_with_ctbab_yaml(yaml_path: str) -> None:
    """Sanity-check that PARAMS matches CT-BaB's pendulum_small_torque yaml.

    Reads the yaml and asserts the relevant fields agree. Raises ValueError
    on any mismatch — this is the first thing every driver should call.
    """
    import yaml

    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    expected = {
        "lower_limit": list(PARAMS.state_lower),
        "upper_limit": list(PARAMS.state_upper),
        "controller_depth": PARAMS.controller_depth,
        "controller_width": PARAMS.controller_width,
        "lyapunov_R_rows": PARAMS.lyapunov_R_rows,
        "lyapunov_depth": PARAMS.lyapunov_depth,
        "lyapunov_width": list(PARAMS.lyapunov_width),
        "lyapunov_eps": PARAMS.lyapunov_eps,
        "lyapunov_act": PARAMS.lyapunov_activation,
        "lyapunov_psd_form": PARAMS.lyapunov_psd_form,
    }
    mismatches = []
    for key, want in expected.items():
        got = cfg.get(key)
        if got != want:
            mismatches.append(f"  {key}: yaml={got!r}, expected={want!r}")
    if mismatches:
        raise ValueError(
            f"PendulumParams drift relative to {yaml_path}:\n"
            + "\n".join(mismatches)
        )
