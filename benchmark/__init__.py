"""Benchmark drivers for the two-method ROA comparison.

This package contains:
- `pendulum_params.py`: single source of truth for the small-torque
  inverted pendulum physics and ROI, shared by both method drivers.
- `method1_ctbab.py`: thin driver invoking CT-BaB single-step (m=1).
- `method2_mpc_chunked.py`: driver for the MPC-style chunked method (m=3).
- `overlay_roa.py`: reads both `roa_grid.npz` files, plots overlay.

See `IMPLEMENTATION_PLAN.md` for the full pipeline.
"""
