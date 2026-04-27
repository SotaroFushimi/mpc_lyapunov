"""Overlay ROA figure — primary deliverable adjudicating H2.

Reads `roa_grid.npz` from each method's run directory, plots the certified
ROA contours of CT-BaB (m=1) and MPC receding-U (m=3, P') on the same
(θ, θ̇) plane, and writes a `summary.json` tabulating ROA area and meta info.

Run after both `method1_ctbab.py` and the receding-U supervisor have produced
their grids:

    python -m mpc_lyapunov.benchmark.overlay_roa
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

_THIS = Path(__file__).resolve()
MPC_LYAPUNOV_DIR = _THIS.parent.parent
RUNS_DIR = MPC_LYAPUNOV_DIR / "benchmark" / "runs"
METHOD1_DIR = RUNS_DIR / "method1"
METHOD2_DIR = RUNS_DIR / "method2p_recedingU"
METHOD2_BAB_DIR = RUNS_DIR / "method2p_bab"


def _grid_meta(npz_path: Path) -> Dict:
    data = np.load(npz_path, allow_pickle=False)
    th = data["theta"]
    td = data["theta_dot"]
    mask = data["mask"].astype(bool)
    cell_area = float((th[-1] - th[0]) / (len(th) - 1)) * \
                float((td[-1] - td[0]) / (len(td) - 1))
    inside = (data["V_grid"] <= float(data["rho"])).sum()
    decrease = (data["F_grid"] < 0.0).sum()
    return {
        "method": str(data.get("method", "")),
        "rho": float(data["rho"]),
        "grid_shape": list(mask.shape),
        "verified_cells": int(mask.sum()),
        "verified_fraction_of_roi": float(mask.sum()) / mask.size,
        "V_le_rho_cells": int(inside),
        "F_lt_0_cells": int(decrease),
        "roa_area": float(mask.sum()) * cell_area,
        "theta_range": [float(th[0]), float(th[-1])],
        "theta_dot_range": [float(td[0]), float(td[-1])],
    }


def overlay(method1_npz: Path, method2_npz: Path, out_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d1 = np.load(method1_npz, allow_pickle=False)
    d2 = np.load(method2_npz, allow_pickle=False)

    # Sanity: both grids must share coordinates
    if not np.allclose(d1["theta"], d2["theta"]) or not np.allclose(d1["theta_dot"], d2["theta_dot"]):
        raise ValueError(
            "ROA grid coordinates differ between methods — they must be on the "
            "same (θ, θ̇) lattice for an overlay plot. Re-export with the same "
            "--resolution and same PARAMS."
        )

    th = d1["theta"]; td = d1["theta_dot"]
    TH, TD = np.meshgrid(th, td, indexing="ij")
    m1 = d1["mask"].astype(bool)
    m2 = d2["mask"].astype(bool)

    meta1 = _grid_meta(method1_npz)
    meta2 = _grid_meta(method2_npz)

    fig, ax = plt.subplots(figsize=(7.0, 6.5))

    # Filled translucent regions for visual overlap (method 1 = gray,
    # method 2 = blue)
    ax.contourf(TH, TD, m1.astype(int), levels=[0.5, 1.5],
                colors=["gray"], alpha=0.30)
    ax.contourf(TH, TD, m2.astype(int), levels=[0.5, 1.5],
                colors=["tab:blue"], alpha=0.30)

    # Boundary lines
    ax.contour(TH, TD, m1.astype(int), levels=[0.5],
               colors=["dimgray"], linewidths=1.6, linestyles="--")
    ax.contour(TH, TD, m2.astype(int), levels=[0.5],
               colors=["tab:blue"], linewidths=1.8)

    # Origin and ROI box
    ax.axhline(0, color="k", lw=0.4, alpha=0.4)
    ax.axvline(0, color="k", lw=0.4, alpha=0.4)
    ax.set_xlim(th[0], th[-1])
    ax.set_ylim(td[0], td[-1])
    ax.set_xlabel(r"$\theta$ (rad)")
    ax.set_ylabel(r"$\dot\theta$ (rad/s)")
    ax.set_title(
        f"Certified ROA on small-torque inverted pendulum\n"
        f"CT-BaB ($m{{=}}1$) area = {meta1['roa_area']:.3f}    |    "
        f"MPC receding-U ($m{{=}}3$, P') area = {meta2['roa_area']:.3f}"
    )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, fc="gray", alpha=0.30,
                       ec="dimgray", ls="--", lw=1.6,
                       label=f"CT-BaB (m=1):  area = {meta1['roa_area']:.3f}"),
        plt.Rectangle((0, 0), 1, 1, fc="tab:blue", alpha=0.30,
                       ec="tab:blue", lw=1.8,
                       label=f"MPC receding-U (m=3, P'):  area = {meta2['roa_area']:.3f}"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", framealpha=0.9)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "overlay_roa.png"
    out_pdf = out_dir / "overlay_roa.pdf"
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)

    summary = {
        "method1_ct_bab_m1": meta1,
        "method2p_mpc_recedingU_m3": meta2,
        "h2_satisfied": meta2["roa_area"] > meta1["roa_area"],
    }
    out_json = out_dir / "summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[overlay] wrote {out_png}", flush=True)
    print(f"[overlay] wrote {out_pdf}", flush=True)
    print(f"[overlay] wrote {out_json}", flush=True)
    print("[overlay] H2 (method 2 area > method 1 area):",
          summary["h2_satisfied"], flush=True)
    return out_png


def overlay3(method1_npz: Path, method2_npz: Path, method2_bab_npz: Path,
             out_dir: Path) -> Path:
    """3-way overlay: M1, M2′-no-BaB, M2′-BaB on the same lattice.

    Output:
      out_dir/overlay_roa_3way.{png,pdf}
      out_dir/summary_3way.json with all three meta entries and the two
      headline comparisons (BaB vs no-BaB, M2′-BaB vs M1).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d1 = np.load(method1_npz, allow_pickle=False)
    d2 = np.load(method2_npz, allow_pickle=False)
    d3 = np.load(method2_bab_npz, allow_pickle=False)

    for name, d in [("method2_no_bab", d2), ("method2_bab", d3)]:
        if not np.allclose(d1["theta"], d["theta"]) or \
           not np.allclose(d1["theta_dot"], d["theta_dot"]):
            raise ValueError(
                f"{name} grid coordinates differ from method1 — re-export "
                "with the same --resolution and same PARAMS."
            )

    th = d1["theta"]; td = d1["theta_dot"]
    TH, TD = np.meshgrid(th, td, indexing="ij")
    m1 = d1["mask"].astype(bool)
    m2 = d2["mask"].astype(bool)
    m3 = d3["mask"].astype(bool)

    meta1 = _grid_meta(method1_npz)
    meta2 = _grid_meta(method2_npz)
    meta3 = _grid_meta(method2_bab_npz)

    fig, ax = plt.subplots(figsize=(7.0, 6.5))

    # Filled translucent regions: M1 gray, M2′ blue, M2′-BaB orange
    ax.contourf(TH, TD, m1.astype(int), levels=[0.5, 1.5],
                colors=["gray"], alpha=0.25)
    ax.contourf(TH, TD, m2.astype(int), levels=[0.5, 1.5],
                colors=["tab:blue"], alpha=0.25)
    ax.contourf(TH, TD, m3.astype(int), levels=[0.5, 1.5],
                colors=["tab:orange"], alpha=0.30)

    ax.contour(TH, TD, m1.astype(int), levels=[0.5],
               colors=["dimgray"], linewidths=1.4, linestyles="--")
    ax.contour(TH, TD, m2.astype(int), levels=[0.5],
               colors=["tab:blue"], linewidths=1.6, linestyles=":")
    ax.contour(TH, TD, m3.astype(int), levels=[0.5],
               colors=["tab:orange"], linewidths=2.0)

    ax.axhline(0, color="k", lw=0.4, alpha=0.4)
    ax.axvline(0, color="k", lw=0.4, alpha=0.4)
    ax.set_xlim(th[0], th[-1])
    ax.set_ylim(td[0], td[-1])
    ax.set_xlabel(r"$\theta$ (rad)")
    ax.set_ylabel(r"$\dot\theta$ (rad/s)")
    ax.set_title(
        f"Certified ROA — small-torque inverted pendulum\n"
        f"M1 ($m{{=}}1$) {meta1['roa_area']:.3f}    |    "
        f"M2$'$ no-BaB {meta2['roa_area']:.3f}    |    "
        f"M2$'$ BaB {meta3['roa_area']:.3f}"
    )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, fc="gray", alpha=0.25,
                       ec="dimgray", ls="--", lw=1.4,
                       label=f"CT-BaB (m=1):  area = {meta1['roa_area']:.3f}"),
        plt.Rectangle((0, 0), 1, 1, fc="tab:blue", alpha=0.25,
                       ec="tab:blue", ls=":", lw=1.6,
                       label=f"M2$'$ no-BaB (m=3, P$'$):  area = {meta2['roa_area']:.3f}"),
        plt.Rectangle((0, 0), 1, 1, fc="tab:orange", alpha=0.30,
                       ec="tab:orange", lw=2.0,
                       label=f"M2$'$ BaB (m=3, P$'$):  area = {meta3['roa_area']:.3f}"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", framealpha=0.9)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "overlay_roa_3way.png"
    out_pdf = out_dir / "overlay_roa_3way.pdf"
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)

    summary = {
        "method1_ct_bab_m1": meta1,
        "method2p_mpc_recedingU_no_bab_m3": meta2,
        "method2p_mpc_recedingU_bab_m3": meta3,
        "bab_vs_no_bab_area_delta":
            meta3["roa_area"] - meta2["roa_area"],
        "bab_beats_m1": meta3["roa_area"] > meta1["roa_area"],
        "bab_beats_no_bab": meta3["roa_area"] > meta2["roa_area"],
    }
    out_json = out_dir / "summary_3way.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[overlay] wrote {out_png}", flush=True)
    print(f"[overlay] wrote {out_pdf}", flush=True)
    print(f"[overlay] wrote {out_json}", flush=True)
    print("[overlay] BaB beats no-BaB:", summary["bab_beats_no_bab"], flush=True)
    print("[overlay] BaB beats M1   :", summary["bab_beats_m1"], flush=True)
    return out_png


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method1", type=Path,
                   default=METHOD1_DIR / "roa_grid.npz")
    p.add_argument("--method2", type=Path,
                   default=METHOD2_DIR / "roa_grid.npz")
    p.add_argument("--method2_bab", type=Path,
                   default=METHOD2_BAB_DIR / "roa_grid.npz",
                   help="optional third grid; when present a 3-way overlay "
                        "is written to overlay_roa_3way.{png,pdf}")
    p.add_argument("--out_dir", type=Path, default=RUNS_DIR)
    args = p.parse_args()

    if not args.method1.exists():
        raise FileNotFoundError(
            f"{args.method1} missing — run method1_ctbab.py first")
    if not args.method2.exists():
        raise FileNotFoundError(
            f"{args.method2} missing — run supervise_recedingU.py first")

    overlay(args.method1, args.method2, args.out_dir)
    if args.method2_bab.exists():
        overlay3(args.method1, args.method2, args.method2_bab, args.out_dir)
    else:
        print(
            f"[overlay] {args.method2_bab} not present; skipping 3-way "
            "overlay (run method2p_recedinghorizon.py --bab to produce it)",
            flush=True,
        )


if __name__ == "__main__":
    main()
