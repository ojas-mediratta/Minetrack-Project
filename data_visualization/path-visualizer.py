import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


# ============================================================
# Parsing utilities
# ============================================================

def fix_nonstandard_json_line(line: str) -> str:
    """
    Fixes lines like:
        "biome": minecraft:plains
    into:
        "biome": "minecraft:plains"
    so they can be parsed by json.loads.
    """
    pattern = r'("biome"\s*:\s*)([A-Za-z0-9_:\-\.\/]+)'
    return re.sub(pattern, r'\1"\2"', line)


def wrap_angle_deg(angle_deg):
    """
    Wrap angle to [-180, 180).
    Works on scalars or numpy arrays.
    """
    return ((np.asarray(angle_deg) + 180.0) % 360.0) - 180.0


def load_ground_truth_jsonl(jsonl_path: str | Path) -> pd.DataFrame:
    """
    Load the Minecraft per-frame JSONL into a DataFrame.
    Expected columns include:
      frame, x, y, z, pitch, yaw, ...
    """
    rows = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            fixed = fix_nonstandard_json_line(line)
            try:
                row = json.loads(fixed)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Failed to parse line {line_num} in {jsonl_path}\n"
                    f"Original line: {raw_line[:200]}"
                ) from e

            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values("frame").reset_index(drop=True)

    # Normalize angular columns if present
    if "yaw" in df.columns:
        df["yaw_wrapped"] = wrap_angle_deg(df["yaw"].to_numpy())
    if "pitch" in df.columns:
        df["pitch_wrapped"] = wrap_angle_deg(df["pitch"].to_numpy())

    return df


# ============================================================
# Motion utilities
# ============================================================

def add_relative_motion_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds frame-to-frame deltas for quick analysis.
    """
    out = df.copy()

    for col in ["x", "y", "z"]:
        if col in out.columns:
            out[f"d{col}"] = out[col].diff().fillna(0.0)

    if "yaw_wrapped" in out.columns:
        dyaw = np.diff(out["yaw_wrapped"].to_numpy(), prepend=out["yaw_wrapped"].iloc[0])
        dyaw = wrap_angle_deg(dyaw)
        out["dyaw"] = dyaw

    if "pitch_wrapped" in out.columns:
        dpitch = np.diff(out["pitch_wrapped"].to_numpy(), prepend=out["pitch_wrapped"].iloc[0])
        dpitch = wrap_angle_deg(dpitch)
        out["dpitch"] = dpitch

    if {"dx", "dz"}.issubset(out.columns):
        out["planar_step"] = np.sqrt(out["dx"] ** 2 + out["dz"] ** 2)

    if {"dx", "dy", "dz"}.issubset(out.columns):
        out["step_3d"] = np.sqrt(out["dx"] ** 2 + out["dy"] ** 2 + out["dz"] ** 2)

    return out


def integrate_relative_motion(
    rel_df: pd.DataFrame,
    start_x: float = 0.0,
    start_z: float = 0.0,
    dx_col: str = "dx",
    dz_col: str = "dz",
) -> pd.DataFrame:
    """
    Integrate relative planar motion into an absolute planar trajectory.
    Useful if your model outputs dx/dz per frame and you want a path.
    """
    if dx_col not in rel_df.columns or dz_col not in rel_df.columns:
        raise ValueError(f"Expected columns '{dx_col}' and '{dz_col}' in rel_df")

    out = rel_df.copy()
    out["x"] = start_x + out[dx_col].cumsum()
    out["z"] = start_z + out[dz_col].cumsum()
    return out


# ============================================================
# Plotting utilities
# ============================================================

def make_colored_line(ax, x, y, values, cmap="viridis", linewidth=2.0, alpha=1.0, label=None):
    """
    Draws a line whose color varies along the path.
    """
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    lc = LineCollection(segments, cmap=cmap, linewidths=linewidth, alpha=alpha)
    lc.set_array(np.asarray(values[:-1]))
    ax.add_collection(lc)

    # Add label proxy if requested
    if label is not None:
        ax.plot([], [], label=label)

    return lc


def plot_topdown_trajectory(
    gt_df: pd.DataFrame,
    est_df: pd.DataFrame | None = None,
    use_time_coloring: bool = True,
    draw_arrows: bool = True,
    arrow_stride: int = 300,
    title: str = "Minecraft Trajectory (Top-Down X-Z)",
    save_path: str | Path | None = None,
):
    """
    Plot x-z top-down path.
    Ground truth is required.
    Estimated path is optional.
    """
    fig, ax = plt.subplots(figsize=(10, 10))

    # Ground truth
    x_gt = gt_df["x"].to_numpy()
    z_gt = gt_df["z"].to_numpy()

    if use_time_coloring:
        cvals = gt_df["frame"].to_numpy() if "frame" in gt_df.columns else np.arange(len(gt_df))
        lc = make_colored_line(
            ax, x_gt, z_gt, cvals, cmap="viridis", linewidth=2.0, alpha=0.95, label="Ground Truth"
        )
        cbar = fig.colorbar(lc, ax=ax)
        cbar.set_label("Frame Index")
    else:
        ax.plot(x_gt, z_gt, linewidth=2.0, label="Ground Truth")

    # Start / end markers
    ax.scatter(x_gt[0], z_gt[0], s=80, marker="o", label="Start")
    ax.scatter(x_gt[-1], z_gt[-1], s=100, marker="X", label="End")

    # Heading arrows
    if draw_arrows and "yaw_wrapped" in gt_df.columns:
        idx = np.arange(0, len(gt_df), arrow_stride)
        yaw_rad = np.deg2rad(gt_df["yaw_wrapped"].to_numpy()[idx])

        # Minecraft convention can vary depending on logging setup.
        # This choice gives a reasonable forward arrow in the x-z plane.
        u = np.cos(yaw_rad)
        v = np.sin(yaw_rad)

        ax.quiver(
            x_gt[idx], z_gt[idx], u, v,
            angles="xy", scale_units="xy", scale=0.25,
            width=0.0025, alpha=0.7
        )

    # Estimated trajectory overlay
    if est_df is not None:
        if not {"x", "z"}.issubset(est_df.columns):
            raise ValueError("Estimated dataframe must contain 'x' and 'z' columns")
        ax.plot(
            est_df["x"], est_df["z"],
            linestyle="--", linewidth=2.0, alpha=0.9,
            label="Estimated"
        )

    ax.set_title(title)
    ax.set_xlabel("World X")
    ax.set_ylabel("World Z")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_elevation_profile(df: pd.DataFrame, save_path: str | Path | None = None):
    """
    Plot height over frame index.
    Helpful if you want to show vertical changes separately from top-down path.
    """
    if "y" not in df.columns:
        raise ValueError("Dataframe does not contain a 'y' column")

    plt.figure(figsize=(12, 4))
    x_axis = df["frame"] if "frame" in df.columns else np.arange(len(df))
    plt.plot(x_axis, df["y"], linewidth=1.5)
    plt.title("Elevation vs Frame")
    plt.xlabel("Frame")
    plt.ylabel("Y")
    plt.grid(True, alpha=0.3)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


# ============================================================
# Example usage
# ============================================================

if __name__ == "__main__":
    # --- Change this path to your JSONL file ---
    gt_path = r"../data/nether/run_2026-03-04_19.30.27_8c4b9aa3/transforms_2026-03-04_19.30.27_8c4b9aa3.jsonl"

    gt_df = load_ground_truth_jsonl(gt_path)
    gt_df = add_relative_motion_columns(gt_df)

    print("\nLoaded ground truth:")
    print(gt_df.head())
    print(f"\nTotal frames: {len(gt_df)}")

    if "planar_step" in gt_df.columns:
        print(f"Total planar path length: {gt_df['planar_step'].sum():.3f}")

    # Plot top-down ground truth
    plot_topdown_trajectory(
        gt_df,
        est_df=None,
        use_time_coloring=True,
        draw_arrows=True,
        arrow_stride=500,
        title="Ground Truth Trajectory",
        save_path="ground_truth_trajectory.png",
    )

    # Optional: elevation profile
    plot_elevation_profile(gt_df, save_path="elevation_profile.png")

    # ------------------------------------------------------------
    # OPTIONAL EXAMPLE: overlay an estimated trajectory
    #
    # If your model outputs relative dx/dz per frame into a CSV:
    # columns like: frame, dx, dz
    #
    # You can integrate it and compare it against GT:
    # ------------------------------------------------------------
    #
    # est_rel = pd.read_csv("estimated_relative_motion.csv")
    # est_abs = integrate_relative_motion(
    #     est_rel,
    #     start_x=gt_df["x"].iloc[0],
    #     start_z=gt_df["z"].iloc[0],
    #     dx_col="dx",
    #     dz_col="dz",
    # )
    #
    # plot_topdown_trajectory(
    #     gt_df,
    #     est_df=est_abs,
    #     use_time_coloring=True,
    #     draw_arrows=False,
    #     title="Ground Truth vs Estimated Trajectory",
    #     save_path="gt_vs_estimated_trajectory.png",
    # )