import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
from pathlib import Path
import argparse

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12.0,
        "axes.labelsize": 13.0,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11.0,
        "axes.linewidth": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _human_edges(n: float) -> str:
    if n >= 1e6:
        val = n / 1e6
        return f"{val:.0f}M" if val >= 5 else f"{val:.1f}M"
    if n >= 1e3:
        val = n / 1e3
        return f"{val:.0f}K" if val >= 20 else f"{val:.1f}K"
    return f"{int(n)}"


def _human_bracket(n: float) -> str:
    if n >= 1e6:
        return f"{n / 1e6:g}M"
    if n >= 1e3:
        return f"{n / 1e3:g}K"
    return f"{int(n)}"


def parse_args():
    p = argparse.ArgumentParser(description="Plot Crossover Benchmark Results")
    p.add_argument(
        "--input", type=str, required=True, help="Path to benchmark JSON file"
    )
    p.add_argument(
        "--output",
        type=str,
        default="crossover_analysis.png",
        help="Path to save the generated plot",
    )
    return p.parse_args()


def plot_crossover_benchmark(payload, save_path="crossover_analysis.png"):
    """
    Parses benchmark payload and plots Single GPU vs Multi-GPU execution times,
    annotating the crossover point where distributed training becomes faster.
    """
    # Sort measurements strictly by graph size (num_vertices)
    measurements = sorted(
        payload["measurements"], key=lambda x: x["params"]["num_vertices"]
    )

    vertices = []
    single_gpu_times = []
    multi_gpu_times = []
    single_gpu_oom_points = []

    world_size = payload["config"]["world_size"]
    model_name = payload["config"]["model"]
    partitioner = payload["config"]["partitioner"]
    feature_dim = payload["config"]["feature_dim"]

    for m in measurements:
        v = m["params"]["num_global_edges"]
        vertices.append(v)

        # Multi-GPU: Use the max time across ranks as it represents the true synchronous bottleneck (ms)
        multi_time = np.median(m["multi_gpu_trials_seconds_max"]) * 1e3
        multi_gpu_times.append(multi_time)

        # Single-GPU: Handle OOM scenarios safely (ms)
        if m.get("single_gpu_oom", False) or not m["single_gpu_trials_seconds"]:
            single_gpu_times.append(np.nan)
            single_gpu_oom_points.append(v)
        else:
            single_gpu_times.append(np.median(m["single_gpu_trials_seconds"]) * 1e3)

    vertices = np.array(vertices)
    single_gpu_times = np.array(single_gpu_times)
    multi_gpu_times = np.array(multi_gpu_times)

    # Initialize Plot (sized for 0.49\textwidth side-by-side display without shrinking text)
    fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=300)
    ax.grid(True, which="major", ls="--", linewidth=0.55, alpha=0.45)

    # Plot Valid Single GPU points
    valid_mask = ~np.isnan(single_gpu_times)
    ax.plot(
        vertices[valid_mask],
        single_gpu_times[valid_mask],
        marker="o",
        markersize=6.0,
        linestyle="-",
        linewidth=2.2,
        color="#0072B2",
        label="Single GPU ($W = 1$)",
    )

    # Plot Multi GPU points
    ax.plot(
        vertices,
        multi_gpu_times,
        marker="s",
        markersize=6.0,
        linestyle="-",
        linewidth=2.2,
        color="#D55E00",
        label=f"Distributed ($W = {world_size}$)",
    )

    # Annotate OOM boundaries safely under log y-scale
    for oom_v in single_gpu_oom_points:
        ax.axvline(x=oom_v, color="#d62728", linestyle="--", alpha=0.6)
        ax.text(
            oom_v * 1.02,
            0.92,
            "Single GPU OOM",
            transform=ax.get_xaxis_transform(),
            color="#d62728",
            verticalalignment="top",
        )

    # Calculate and Annotate Crossover Point in log-log space
    crossover_found = False
    x_cross = None
    for i in range(1, len(vertices)):
        if valid_mask[i - 1] and valid_mask[i]:
            diff_prev = multi_gpu_times[i - 1] - single_gpu_times[i - 1]
            diff_curr = multi_gpu_times[i] - single_gpu_times[i]

            # A sign change indicates the lines crossed
            if diff_prev * diff_curr < 0:
                x1, x2 = vertices[i - 1], vertices[i]
                y1_s, y2_s = single_gpu_times[i - 1], single_gpu_times[i]
                y1_m, y2_m = multi_gpu_times[i - 1], multi_gpu_times[i]

                # Log-log linear interpolation matching log-log plotted segments
                lx1, lx2 = np.log10(x1), np.log10(x2)
                ly1_s, ly2_s = np.log10(y1_s), np.log10(y2_s)
                ly1_m, ly2_m = np.log10(y1_m), np.log10(y2_m)
                m_s = (ly2_s - ly1_s) / (lx2 - lx1)
                m_m = (ly2_m - ly1_m) / (lx2 - lx1)

                if m_s != m_m:
                    lx_cross = lx1 + (ly1_m - ly1_s) / (m_s - m_m)
                    ly_cross = ly1_s + m_s * (lx_cross - lx1)
                    x_cross = 10.0 ** lx_cross
                    y_cross = 10.0 ** ly_cross

                    ax.plot(
                        x_cross,
                        y_cross,
                        marker="*",
                        color="#009E73",
                        markersize=14,
                        zorder=5,
                    )
                    # Place label cleanly away from curves depending on whether crossover is left or right
                    x_offset = -56 if lx_cross > 6.3 else 28
                    y_offset = 34 if lx_cross > 6.3 else 36
                    ax.annotate(
                        f"Interpolated: ~{_human_edges(x_cross)} edges\n"
                        f"(measured bracket: {_human_bracket(x1)}–{_human_bracket(x2)})",
                        xy=(x_cross, y_cross),
                        xytext=(x_offset, y_offset),
                        textcoords="offset points",
                        fontsize=10.0,
                        fontweight="bold",
                        color="#007A59",
                        ha="center",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#009E73", alpha=0.92),
                        arrowprops=dict(
                            arrowstyle="->",
                            connectionstyle="arc3,rad=.18",
                            color="#009E73",
                            lw=1.3,
                        ),
                    )
                    crossover_found = True
                    break

    # Formatting
    ax.set_xlabel(r"Graph Size (Edges $|\mathcal{E}\,|$)", fontsize=13)
    ax.set_ylabel("Layer Time (ms)", fontsize=13)
    ax.set_xscale("log")
    ax.set_yscale("log")

    all_valid = np.concatenate([single_gpu_times[valid_mask], multi_gpu_times])
    lo, hi = float(np.nanmin(all_valid)), float(np.nanmax(all_valid))
    ax.set_ylim(lo * 0.65, hi * 2.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()

    # Output
    out_p = Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    if out_p.suffix.lower() == ".pdf":
        fig.savefig(out_p.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Visualization saved to {save_path}")
    if crossover_found:
        print(f"Crossover point detected at approximately {int(x_cross):,} edges.")
    else:
        print("No crossover point detected in the provided dataset.")


# Example usage assuming `payload` is already loaded in your environment:
# plot_crossover_benchmark(payload)


def main():
    args = parse_args()
    with open(args.input, "r") as f:
        payload = json.load(f)

    plot_crossover_benchmark(payload, save_path=args.output)


if __name__ == "__main__":
    main()
