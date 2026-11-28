import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import argparse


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

    # Initialize Plot
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.grid(True, which="both", ls=":", linewidth=0.5, alpha=0.5)

    # Plot Valid Single GPU points
    valid_mask = ~np.isnan(single_gpu_times)
    ax.plot(
        vertices[valid_mask],
        single_gpu_times[valid_mask],
        marker="o",
        linestyle="-",
        linewidth=2,
        color="#1f77b4",
        label="Single GPU",
    )

    # Plot Multi GPU points
    ax.plot(
        vertices,
        multi_gpu_times,
        marker="s",
        linestyle="-",
        linewidth=2,
        color="#ff7f0e",
        label=f"Distributed ($W={world_size}$ GPUs)",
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
                        color="#2ca02c",
                        markersize=15,
                        zorder=5,
                    )
                    ax.annotate(
                        f"Crossover:\n~{int(x_cross):,} edges ({y_cross:.2f} ms)",
                        xy=(x_cross, y_cross),
                        xytext=(-15, 42),
                        textcoords="offset points",
                        fontsize=10,
                        fontweight="bold",
                        color="#2ca02c",
                        ha="center",
                        arrowprops=dict(
                            arrowstyle="->",
                            connectionstyle="arc3,rad=.2",
                            color="#2ca02c",
                        ),
                    )
                    crossover_found = True
                    break

    # Formatting
    ax.set_title(
        f"GNN Distributed Scaling Crossover ($W={world_size}$)\n"
        f"Model: {model_name} | Partitioner: {partitioner} | $F={feature_dim}$",
        fontsize=14,
        pad=15,
    )
    ax.set_xlabel("Graph Size (Number of Edges)", fontsize=12)
    ax.set_ylabel("Execution Time (ms)", fontsize=12)
    ax.set_xscale("log")
    ax.set_yscale("log")

    all_valid = np.concatenate([single_gpu_times[valid_mask], multi_gpu_times])
    lo, hi = float(np.nanmin(all_valid)), float(np.nanmax(all_valid))
    ax.set_ylim(lo * 0.65, hi * 1.8)

    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()

    # Output
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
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
