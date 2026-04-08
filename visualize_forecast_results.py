from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize forecasting experiment results.")
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory that contains metrics_summary.csv, metrics_by_target.csv and prediction files.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=300,
        help="Maximum number of test points to plot for each target line chart.",
    )
    return parser.parse_args()


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def convert_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = df.copy()
    for col in columns:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    return result


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_summary(metrics_summary: pd.DataFrame, output_dir: Path) -> None:
    df = metrics_summary.sort_values("rmse", ascending=True).reset_index(drop=True)
    algorithms = df["algorithm"].tolist()
    x = np.arange(len(algorithms))
    color = "#154D71"
    best_color = "#D94841"

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)
    specs = [
        ("mae", "MAE", False),
        ("rmse", "RMSE", False),
        ("r2", "R²", True),
        ("mape", "MAPE", False),
    ]

    for ax, (col, title, higher_is_better) in zip(axes, specs):
        values = df[col].to_numpy()
        best_index = int(np.nanargmax(values) if higher_is_better else np.nanargmin(values))
        colors = [best_color if i == best_index else color for i in range(len(values))]
        bars = ax.bar(x, values, color=colors)
        ax.set_title(title)
        ax.set_xticks(x, algorithms, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle("不同算法整体指标对比", fontsize=14)
    fig.savefig(output_dir / "overall_metrics_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_heatmap(matrix: pd.DataFrame, title: str, output_path: Path, fmt: str = ".2f") -> None:
    values = matrix.to_numpy(dtype=float)
    fig_width = max(10, 0.7 * len(matrix.columns) + 3)
    fig_height = max(4.5, 0.55 * len(matrix.index) + 2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    im = ax.imshow(values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(matrix.columns)), matrix.columns, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(matrix.index)), matrix.index)
    ax.set_title(title)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            text_color = "white" if value > np.nanmean(values) else "black"
            ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=8, color=text_color)

    fig.colorbar(im, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(metrics_by_target: pd.DataFrame, output_dir: Path) -> None:
    rmse = metrics_by_target.pivot(index="target", columns="algorithm", values="rmse")
    r2 = metrics_by_target.pivot(index="target", columns="algorithm", values="r2")

    rmse = rmse.loc[sorted(rmse.index), sorted(rmse.columns)]
    r2 = r2.loc[sorted(r2.index), sorted(r2.columns)]

    draw_heatmap(rmse, "各测点 RMSE 热力图", output_dir / "rmse_heatmap.png")
    draw_heatmap(r2, "各测点 R² 热力图", output_dir / "r2_heatmap.png")


def best_algorithm_by_target(metrics_by_target: pd.DataFrame) -> pd.DataFrame:
    best = (
        metrics_by_target.sort_values(["target", "rmse", "mae"], ascending=[True, True, True])
        .groupby("target", as_index=False)
        .first()
    )
    return best


def choose_grid(n_items: int) -> tuple[int, int]:
    cols = 3 if n_items > 4 else 2
    rows = math.ceil(n_items / cols)
    return rows, cols


def plot_prediction_panels(
    best_map: pd.DataFrame,
    results_dir: Path,
    output_path: Path,
    group_name: str,
    target_filter,
    max_points: int,
) -> None:
    targets = best_map.loc[target_filter(best_map["target"]), "target"].tolist()
    if not targets:
        return

    rows, cols = choose_grid(len(targets))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.5, rows * 3.5), constrained_layout=True)
    axes = np.atleast_1d(axes).reshape(rows, cols)

    for ax in axes.flat:
        ax.set_visible(False)

    prediction_cache: dict[str, pd.DataFrame] = {}

    for idx, target in enumerate(targets):
        row = best_map.loc[best_map["target"] == target].iloc[0]
        algorithm = row["algorithm"]
        if algorithm not in prediction_cache:
            prediction_cache[algorithm] = load_csv(results_dir / f"predictions_{algorithm}.csv")

        pred_df = prediction_cache[algorithm]
        subset = pred_df[[f"actual__{target}", f"pred__{target}"]].copy().iloc[:max_points]
        x = np.arange(len(subset))
        ax = axes.flat[idx]
        ax.set_visible(True)
        ax.plot(x, subset[f"actual__{target}"], color="#154D71", linewidth=1.6, label="真实值")
        ax.plot(x, subset[f"pred__{target}"], color="#D94841", linewidth=1.2, linestyle="--", label="预测值")
        ax.set_title(f"{target} | 最优: {algorithm}", fontsize=10)
        ax.grid(alpha=0.25)
        if idx % cols == 0:
            ax.set_ylabel("数值")
        if idx >= (rows - 1) * cols:
            ax.set_xlabel("测试样本序号")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(f"{group_name}测点: 最优模型预测曲线", fontsize=14)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_best_model_table(best_map: pd.DataFrame, output_dir: Path) -> None:
    fig_height = max(3, 0.38 * len(best_map) + 1.5)
    fig, ax = plt.subplots(figsize=(9, fig_height))
    ax.axis("off")
    show = best_map[["target", "algorithm", "rmse", "r2"]].copy()
    show["rmse"] = show["rmse"].map(lambda v: f"{v:.3f}")
    show["r2"] = show["r2"].map(lambda v: f"{v:.4f}")

    table = ax.table(
        cellText=show.values,
        colLabels=["测点", "最优算法", "RMSE", "R²"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    ax.set_title("各测点最优算法汇总", fontsize=14, pad=10)
    fig.savefig(output_dir / "best_algorithm_by_target.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = results_dir / "visualizations"
    ensure_dir(output_dir)

    metrics_summary = load_csv(results_dir / "metrics_summary.csv")
    metrics_summary = convert_numeric(metrics_summary, ["mae", "rmse", "r2", "mape"])
    plot_summary(metrics_summary, output_dir)

    metrics_by_target = load_csv(results_dir / "metrics_by_target.csv")
    metrics_by_target = convert_numeric(metrics_by_target, ["mae", "rmse", "r2", "mape"])
    plot_heatmaps(metrics_by_target, output_dir)

    best_map = best_algorithm_by_target(metrics_by_target)
    best_map.to_csv(output_dir / "best_algorithm_by_target.csv", index=False, encoding="utf-8-sig")
    plot_best_model_table(best_map, output_dir)

    plot_prediction_panels(
        best_map=best_map,
        results_dir=results_dir,
        output_path=output_dir / "temperature_prediction_panels.png",
        group_name="温度",
        target_filter=lambda s: s.str.startswith("温度"),
        max_points=args.max_points,
    )
    plot_prediction_panels(
        best_map=best_map,
        results_dir=results_dir,
        output_path=output_dir / "gas_prediction_panels.png",
        group_name="气体",
        target_filter=lambda s: ~s.str.startswith("温度"),
        max_points=args.max_points,
    )

    print(f"Visualization files saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
