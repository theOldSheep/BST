"""Plot pair accuracy metrics from a Lightning CSVLogger metrics.csv file."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import yaml
import numpy as np
import matplotlib.pyplot as plt

# this visualization file is designed for stargraph data.
PLOT_ACC_MOVING_AVG_WINDOW_SIZE = 25
PLOT_ACC_CONV_KERNEL = np.ones(PLOT_ACC_MOVING_AVG_WINDOW_SIZE) / PLOT_ACC_MOVING_AVG_WINDOW_SIZE


def read_eval_metrics(single_base_folder: Path, eval_mat_prefixes_ids: set[int]):
    """Load eval_metrics_*.json files in single_base_folder, filtering position >= context_len."""
    eval_files = sorted(single_base_folder.glob("eval_metrics_*.json"))
    # eval_by_step[step] = {position: accuracy}
    eval_by_step = {}
    all_positions = set()

    for eval_path in eval_files:
        with eval_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        step = payload.get("step")
        if step is None:
            continue
        step = float(step)

        pos_acc = {}
        for item in payload.get("metrics", []):
            pos = item.get("position")
            acc = item.get("accuracy")
            if pos is None or acc is None:
                continue
            pos = int(pos)
            if pos not in eval_mat_prefixes_ids:
                continue
            pos_acc[pos] = float(acc)
            all_positions.add(pos)

        if step in eval_by_step:
            eval_by_step[step].update(pos_acc)
        else:
            eval_by_step[step] = pos_acc

    sorted_steps = sorted(eval_by_step.keys())
    sorted_positions = sorted(all_positions)

    # Mean across all filtered positions at each eval step
    mean_eval_steps = []
    mean_eval_accs = []
    # Per-position series aligned to sorted_steps: pos_series[pos] = [acc_or_nan, ...]
    pos_series = {pos: [] for pos in sorted_positions}

    for step in sorted_steps:
        pos_map = eval_by_step[step]
        vals = [pos_map.get(pos, float("nan")) for pos in sorted_positions]
        for pos, val in zip(sorted_positions, vals):
            pos_series[pos].append(val)
        if vals and not np.all(np.isnan(vals)):
            mean_eval_steps.append(step)
            mean_eval_accs.append(float(np.nanmean(vals)))

    return {
        "mean_steps": mean_eval_steps,
        "mean_accs": mean_eval_accs,
        "pos_steps": sorted_steps,
        "pos_series": pos_series,
    }


def read_metrics(single_base_folder: Path):
    mat_cfg_path = single_base_folder / "materialized_config.yaml"
    with mat_cfg_path.open(newline="", encoding="utf-8") as cfg_file:
        cfg_yaml = yaml.safe_load(cfg_file)
        context_len = cfg_yaml["model"]["context_length"]

    eval_mat_target_ids = set()
    csv_path = single_base_folder / "version_0/metrics.csv"
    with csv_path.open(newline="", encoding="utf-8") as metrics_file:
        reader = csv.DictReader(metrics_file)

        steps = []
        aggregate_next = []
        aggregate_prev = []
        pair_columns = {}  # (pair, direction) -> [values]
        pair_metric_columns = {}  # (pair, direction) -> col name

        # Setup the datastructure over relevant columns
        for column in reader.fieldnames:
            # Note: schema looks like "pair_accuracy_by_index/62,68/next"
            if not column.startswith("pair_accuracy_by_index/"):
                continue
            pair_and_direction = column.removeprefix(
                "pair_accuracy_by_index/"
            ).rsplit("/", 1)
            if len(pair_and_direction) == 2:
                pair, direction = pair_and_direction
                if direction not in ['prev', 'next']:
                    print(f"Warning: unexpected data schema - unknown pred direction {direction}")
                pair_parts = pair.split(',')
                pair = (int(pair_parts[0]), int(pair_parts[1]))
                # GPT still converges without mask, but metric will span from token 0 to prediction seq
                if pair[0] < context_len:
                    continue
                pair_metric_columns[(pair, direction)] = column
                pair_columns[(pair, direction)] = []
                # Target index is the seq prefix index + 1
                eval_mat_target_ids.add(pair[0] + 1)

        # Fill the info over data rows
        for row in reader:
            if not row.get("step"):
                continue
            steps.append(float(row["step"]))
            acc_nexts = []
            acc_prevs = []
            for pair_direction, column in pair_metric_columns.items():
                value = row.get(column)
                value = float(value) if value else float("nan")
                pair_columns[pair_direction].append(value)
                if pair_direction[1] == 'prev':
                    acc_prevs.append(value)
                elif pair_direction[1] == 'next':
                    acc_nexts.append(value)
            aggregate_next.append(np.nanmean(acc_nexts) if acc_nexts else float("nan"))
            aggregate_prev.append(np.nanmean(acc_prevs) if acc_prevs else float("nan"))

    eval_data = read_eval_metrics(single_base_folder, eval_mat_target_ids)

    if not steps:
        raise ValueError(f"No metric rows with a training step found in {csv_path}")
    return steps, aggregate_next, aggregate_prev, pair_columns, eval_data


def visualize(execution_base_folders: list[Path]):
    print(f"Visualizing {len(execution_base_folders)} metrics: ({execution_base_folders})")
    data = []
    for base_folder in execution_base_folders:
        steps, aggregate_next, aggregate_prev, pair_columns, eval_data = read_metrics(base_folder)
        data.append((steps, aggregate_next, aggregate_prev, pair_columns, eval_data))

    titles = [' on '.join(pth.parts[-2:]) for pth in execution_base_folders]
    if len(data) == 1:
        visualize_single(data[0], titles[0])
    elif len(data) > 1:
        visualize_multiple(data, titles)


def visualize_single(data, title):
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    aggregate_axis = fig.add_subplot(2, 2, (1, 2))
    next_axis = fig.add_subplot(2, 2, 3)
    prev_axis = fig.add_subplot(2, 2, 4)

    steps, aggregate_next, aggregate_prev, pair_columns, eval_data = data

    prev_plt_steps, plt_prev = windowed_aggregate(steps, aggregate_prev)
    next_plt_steps, plt_next = windowed_aggregate(steps, aggregate_next)

    line_prev, = aggregate_axis.plot(prev_plt_steps, plt_prev, label=f"{title} (prev)")
    line_next, = aggregate_axis.plot(next_plt_steps, plt_next, label=f"{title} (next)")

    # Overlay mean eval accuracy using the matching 'next' color
    if eval_data["mean_steps"]:
        aggregate_axis.scatter(
            eval_data["mean_steps"],
            eval_data["mean_accs"],
            color=line_next.get_color(),
            marker="o",
            alpha=0.5,
            s=45,
            zorder=5,
            label=f"{title} (eval)",
        )

    aggregate_axis.set_title(f"Mean pair accuracy (Moving avg of {PLOT_ACC_MOVING_AVG_WINDOW_SIZE})")
    aggregate_axis.set_xlabel("Training step")
    aggregate_axis.set_ylabel("Accuracy")
    aggregate_axis.set_ylim(0, 1)
    aggregate_axis.grid(True, alpha=0.3)
    aggregate_axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    # Group series by direction and target index:
    # - "next" aggregates by pair[0] (index 0)
    # - "prev" aggregates by pair[1] (index 1)
    grouped_series = {"next": defaultdict(list), "prev": defaultdict(list)}
    for (pair, direction), values in pair_columns.items():
        if direction == "next":
            grouped_series["next"][pair[0]].append(values)
        elif direction == "prev":
            grouped_series["prev"][pair[1]].append(values)

    for axis, direction, plt_title in (
        (next_axis, "next", "Forward accuracy aggregated by start index (next)"),
        (prev_axis, "prev", "Backward accuracy aggregated by end index (prev)"),
    ):
        index_dict = grouped_series[direction]
        color_by_idx = {}

        for from_idx in sorted(index_dict.keys()):
            # Each of index_dict[from_idx] contains (N, steps), mean over N
            # Where N is 1 for gpt-ish and may be multiple for the BST model
            # E.g. for forward cutoff = 62, bst may sample backward cutoff = 64, 65, 66...
            aggregated_values = np.nanmean(index_dict[from_idx], axis=0)
            plt_steps, plot_data = windowed_aggregate(steps, aggregated_values)
            line, = axis.plot(plt_steps, plot_data, label=f"Pred. at pos {from_idx}", alpha=0.8)
            tgt_idx = from_idx + 1
            color_by_idx[tgt_idx] = line.get_color()

        # Overlay eval metrics per position on matching index color
        if direction == "next" and eval_data["pos_steps"]:
            for pos, accs in eval_data["pos_series"].items():
                if pos in color_by_idx:
                    axis.scatter(
                        eval_data["pos_steps"],
                        accs,
                        color=color_by_idx[pos],
                        marker="o",
                        alpha=0.5,
                        s=35,
                        edgecolors="black",
                        linewidths=0.5,
                        zorder=5,
                        label=f"Eval target pos {pos}",
                    )
                elif not np.all(np.isnan(accs)):
                    axis.scatter(
                        eval_data["pos_steps"],
                        accs,
                        marker="o",
                        alpha=0.5,
                        s=35,
                        zorder=5,
                        label=f"Eval target  pos {pos}",
                    )

        axis.set_title(plt_title)
        axis.set_xlabel("Training step")
        axis.set_ylabel(f"Accuracy (Moving avg of {PLOT_ACC_MOVING_AVG_WINDOW_SIZE})")
        axis.set_ylim(0, 1)
        axis.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axis.grid(True, alpha=0.3)
        if index_dict or (direction == "next" and eval_data["pos_steps"]):
            axis.legend(bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.suptitle(title)
    plt.show()


def visualize_multiple(data_list, titles):
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)

    for (steps, aggregate_next, _, _, eval_data), title in zip(data_list, titles):
        next_plt_steps, plt_next = windowed_aggregate(steps, aggregate_next)
        line, = ax.plot(next_plt_steps, plt_next, label=f"{title} (next)")

        if eval_data["mean_steps"]:
            ax.scatter(
                eval_data["mean_steps"],
                eval_data["mean_accs"],
                color=line.get_color(),
                marker="o",
                alpha=0.5,
                s=45,
                zorder=5,
                label=f"{title} (eval)",
            )

    ax.set_title(f"Mean 'next' pair accuracy comparison (Moving avg of {PLOT_ACC_MOVING_AVG_WINDOW_SIZE})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.show()


def windowed_aggregate(x, y):
    y = np.convolve(y, PLOT_ACC_CONV_KERNEL, mode='valid')
    diff = len(x) - len(y)
    idx_start = diff // 2
    x = x[idx_start:idx_start + len(y)]
    return x, y


def main():
    parser = argparse.ArgumentParser(
        description="Visualize pair accuracy metrics from a CSVLogger output."
    )
    parser.add_argument(
        "execution_base_folders",
        help="| - separated Paths to the save name (where version_0/metrics.csv sits under), either relative to this script's folder or absolute path.",
    )
    args = parser.parse_args()
    execution_base_folders = [Path(i) for i in args.execution_base_folders.split("|")]
    for i in range(len(execution_base_folders)):
        if not execution_base_folders[i].is_absolute():
            execution_base_folders[i] = Path(__file__).resolve().parent / execution_base_folders[i]
    visualize(execution_base_folders)


if __name__ == "__main__":
    main()