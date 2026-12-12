"""Plot frozen full-frame results and audit cross-class overlaps without inference."""

import argparse
import csv
import json
import os
from pathlib import Path

import yaml

from run_perception import ROOT
from deskguard.evaluator import iou
from evaluate_detection import load_samples


def overlaps(run, samples, threshold):
    # Descriptive only. Never reassign these boxes or change the measured counts.
    with (run / "predictions.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            truth = samples[row["image"]][1]
            for index, pred in enumerate(row["predictions"]):
                if str(index) in row["matches"]:
                    continue
                for j, obj in enumerate(truth):
                    if obj.class_name == pred["class_name"]:
                        continue
                    score = iou(pred["bbox"], obj.bbox)
                    if score >= threshold:
                        yield [row["method"], row["image"], index, pred["class_name"], j, obj.class_name, score]


def plot(rows, output, split):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/p5/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 11, "text.color": "#183143",
                         "xtick.color": "#183143", "ytick.color": "#526679"})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    fig.subplots_adjust(left=.07, bottom=.22, right=.98, top=.73, wspace=.24)
    shared = rows["yolo11", "shared_micro"]
    fig.text(.06, .9, "桌面物品检测   /   共享三类全图对比", fontsize=21, weight="bold")
    fig.text(.06, .825, f"{split}    ·    {shared['images']} 张图    ·    {shared['support']} 个共享类标注框",
             color="#526679")
    labels = ["cup", "book", "cell_phone"]
    names = [f"{name}  (n={rows['yolo11', label]['support']})"
             for label, name in zip(labels, ["水杯", "书本", "手机"])]
    for ax, title, ticks in zip(axes, ["三个类别合并统计", "各类别 F1"], [["精确率", "召回率", "F1"], names]):
        ax.set_title(title, loc="left", fontsize=13, pad=15, weight="bold")
        ax.set_xticks(range(3), ticks)
        ax.set_ylim(0, 1.14)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#e2e9ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        for m, (method, color) in enumerate([("yolo11", "#265684"), ("yoloe", "#078779")]):
            values = ([rows[method, "shared_micro"][k] for k in ("precision", "recall", "f1")]
                      if ax is axes[0] else [rows[method, k]["f1"] for k in labels])
            xs = [x + (m - .5) * .38 for x in range(3)]
            ax.bar(xs, [float(v) if v != "N/A" else 0 for v in values], .34,
                   color=color, label=["YOLO11s", "YOLOE-11s"][m])
            for x, v in zip(xs, values):
                value = float(v) if v != "N/A" else 0
                ax.text(x, value + .018, f"{value:.1%}" if v != "N/A" else v,
                        ha="center", color=color, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98, .94),
               ncol=2, frameon=False, fontsize=12)
    case = rows["yoloe", "pencil_case"]
    fig.text(.06, .065, f"新增类单列     笔袋  ·  YOLOE 命中 {case['tp']} / {case['support']} 个标注框，"
             "YOLO11 无专用类别。", color="#526679")
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def report(run, output):
    config = yaml.safe_load((run / "run_config.yaml").read_text(encoding="utf-8"))
    samples = load_samples(config["split"], config)
    with (run / "detection_metrics.csv").open(encoding="utf-8") as stream:
        rows = {(r["method"], r["class"]): r for r in csv.DictReader(stream)}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "cross_class.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "image", "prediction_index", "predicted", "shape_index", "actual", "iou"])
        writer.writerows(overlaps(run, samples, config["detection"]["match_iou"]))
    plot(rows, output / "detection.png", config["split"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.output)
