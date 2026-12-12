"""Publish aggregate scores, reference coverage and failure evidence without video frames."""

import argparse
import csv
import json
import os
from pathlib import Path
from shutil import copyfile

from run_events import ROOT, sha256
from score_events import write_rows


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def episode_evidence(summary, coverage):
    rows = []
    for ref in coverage:
        vid = ref["video_id"]
        track = ref["track"]
        data = summary["videos"][vid]
        episode = next((e for e in data["episodes"] if str(e["object_track_id"]) == track
                        and str(e["episode_id"]) == ref["track_episode"]), None)
        if track != "N/A" and episode is None:
            raise ValueError(f"Inconsistent mapping for {vid}")
        fields = ("state", "reason", "association_reason", "placer_track_id", "place_s",
                  "leave_s", "alert_s", "last_seen_s")
        row = {**ref, **{key: episode[key] if episode else None for key in fields}}
        rows.append(row)
    return rows


def plot(rows, output, n_videos, n_refs, n_mapped):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/p5/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator

    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 11, "text.color": "#19354a",
                         "xtick.color": "#19354a", "ytick.color": "#526679"})
    methods = {"static": "静止超时", "empty": "桌边无人", "ours": "放置者离开"}
    colors = ["#476789", "#95805e", "#087e75"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=.07, bottom=.19, right=.98, top=.72, wspace=.23)
    positives = int(rows[0]["tp"]) + int(rows[0]["fn"])
    fig.text(.06, .9, "遗留提醒   /   三种规则的事件级对比", fontsize=21, weight="bold")
    fig.text(.06, .82, f"{n_videos} 段视频    ·    {n_refs} 个物品周期    ·    {positives} 个应提醒事件"
             f"    ·    {n_mapped} 个周期匹配到轨迹", color="#526679")
    for ax in axes:
        ax.grid(axis="y", color="#e2e9ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
    axes[0].set_xticks(range(3), ["精确率", "召回率", "F1"])
    axes[0].set_ylim(0, 1.13)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xticks(range(3), ["正确提醒", "误报", "漏报"])
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    axes[1].set_ylim(0, max(int(row[k]) for row in rows for k in ("tp", "fp", "fn")) * 1.16 + 1)
    for i, row in enumerate(rows):
        for ax, keys in zip(axes, [("precision", "recall", "f1"), ("tp", "fp", "fn")]):
            values = [float(row[k]) if row[k] != "N/A" else 0 for k in keys]
            bars = ax.bar([x + (i-1)*.28 for x in range(3)], values, .25,
                          color=colors[i], label=methods[row["method"]])
            labels = [f"{v:.1%}" if ax is axes[0] and row[k] != "N/A" else row[k]
                      for v, k in zip(values, keys)]
            ax.bar_label(bars, labels=labels, padding=4, fontsize=9, color=colors[i])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98, .96),
               ncol=3, frameon=False, fontsize=11)
    fig.text(.06, .055, "共用全帧轨迹和 5 秒等待期。正确提醒须匹配同一物品周期，且与应提醒时间相差不超过 2 秒。",
             color="#526679")
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def report(run, output):
    scores = run / "scores"
    predictions = run / "predictions"
    audit = json.loads((scores / "audit.json").read_bytes())
    if audit["summary_sha256"] != sha256(predictions / "summary.json"):
        raise ValueError("Changed summary")
    summary = json.loads((predictions / "summary.json").read_bytes())
    if sha256(predictions / "alerts.jsonl") != summary["file_sha256"]["alerts.jsonl"]:
        raise ValueError("Changed prediction log")
    coverage = read_csv(scores / "reference_coverage.csv")
    metrics = read_csv(scores / "event_metrics.csv")
    cases = episode_evidence(summary, coverage)
    output.mkdir(parents=True, exist_ok=False)
    for path in [run / "run_config.json", predictions / "alerts.jsonl", *scores.glob("*.csv"), scores / "audit.json"]:
        copyfile(path, output / path.name)
    write_rows(output / "episode_evidence.csv", cases, list(cases[0]))
    plot(metrics, output / "event_comparison.png", len(summary["videos"]), len(coverage), len(audit["mappings"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.output)
