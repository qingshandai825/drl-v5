from __future__ import annotations

from pathlib import Path

import pandas as pd


def finalize_report(output_dir: str | Path = "outputs/reorder_mechanism_diagnosis") -> None:
    """Apply the preregistered paired-CI evidence rule to the mechanism verdict."""
    output = Path(output_dir)
    paired = pd.read_csv(output / "paired_comparison.csv")
    batch_cells = paired[
        (paired.comparison == "batch_aware_routing_minus_original")
        & (paired.metric == "tasks_processed_in_batch_ratio")]
    positive_ci = bool(((batch_cells.mean_paired_difference
                         - batch_cells.ci95_paired_difference) > 0).any())
    report_path = output / "diagnosis.md"
    report = report_path.read_text(encoding="utf-8")
    report = report.replace(
        "`BATCH_AWARE_ROUTING_USEFUL = True`",
        f"`BATCH_AWARE_ROUTING_USEFUL = {positive_ci}`")
    marker = "Mean paired Batch-task-ratio change = 0.000562; mean violation change ="
    if marker in report:
        report = report.replace(
            marker,
            marker + "\n(the Batch-ratio improvement has a positive paired 95% CI lower bound in "
            f"at least one cell: {positive_ci});")
    report_path.write_text(report, encoding="utf-8")
    pd.DataFrame([{
        "criterion": "any scenario/load paired 95% CI lower bound > 0",
        "positive_batch_routing_evidence": positive_ci,
    }]).to_csv(output / "verdict_evidence.csv", index=False)


if __name__ == "__main__":
    finalize_report()
