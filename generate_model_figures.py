"""Generate eight figures from the current Modeling.ipynb result variables.

Run this from the notebook after model evaluation. No models are refitted and
no intermediate CSVs are required. The complete test_predictions variable is
needed for precision-recall curves; the notebook's five-row preview is not enough.
Requires: matplotlib, numpy, pandas, scikit-learn.

Put this file beside Modeling.ipynb, then run in a notebook code cell:

    from generate_model_figures import generate_model_figures

    figure_paths = generate_model_figures(
        validation_results,
        validation_thresholds,
        selected,
        test_results,
        test_predictions,
        output_dir=data_folder.parent / "figures",
    )
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 16, "axes.labelsize": 11,
    "savefig.dpi": 220, "axes.spines.top": False,
    "axes.spines.right": False,
})


def finish(fig, filename, footnote, output_dir):
    fig.text(0.07, 0.018, footnote, size=9, alpha=0.7)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    path = output_dir / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def match_configuration(table, choice):
    # Match the task, input setting, model, and its selected configuration.
    mask = np.ones(len(table), dtype=bool)
    for column in ["Task", "Setting", "Model", "Depth", "Samples"]:
        mask &= table[column].to_numpy() == choice[column]
    mask &= np.isclose(table["Threshold"], choice["Threshold"])
    return table.loc[mask]


def generate_model_figures(
    validation_results,
    validation_thresholds,
    selected,
    test_results,
    test_predictions,
    output_dir="figures",
    depth_samples=100,
):
    """Save the eight PNGs and return their paths. Use full in-memory tables."""
    tasks = ["Delay", "Cancellation"]
    figure_paths = []
    main_models = {}

    # Use validation-selected models, even when test rankings differ.
    for task in tasks:
        choices = selected[
            (selected["Task"] == task)
            & (selected["Setting"] == "Historical weather")
            & selected["BestInSetting"]
        ]
        if len(choices) != 1:
            raise ValueError(f"Expected one selected historical-weather model for {task}.")
        rows = match_configuration(test_results, choices.iloc[0])
        if len(rows) != 1:
            raise ValueError(f"The selected {task} model does not match test_results.")
        main_models[task] = rows.iloc[0]

    # Check complete prediction groups before writing any figures.
    prediction_data = {}
    fitted_results = test_results[test_results["Model"] != "Majority class"]
    for _, result in fitted_results.iterrows():
        predictions = match_configuration(test_predictions, result)
        if (len(predictions) != int(result["Flights"])
                or predictions["FlightRowID"].duplicated().any()):
            raise ValueError(
                f"Incomplete predictions for {result['Task']} / "
                f"{result['Setting']} / {result['Model']}. "
                "Pass the full test_predictions variable, not head() or a saved preview."
            )
        if predictions["Actual"].sum() != result["TP"] + result["FN"]:
            raise ValueError("Prediction labels do not match the test-result counts.")
        key = (result["Task"], result["Setting"], result["Model"])
        prediction_data[key] = (
            predictions["Actual"].to_numpy(copy=True),
            predictions["Score"].to_numpy(copy=True),
        )

    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test F1 and AP: booking-time and six-hour TAF results stay separate.
    comparison_groups = [
        (
            "Booking-Time Model Comparison",
            ["Majority class", "Schedule only", "Historical weather"],
            "01_booking_model_comparison.png",
            "* Historical-weather main model chosen using 2025 validation F1.",
        ),
        (
            "Six-Hour TAF Model Comparison",
            ["6h TAF"],
            "02_taf_model_comparison.png",
            "* TAF model family chosen using 2025 validation F1, not test F1.",
        ),
    ]

    for title, settings, filename, note in comparison_groups:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.3))
        fig.suptitle(title, fontsize=18)
        for ax, task in zip(axes, tasks):
            rows = test_results[
                (test_results["Task"] == task)
                & test_results["Setting"].isin(settings)
            ].copy()
            rows["SettingOrder"] = rows["Setting"].map(
                {setting: i for i, setting in enumerate(settings)}
            )
            rows["ModelOrder"] = rows["Model"].map({
                "Majority class": 0, "Logistic regression": 1, "Decision tree": 2,
            })
            rows = rows.sort_values(["SettingOrder", "ModelOrder"])

            labels = []
            for _, row in rows.iterrows():
                label = "Majority\nclass"
                if row["Model"] != "Majority class":
                    label = row["Setting"] + "\n" + row["Model"]
                    choice = match_configuration(selected, row)
                    if (row["Setting"] in ["Historical weather", "6h TAF"]
                            and len(choice) == 1 and bool(choice.iloc[0]["BestInSetting"])):
                        label += " *"
                labels.append(label)

            x = np.arange(len(rows))
            w = 0.34
            b1 = ax.bar(x - w / 2, rows["F1"], w, label="F1-score")
            b2 = ax.bar(x + w / 2, rows["AveragePrecision"], w, label="Average Precision")
            ax.set_xticks(x, labels, fontsize=9)
            maximum = rows[["F1", "AveragePrecision"]].to_numpy().max()
            ax.set_ylim(0, min(1.1, max(0.2, maximum * 1.35)))
            ax.set_ylabel("Score")
            ax.set_title(task)
            ax.grid(axis="y", alpha=0.18)
            ax.set_axisbelow(True)
            for bars in (b1, b2):
                ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="upper center",
                   bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=False, fontsize=10)
        figure_paths.append(finish(
            fig, filename,
            "Jan-Jul 2026 test | AP is Average Precision, not trapezoidal PR-AUC.\n" + note,
            output_dir,
        ))

    # 2. Decision-tree depth; hold the historical sample count fixed.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Decision Tree: Depth Comparison", fontsize=18)
    for i, task in enumerate(tasks):
        for j, setting in enumerate(["Historical weather", "6h TAF"]):
            ax = axes[i, j]
            samples = depth_samples if setting == "Historical weather" else 0
            rows = validation_results[
                (validation_results["Task"] == task)
                & (validation_results["Setting"] == setting)
                & (validation_results["Model"] == "Decision tree")
                & (validation_results["Samples"] == samples)
            ].sort_values("Depth")
            if rows.empty:
                plt.close(fig)
                raise ValueError(f"No depth-comparison results for {task} / {setting} / {samples} samples.")
            bars = ax.bar(rows["Depth"].astype(int).astype(str), rows["F1"], width=0.5)
            ax.set_ylim(0, min(1.1, max(0.12, rows["F1"].max() * 1.25)))
            ax.set_xlabel("Maximum tree depth")
            ax.set_ylabel("Validation F1-score")
            ax.set_title(f"{task} | {setting}", fontsize=14)
            ax.grid(axis="y", alpha=0.18)
            ax.set_axisbelow(True)
            ax.bar_label(bars, fmt="%.4f", padding=3)
    figure_paths.append(finish(
        fig, "03_decision_tree_depth_comparison.png",
        f"2025 validation | Historical weather: {depth_samples} samples at every depth.\n"
        "Each depth uses its own validation-selected threshold; TAF uses forecast inputs.",
        output_dir,
    ))

    # 3. Confusion matrices for the two historical-weather main models.
    for task, filename in [
        ("Delay", "04_arrival_delay_confusion_matrix.png"),
        ("Cancellation", "05_cancellation_confusion_matrix.png"),
    ]:
        row = main_models[task]
        cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]], dtype=int)
        percentages = cm / cm.sum(axis=1, keepdims=True) * 100
        labels = ["No delay", "Delay >= 15 min"] if task == "Delay" else ["Not cancelled", "Cancelled"]
        fig, ax = plt.subplots(figsize=(8.8, 6.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{task}: Confusion Matrix\nHistorical weather | {row['Model']}")
        cellnames = [["True Negative", "False Positive"], ["False Negative", "True Positive"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cellnames[i][j]}\n{cm[i, j]:,}\n{percentages[i, j]:.1f}% of actual class",
                        ha="center", va="center", weight="bold", fontsize=11,
                        color="white" if im.norm(cm[i, j]) > 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Flights")
        figure_paths.append(finish(
            fig, filename,
            f"Jan-Jul 2026 test | n={int(row['Flights']):,} | threshold={row['Threshold']:.2f}\n"
            f"{int(row['Samples'])} historical samples | Model and threshold selected on 2025 validation.",
            output_dir,
        ))

    # 4. Precision-recall curves use complete flight-level scores.
    for title, settings, filename in [
        ("Booking-Time Precision-Recall Curves", ["Schedule only", "Historical weather"],
         "06_booking_precision_recall.png"),
        ("Six-Hour TAF Precision-Recall Curves", ["6h TAF"],
         "07_taf_precision_recall.png"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.3))
        fig.suptitle(title, fontsize=18)
        for ax, task in zip(axes, tasks):
            rows = fitted_results[
                (fitted_results["Task"] == task)
                & fitted_results["Setting"].isin(settings)
            ]
            for _, row in rows.iterrows():
                actual, scores = prediction_data[(task, row["Setting"], row["Model"])]
                precision, recall, _ = precision_recall_curve(actual, scores)
                ap = average_precision_score(actual, scores)
                model_name = "LR" if row["Model"] == "Logistic regression" else "DT"
                label = f"{row['Setting']} / {model_name} (AP={ap:.4f})"
                ax.step(recall, precision, where="post", linewidth=1.8, label=label)
            baseline = test_results[
                (test_results["Task"] == task)
                & (test_results["Setting"] == "Majority class")
            ].iloc[0]
            positive_rate = (baseline["TP"] + baseline["FN"]) / baseline["Flights"]
            ax.axhline(positive_rate, color="gray", linestyle="--", linewidth=1.2,
                       label=f"Positive-class rate ({positive_rate:.4f})")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.03)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(task)
            ax.legend(frameon=False, fontsize=9, loc="upper right")
            ax.grid(alpha=0.18)
        figure_paths.append(finish(
            fig, filename,
            "Jan-Jul 2026 test | LR: logistic regression; DT: decision tree.\n"
            "AP is computed from all flight-level scores. Test curves are descriptive, not used for tuning.",
            output_dir,
        ))

    # 5. Validation F1 versus threshold for the selected main-model configurations.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7))
    fig.suptitle("Historical-Weather Main Models: Threshold Comparison", fontsize=18)
    for ax, task in zip(axes, tasks):
        choice = main_models[task]
        mask = np.ones(len(validation_thresholds), dtype=bool)
        for column in ["Task", "Setting", "Model", "Depth", "Samples"]:
            mask &= validation_thresholds[column].to_numpy() == choice[column]
        curve = validation_thresholds.loc[mask].sort_values("Threshold")
        point = curve[np.isclose(curve["Threshold"], choice["Threshold"])]
        if curve.empty or len(point) != 1:
            plt.close(fig)
            raise ValueError(f"Missing validation threshold sweep for {task}.")
        ax.plot(curve["Threshold"], curve["F1"], marker="o", markersize=4, label="Validation F1")
        ax.axvline(choice["Threshold"], color="tab:orange", linestyle="--",
                   label=f"Selected threshold = {choice['Threshold']:.2f}")
        ax.scatter(point["Threshold"], point["F1"], color="tab:orange", s=55, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, min(1.1, max(0.1, curve["F1"].max() * 1.3)))
        ax.set_xlabel("Classification threshold")
        ax.set_ylabel("Validation F1-score")
        ax.set_title(
            f"{task} | {int(choice['Samples'])} samples | threshold={choice['Threshold']:.2f}",
            fontsize=13,
        )
        ax.grid(alpha=0.18)
    figure_paths.append(finish(
        fig, "08_validation_threshold_comparison.png",
        "2025 validation | Each curve holds the model configuration and sample count fixed.\n"
        "Orange dashed lines mark thresholds selected before evaluating the 2026 test set.",
        output_dir,
    ))

    print(f"Saved {len(figure_paths)} PNGs to {output_dir.resolve()}")
    return figure_paths


if __name__ == "__main__":
    raise SystemExit(
        "Call generate_model_figures() from Modeling.ipynb using the example at the top "
        "of this file. The function needs the result variables in your notebook kernel."
    )
