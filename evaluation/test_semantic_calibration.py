
from unittest import result

from evaluation.semantic_calibration import (
    load_gold_dataset,
    evaluate_calibration
)


# Fixed mock predictions.
# These are test inputs, not real LLM judge decisions.
MOCK_PREDICTIONS = {
    "SG-001": "supported",
    "SG-002": "supported",
    "SG-003": "contradicted",
    "SG-004": "partially_supported",
    "SG-005": "supported",
    "SG-006": "contradicted",
    "SG-007": "supported",       # Intentionally incorrect
    "SG-008": "contradicted",
    "SG-009": "supported",
    "SG-010": "unverifiable",
    "SG-011": "supported",       # Intentionally incorrect
    "SG-012": "supported",
    "SG-013": "unsupported"
}


def run_tests():

    dataset = load_gold_dataset()

    result = evaluate_calibration(
        dataset=dataset,
        predictions=MOCK_PREDICTIONS
    )

    # Basic evaluation checks.
    assert result["confusion_matrix"]["partially_supported"]["supported"] == 2

    assert result["confusion_matrix"]["supported"]["supported"] == 5
    assert result["confusion_matrix"]["partially_supported"]["partially_supported"] == 1
    assert result["confusion_matrix"]["contradicted"]["contradicted"] == 3
    assert result["confusion_matrix"]["unsupported"]["unsupported"] == 1
    assert result["confusion_matrix"]["unverifiable"]["unverifiable"] == 1

    # Verify that partial-support mistakes are detected.
    assert result["confusion_matrix"]["partially_supported"]["supported"] == 2

    # Verify correct classification counts.
    assert result["confusion_matrix"]["supported"]["supported"] == 5
    assert result["confusion_matrix"]["contradicted"]["contradicted"] == 3
    assert result["confusion_matrix"]["unsupported"]["unsupported"] == 1
    assert result["confusion_matrix"]["unverifiable"]["unverifiable"] == 1

    # Verify metrics are calculated for every label.
    assert len(result["class_metrics"]) == 5

    for label in result["class_metrics"]:
        metrics = result["class_metrics"][label]

        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1_score"] <= 1

    # Verify macro metrics.
    assert 0 <= result["macro_precision"] <= 1
    assert 0 <= result["macro_recall"] <= 1
    assert 0 <= result["macro_f1"] <= 1

    print("All semantic calibration tests passed.")

    print("\nSemantic Judge Calibration Report")
    print("---------------------------------")
    print("Total cases:", result["total_cases"])
    print("Correct predictions:", result["correct_predictions"])
    print("Incorrect predictions:", result["incorrect_predictions"])
    print("Accuracy:", result["accuracy"] * 100, "%")
    print("Macro precision:", result["macro_precision"])
    print("Macro recall:", result["macro_recall"])
    print("Macro F1:", result["macro_f1"])

    print("\nPer-Class Metrics")

    for label, metrics in result["class_metrics"].items():
        print(
            f"{label}: "
            f"Precision={metrics['precision']}, "
            f"Recall={metrics['recall']}, "
            f"F1={metrics['f1_score']}, "
            f"Support={metrics['support']}"
        )

    print("\nConfusion Matrix")
    print("Rows = Expected | Columns = Predicted")

    labels = result["confusion_matrix"]

    print("Expected / Predicted | " + " | ".join(labels))

    for actual, predictions in labels.items():
        values = [
            str(predictions[predicted])
            for predicted in labels
        ]

        print(actual + " | " + " | ".join(values))

    print("\nIncorrect Predictions")

    for item in result["case_results"]:
        if not item["correct"]:
            print(
                f"{item['case_id']}: "
                f"Expected={item['expected']}, "
                f"Predicted={item['predicted']}"
            )


if __name__ == "__main__":
    run_tests()
