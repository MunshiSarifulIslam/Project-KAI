
import json
from pathlib import Path


VALID_LABELS = [
    "supported",
    "partially_supported",
    "contradicted",
    "unsupported",
    "unverifiable"
]


def load_gold_dataset(dataset_path=None):
    """Load manually labelled semantic grounding cases."""

    if dataset_path is None:
        dataset_path = (
            Path(__file__).parent / "semantic_grounding_cases.json"
        )

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    return dataset


def calculate_precision(true_positives, false_positives):
    denominator = true_positives + false_positives

    if denominator == 0:
        return 0.0

    return true_positives / denominator


def calculate_recall(true_positives, false_negatives):
    denominator = true_positives + false_negatives

    if denominator == 0:
        return 0.0

    return true_positives / denominator


def calculate_f1(precision, recall):
    denominator = precision + recall

    if denominator == 0:
        return 0.0

    return 2 * precision * recall / denominator


def evaluate_calibration(dataset, predictions):
    """
    Compare semantic judge predictions against gold labels.

    predictions format:
    {
        "SG-001": "supported",
        "SG-002": "supported"
    }
    """

    cases = dataset.get("cases", [])

    if not cases:
        raise ValueError("Gold dataset contains no evaluation cases.")

    case_ids = [case["case_id"] for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Gold dataset contains duplicate case IDs.")

    expected_ids = set(case_ids)
    prediction_ids = set(predictions.keys())

    if expected_ids != prediction_ids:
        missing = sorted(expected_ids - prediction_ids)
        extra = sorted(prediction_ids - expected_ids)

        raise ValueError(
            f"Prediction IDs do not match dataset. "
            f"Missing: {missing}; Extra: {extra}"
        )

    for case_id, predicted_label in predictions.items():
        if predicted_label not in VALID_LABELS:
            raise ValueError(
                f"Invalid prediction label for {case_id}: "
                f"{predicted_label}"
            )

    confusion_matrix = {
        actual: {
            predicted: 0 for predicted in VALID_LABELS
        }
        for actual in VALID_LABELS
    }

    case_results = []
    correct_predictions = 0

    for case in cases:

        case_id = case["case_id"]
        expected = case["expected_label"]
        predicted = predictions[case_id]

        if expected not in VALID_LABELS:
            raise ValueError(
                f"Invalid gold label for {case_id}: {expected}"
            )

        is_correct = expected == predicted

        if is_correct:
            correct_predictions += 1

        confusion_matrix[expected][predicted] += 1

        case_results.append({
            "case_id": case_id,
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct
        })

    total_cases = len(cases)

    accuracy = correct_predictions / total_cases

    class_metrics = {}

    for label in VALID_LABELS:

        true_positives = confusion_matrix[label][label]

        false_positives = sum(
            confusion_matrix[actual][label]
            for actual in VALID_LABELS
            if actual != label
        )

        false_negatives = sum(
            confusion_matrix[label][predicted]
            for predicted in VALID_LABELS
            if predicted != label
        )

        precision = calculate_precision(
            true_positives,
            false_positives
        )

        recall = calculate_recall(
            true_positives,
            false_negatives
        )

        f1 = calculate_f1(precision, recall)

        class_metrics[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": sum(confusion_matrix[label].values())
        }

    macro_precision = sum(
        item["precision"] for item in class_metrics.values()
    ) / len(VALID_LABELS)

    macro_recall = sum(
        item["recall"] for item in class_metrics.values()
    ) / len(VALID_LABELS)

    macro_f1 = sum(
        item["f1_score"] for item in class_metrics.values()
    ) / len(VALID_LABELS)

    return {
        "total_cases": total_cases,
        "correct_predictions": correct_predictions,
        "incorrect_predictions": total_cases - correct_predictions,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "class_metrics": class_metrics,
        "confusion_matrix": confusion_matrix,
        "case_results": case_results
    }
