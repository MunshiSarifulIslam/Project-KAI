
import json
from pathlib import Path


DATASET_PATH = (
    Path(__file__).parent / "semantic_grounding_cases.json"
)

VALID_LABELS = {
    "supported",
    "partially_supported",
    "contradicted",
    "unsupported",
    "unverifiable"
}


def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_dataset(dataset):

    assert dataset["dataset_name"]
    assert dataset["version"]

    cases = dataset["cases"]

    assert len(cases) == 12, (
        f"Expected 12 cases, found {len(cases)}"
    )

    case_ids = set()
    label_counts = {
        label: 0 for label in VALID_LABELS
    }

    for case in cases:

        assert case["case_id"], "Missing case ID"

        assert case["case_id"] not in case_ids, (
            f"Duplicate case ID: {case['case_id']}"
        )

        case_ids.add(case["case_id"])

        assert case["claim"].strip(), (
            f"Empty claim in {case['case_id']}"
        )

        assert case["source_id"].strip(), (
            f"Missing source ID in {case['case_id']}"
        )

        assert case["expected_label"] in VALID_LABELS, (
            f"Invalid label in {case['case_id']}"
        )

        assert case["rationale"].strip(), (
            f"Missing rationale in {case['case_id']}"
        )

        if case["expected_label"] == "unverifiable":
            assert not case["source_content"].strip(), (
                f"Unverifiable case should have empty source: "
                f"{case['case_id']}"
            )
        else:
            assert case["source_content"].strip(), (
                f"Missing source content in {case['case_id']}"
            )

        label_counts[case["expected_label"]] += 1

    return {
        "total_cases": len(cases),
        "unique_case_ids": len(case_ids),
        "label_counts": label_counts
    }


if __name__ == "__main__":

    dataset = load_dataset()

    report = validate_dataset(dataset)

    print("All semantic dataset validation tests passed.")

    print("\nDataset Validation Report")
    print("-------------------------")
    print("Total cases:", report["total_cases"])
    print("Unique case IDs:", report["unique_case_ids"])

    for label, count in report["label_counts"].items():
        print(f"{label}: {count}")
