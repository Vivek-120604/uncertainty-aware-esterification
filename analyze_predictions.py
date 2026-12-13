"""Compare predictive errors of the pretrained and fine-tuned checkpoints."""

import argparse
import json

import numpy as np

from esteropt.core import attach, read_rows, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("base")
    parser.add_argument("sft")
    args = parser.parse_args()
    rows = validate(read_rows(args.data))
    output = {}
    for split in ("validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        observed = np.array([float(row["yield_fraction"]) for row in selected])
        output[split] = {"candidates": len(selected), "groups": len({row["study_group"] for row in selected})}
        for name, path in (("base", args.base), ("sft", args.sft)):
            predictions = read_rows(path)
            predicted = attach(selected, predictions)[:, 0]
            errors = predicted - observed
            split_tasks = {row["task_id"] for row in selected}
            mass = [float(pred["label_mass"]) for pred in predictions if pred["task_id"] in split_tasks]
            output[split][name] = {
                "mean_absolute_error": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(errors**2))),
                "mean_answer_token_mass": float(np.mean(mass)),
            }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
