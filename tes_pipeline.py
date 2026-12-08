"""Apply paper TES region modeling, budgeting and frame realization to CGR scores."""
import argparse
import json
from pathlib import Path

from cgr_scoring import DATASETS, RUNS, write_run_json
from tes import select_positions


def select_samples(samples, budget):
    selections = []
    for sample in samples:
        frames = sample["frames"]
        scores = sample["scores"]
        if (len(frames) != len(scores) or not frames
                or any(type(index) is not int or index < 0 for index in frames)
                or frames != sorted(set(frames))):
            raise ValueError(f"Invalid score/frame pairs for sample {sample['id']}")
        selections.append([frames[position] for position in select_positions(scores, budget)])
    return selections


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_name", choices=DATASETS, default="longvideobench")
    parser.add_argument("--score_path", type=Path)
    parser.add_argument("--frame_budget", type=int, choices=[8, 16, 32, 64], default=16)
    parser.add_argument("--output_file", type=Path, default=RUNS / "selections", help="output directory")
    args = parser.parse_args()
    score_path = args.score_path or RUNS / "scores" / args.dataset_name / "blip" / "scores.json"
    scored = json.loads(score_path.read_text(encoding="utf-8"))
    if scored.get("dataset") != args.dataset_name:
        parser.error("Scores belong to a different benchmark")
    samples = scored["samples"]
    ids = [sample["id"] for sample in samples]
    if not ids or len(set(ids)) != len(ids):
        parser.error("Expected nonempty scores with unique sample IDs")

    path = args.output_file / args.dataset_name / "blip" / f"{args.dataset_name}__{args.frame_budget}.json"
    if path.exists():
        parser.error(f"Output exists: {path}. Use a new --output_file directory.")
    result = {
        "dataset": args.dataset_name,
        "frame_budget": args.frame_budget,
        "sample_ids": ids,
        "frames": select_samples(samples, args.frame_budget),
    }
    write_run_json(path, result)
    print(f"{path} | {len(ids)} selections")


if __name__ == "__main__":
    main()
