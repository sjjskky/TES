"""Prepare benchmark annotations and launch TES/Uniform evaluation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cgr_scoring import DATASETS, RUNS, dataset_paths, sample_id

MODELS = {
    "llava_vid": ("LLaVA-Video-7B-Qwen2", "max_frames_num",
                  "device_map=auto,conv_template=chatml_direct,video_decode_backend=decord,overwrite=False"),
    "llava_onevision": ("LLaVA-OneVision-7B", "max_frames_num",
                       "device_map=auto,conv_template=qwen_1_5,model_name=llava_qwen,video_decode_backend=decord"),
    "internvl2_5": ("InternVL2_5_8B", "max_frames_num", "modality=video,device_map=auto"),
    "qwen2_5_vl": ("Qwen2.5-VL-7B-Instruct", "nframes", "device_map=auto,use_flash_attention_2=True"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_rows(dataset, rows, frames, budget):
    use_tes = frames is not None
    if not rows or (use_tes and len(frames) != len(rows)):
        raise ValueError("Annotations and selected frames must have matching nonzero sample counts")
    output = []
    for index, source in enumerate(rows):
        row = dict(source)
        if dataset == "mlvu":
            candidates = [str(value) for value in row["candidates"]]
            answer = str(row["answer"])
            matches = [i for i, option in enumerate(candidates) if option.strip().lower() == answer.strip().lower()]
            if not matches:
                raise ValueError(f"MLVU answer is absent from candidates at sample {index}")
            row.update(answer=chr(ord("A") + matches[0]), answer_text=answer,
                       video_name=row["video"], candidates=candidates, task_type=row["question_id"].split("_")[0])

        chosen = frames[index] if use_tes else []
        if not isinstance(chosen, list) or any(type(i) is not int or i < 0 for i in chosen):
            raise ValueError(f"Invalid frame indices at sample {index}")
        if chosen != sorted(set(chosen)) or len(chosen) > budget:
            raise ValueError(f"Frame indices must be unique, sorted and within budget at sample {index}")
        row.update(frame_idx=chosen, frame_num=budget, use_topk=use_tes)
        row.pop("use_mra", None)
        row.pop("frame_resolutions", None)
        output.append(row)
    return output


def atomic_json(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(rows, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True, choices=[*MODELS, "qwen2_vl"])
    parser.add_argument("--method", required=True, choices=["tes", "uniform"])
    parser.add_argument("--frames", type=int, choices=[8, 16, 32, 64], default=16)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--model_path", type=Path)
    parser.add_argument("--selected_frame_path", type=Path)
    parser.add_argument("--output_path", type=Path)
    parser.add_argument("--annotation_path", type=Path, help="custom output file for --prepare_only")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--num_processes", type=int, default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry_run", action="store_true", help="validate annotations and print the evaluation plan")
    modes.add_argument("--prepare_only", action="store_true", help="write evaluation annotations without inference")
    args = parser.parse_args(argv)
    if args.num_processes < 1:
        parser.error("--num_processes must be positive")
    if args.annotation_path and not args.prepare_only:
        parser.error("--annotation_path requires --prepare_only")

    model = "qwen2_5_vl" if args.model == "qwen2_vl" else args.model
    checkpoint, budget_key, model_options = MODELS[model]
    model_path = (args.model_path or ROOT / "downstream_models" / checkpoint).resolve()
    annotation, videos = dataset_paths(args.dataset)
    annotation = (args.annotations or annotation).resolve()
    videos = (args.videos or videos).resolve()
    rows = read_json(annotation)
    selected_path = None
    chosen = None
    if args.method == "tes":
        default_file = RUNS / "selections" / args.dataset / "blip" / f"{args.dataset}__{args.frames}.json"
        selected_path = (args.selected_frame_path or default_file).resolve()
        if not selected_path.is_file():
            parser.error(f"Selection file is missing: {selected_path}. Generate frames with tes_pipeline.py.")
        selection = read_json(selected_path)
        if isinstance(selection, list):
            chosen = selection
        else:
            if (not isinstance(selection, dict) or selection.get("dataset") != args.dataset
                    or selection.get("frame_budget") != args.frames):
                parser.error("The selection must belong to this benchmark and budget")
            if selection.get("sample_ids") != [sample_id(args.dataset, row) for row in rows]:
                parser.error("The selection sample IDs or row order differ from the benchmark annotations")
            chosen = selection["frames"]
    elif args.selected_frame_path is not None:
        parser.error("--selected_frame_path applies to TES evaluation")

    prepared = prepare_rows(args.dataset, rows, chosen, args.frames)
    run_name = f"{args.dataset}_{args.method}_{args.frames}"
    output = (args.output_path or RUNS / "evaluation" / model / run_name).resolve()
    annotation_path = (args.annotation_path or output / "annotations.json").resolve()
    split = "validation" if args.dataset == "longvideobench" else "test"
    task = "longvideobench_val_v" if args.dataset == "longvideobench" else args.dataset
    model_args = f"pretrained={model_path},{model_options},{budget_key}={args.frames},use_topk={chosen is not None}"
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(args.num_processes),
               "--main_process_port", str(args.port), "-m", "lmms_eval", "--model", model,
               "--model_args", model_args, "--tasks", task, "--batch_size", "1", "--log_samples",
               "--log_samples_suffix", f"{model}_{run_name}", "--output_path", str(output)]
    print(json.dumps({"dataset": args.dataset, "model": model, "method": args.method, "samples": len(rows),
                      "frame_budget": args.frames, "samples_below_budget": sum(len(x) < args.frames for x in chosen or []),
                      "annotations": str(annotation_path), "videos": str(videos)}, indent=2))
    if args.dry_run:
        print(shlex.join(command))
        return
    if not args.prepare_only:
        if not model_path.is_dir():
            raise FileNotFoundError(f"Supply a local model checkpoint: {model_path}")
        if not videos.is_dir():
            raise FileNotFoundError(f"Supply the directory containing benchmark videos: {videos}")
        output.mkdir(parents=True, exist_ok=False)
    atomic_json(annotation_path, prepared)
    if args.prepare_only:
        return
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    environment["TES_EVAL_TASK"] = task
    environment["TES_EVAL_SPLIT"] = split
    environment["TES_EVAL_ANNOTATIONS"] = str(annotation_path)
    environment["TES_EVAL_VIDEOS"] = str(videos)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
