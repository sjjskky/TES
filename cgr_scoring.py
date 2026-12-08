"""Score benchmark candidate frames with the paper's question-only BLIP-ITM CGR."""
import argparse
import json
import math
import os
import tempfile
from pathlib import Path

from tes import reconstruct_relevance

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "TES_runs"
DATASETS = {
    "longvideobench": ("lvb_val.json", "videos", "id", "video_path", ""),
    "mlvu": ("test-ground-truth/test_mcq_gt.json", "MLVU_Test/video", "question_id", "video", ""),
    "videomme": ("videomme.json", "data", "question_id", "videoID", ".mp4"),
}


def write_run_json(path, data):
    """Publish a complete run file without replacing an earlier output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False)
            stream.flush()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def dataset_paths(dataset, dataset_path=None):
    root = dataset_path or ROOT / "datasets" / dataset
    annotation, videos, *_ = DATASETS[dataset]
    return root / annotation, root / videos


def sample_id(dataset, row):
    return str(row[DATASETS[dataset][2]])


def read_samples(dataset, annotation, videos):
    rows = json.loads(annotation.read_text(encoding="utf-8"))
    samples = []
    _, _, _, video_key, suffix = DATASETS[dataset]
    for row in rows:
        question = row["question"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing question in {sample_id(dataset, row)}")
        video = (videos / (row[video_key] + suffix)).resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        samples.append((sample_id(dataset, row), video, question))
    if not samples or len({sample[0] for sample in samples}) != len(samples):
        raise ValueError("Expected nonempty benchmark annotations with unique sample IDs")
    return samples


def candidate_indices(reader):
    fps = float(reader.get_avg_fps())
    if not len(reader) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a readable video with a positive frame rate")
    return sorted({
        min(round(second * fps), len(reader) - 1)
        for second in range(math.ceil(len(reader) / fps))
    })


class BlipITM:
    def __init__(self, device, batch_size):
        import torch
        from lavis.models import load_model_and_preprocess
        from PIL import Image

        self.model, processors, text_processors = load_model_and_preprocess(
            "blip_image_text_matching", "large", is_eval=True, device=device
        )
        self.transform = processors["eval"]
        self.transform_text = text_processors["eval"]
        self.device = device
        self.batch_size = batch_size
        self.torch = torch
        self.image_from_array = Image.fromarray

    def prepare_question(self, question):
        return self.transform_text(question)

    def score(self, reader, indices, question):
        scores = []
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start:start + self.batch_size]
            decoded = reader.get_batch(batch)
            # LAVIS can switch Decord's bridge to PyTorch during import.
            frames = decoded.detach().cpu().numpy() if self.torch.is_tensor(decoded) else decoded.asnumpy()
            images = self.torch.stack([self.transform(self.image_from_array(frame)) for frame in frames])
            with self.torch.inference_mode():
                logits = self.model(
                    {"image": images.to(self.device), "text_input": [question] * len(batch)},
                    match_head="itm",
                )
                scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
        return scores


def score_video(reader, question, scorer):
    indices = candidate_indices(reader)
    text = scorer.prepare_question(question)

    def observe(positions):
        return scorer.score(reader, [indices[pos] for pos in positions], text)

    scores, calls = reconstruct_relevance(len(indices), observe)
    return indices, scores.tolist(), calls


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_name", choices=DATASETS, default="longvideobench")
    parser.add_argument("--dataset_path", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--output_file", type=Path, default=RUNS / "scores", help="output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_frames", type=int, default=32)
    parser.add_argument("--video_threads", type=int, default=4)
    parser.add_argument("--check-inputs", action="store_true", help="validate dataset paths without loading BLIP")
    args = parser.parse_args()
    if args.batch_frames < 1 or args.video_threads < 1:
        parser.error("Batch size and video thread count must be positive")
    annotation, videos = dataset_paths(args.dataset_name, args.dataset_path)
    samples = read_samples(args.dataset_name, args.annotations or annotation, args.videos or videos)
    if args.check_inputs:
        print(f"{args.dataset_name}: validated {len(samples)} question/video pairs")
        return

    from decord import VideoReader, cpu
    from tqdm import tqdm

    path = args.output_file / args.dataset_name / "blip" / "scores.json"
    if path.exists():
        parser.error(f"Output exists: {path}. Use a new --output_file directory.")
    scorer = BlipITM(args.device, args.batch_frames)
    results = []
    candidate_count = itm_calls = 0
    for identity, video, question in tqdm(samples, desc="BLIP-ITM CGR"):
        reader = VideoReader(str(video), ctx=cpu(0), num_threads=args.video_threads)
        frames, scores, calls = score_video(reader, question, scorer)
        results.append({"id": identity, "frames": frames, "scores": scores})
        candidate_count += len(frames)
        itm_calls += calls
    data = {"dataset": args.dataset_name, "samples": results}
    write_run_json(path, data)
    print(f"{path} | {itm_calls} BLIP-ITM calls for {candidate_count} candidates")


if __name__ == "__main__":
    main()
