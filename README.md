# Temporal Evidence Selection (TES)

TES selects frames for multiple-choice long-video benchmarks. BLIP-ITM scores frames against the question text. CGR refines a stride-3 temporal grid and uses PCHIP to reconstruct unscored positions. TER forms regions around relevance peaks, ERB allocates the frame budget by discounted marginal gain, and CFR selects the highest-scoring frame in each temporal bin and fills remaining gaps.

## Inputs and environment

Use Python 3.10 with NumPy, SciPy, PyTorch, LAVIS, Decord, Pillow, and tqdm for selection. Downstream evaluation uses the bundled lmms-eval adapters and the dependencies required by the chosen model. Supply the benchmark videos and a local downstream model checkpoint. The main evaluation uses LLaVA-Video-7B.

| Benchmark flag | Annotation under `datasets/<dataset>/` | Default video directory under the same benchmark directory |
|---|---|---|
| `longvideobench` | `lvb_val.json` | `videos/` |
| `mlvu` | `test-ground-truth/test_mcq_gt.json` | `MLVU_Test/video/` |
| `videomme` | `videomme.json` | `data/` |

## Generate frame selections and evaluate

Run the commands from the repository root. Intermediate scores, selected frames and evaluation outputs default to the sibling `TES_runs/` directory.

```bash
python cgr_scoring.py --dataset_name longvideobench --videos /path/to/videos --check-inputs
python cgr_scoring.py --dataset_name longvideobench --videos /path/to/videos
python tes_pipeline.py --dataset_name longvideobench --frame_budget 16
python evaluation/run_paper_eval.py --dataset longvideobench --model llava_vid \
  --method tes --frames 16 --videos /path/to/videos --model_path /path/to/LLaVA-Video-7B-Qwen2
```

Run the selector separately for each frame budget. The same three commands work for MLVU and Video-MME with their matching annotations and video directories. If you pass a custom annotation JSON with `--annotations`, use the same file for scoring and evaluation. Use `--dry_run` on the evaluator to validate sample IDs and print the command without loading the model. For a same-budget uniform baseline, pass `--method uniform` to the evaluator. Multiple-choice options are passed to the downstream answering model.

The medium-relevance schedule scores every other candidate in its refinement window. If coarse scores cannot form three distinct clusters, CGR interpolates the available coarse scores. On videos with fewer candidate frames than the requested budget, TES passes the available selected frames in temporal order.
