# Beyond Frame Ranking: Temporal Evidence Selection for Long Video Understanding

Temporal Evidence Selection (TES) selects query-relevant frames across temporal regions for long-video question answering.

## Installation

```bash
git clone https://github.com/sjjskky/TES.git
cd TES
conda create -n tes python=3.10 -y
conda activate tes
pip install -r requirements.txt
```

If you use Qwen2.5-VL as the downstream evaluation model, run the following after installing the requirements. `qwen-vl-utils` handles visual inputs, and FlashAttention is enabled by default in the Qwen evaluation script.

```bash
pip install qwen-vl-utils
pip install flash-attn --no-build-isolation
```

## Datasets and Model Weights

**Datasets**

- [LongVideoBench](https://huggingface.co/datasets/longvideobench/LongVideoBench) (validation)
- [MLVU-Test](https://huggingface.co/datasets/MLVU/MLVU_Test) (test set, multiple-choice questions)
- [Video-MME](https://huggingface.co/datasets/lmms-eval/Video-MME) (test)

**Model weights**

- [BLIP-ITM Large COCO](https://huggingface.co/Salesforce/blip-itm-large-coco) (the scorer downloads the LAVIS checkpoint automatically)
- [LLaVA-Video-7B-Qwen2](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2)
- [LLaVA-OneVision-7B](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)
- [InternVL2.5-8B](https://huggingface.co/OpenGVLab/InternVL2_5-8B)
- [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

**Directory layout**

Extract the videos into the folders below and place each downstream checkpoint in its corresponding folder.

```text
TES/
├── datasets/
│   ├── longvideobench/
│   │   ├── lvb_val.json
│   │   └── videos/
│   ├── mlvu/
│   │   ├── MLVU_Test/
│   │   │   └── video/
│   │   └── test-ground-truth/
│   │       └── test_mcq_gt.json
│   └── videomme/
│       ├── data/
│       └── videomme.json
└── downstream_models/
    ├── LLaVA-Video-7B-Qwen2/
    ├── LLaVA-OneVision-7B/
    ├── InternVL2_5_8B/
    └── Qwen2.5-VL-7B-Instruct/
```

## Usage

Run the following commands from the repository root to evaluate LongVideoBench with 16 frames.

```bash
# Score candidate frames
python cgr_scoring.py --dataset_name longvideobench

# Select 16 frames per question
python tes_pipeline.py --dataset_name longvideobench --frame_budget 16

# Evaluate with LLaVA-Video-7B
bash evaluation/scripts/llava_video_7b/longvideobench_tes_llava_video_7b.sh 16
```

To switch datasets, change `--dataset_name` in the first two commands and use the matching TES evaluation script. Pass the same frame budget to the selector and the evaluation script.

By default, frame scores go to `../TES_runs/scores/`, selected frame indices to `../TES_runs/selections/`, and evaluation results to `../TES_runs/evaluation/`.

## License

Original TES code and documentation are released under the [MIT License](LICENSE),
which permits free research and commercial use, modification, and redistribution
provided that the copyright and license notice is retained.

Bundled third-party code retains its respective upstream licenses, including
code in `lavis/`, `llava/`, and `lmms_eval/`. See
[Third-party notices](THIRD_PARTY_NOTICES.md) for details. Datasets and model
weights remain subject to their own licenses and terms.
