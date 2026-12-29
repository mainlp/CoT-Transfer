# CoT-Transfer

Implementation and outputs for *Reasoning that Travels: Dissecting How Chain-of-Thought Transfers Across Models*.

The experiments study how provider-generated reasoning traces transfer across models. A provider first generates a complete trace; cumulative prefixes of that trace are then given to a receiver for either direct answer elicitation or continued reasoning.

## Included

- Provider-side reasoning generation with vLLM
- Progressive prefix construction
- Force-answer evaluation from a fixed prefix
- Free-generation evaluation with receiver-side continuation
- Answer extraction and benchmark scoring
- Experiment entry points for AIME 2024–2026, MMLU-Pro, and ZebraLogic

## Layout

```text
software/
  core/                  Shared model and dataset utilities
  experiments/           Dataset-specific generation and evaluation scripts
  configs/               Sampling configuration
  data/                  Small AIME input files
scripts/                 End-to-end experiment launchers
```

## Datasets

- [AIME 2024–2026](https://huggingface.co/datasets/MathArena): MathArena AIME datasets
- [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)
- [ZebraLogicBench](https://huggingface.co/datasets/allenai/ZebraLogicBench)

MMLU-Pro and ZebraLogicBench are loaded automatically from Hugging Face. AIME is also loaded automatically from the six MathArena datasets when the local file under `software/data/` is absent.

## Setup

The project requires Python 3.12, CUDA, and local access to the selected model checkpoints. With `uv` installed:

```bash
uv sync
```

## Running experiments

The three launchers run the main stages in order:

```bash
bash scripts/run_01_base_performance_all.sh
bash scripts/run_02_force_answer_all.sh
bash scripts/run_03_free_generation_all.sh
```

For a single dataset or model, use the scripts under `software/experiments/`. Before launching a job, check the model paths, GPU settings, and output locations in the relevant script.

Generated outputs are written below `software/runs/` and are intended to remain local experiment artifacts.

## Evaluation modes

### Force-answer

The receiver is given a provider prefix and produces an answer directly. This measures what the available prefix supports without receiver-side continuation.

### Free-generation

The receiver is given a provider prefix and may continue reasoning before producing an answer. This measures whether a partial provider trace can scaffold receiver-side reasoning.

## Citation

```bibtex
@article{DBLP:journals/corr/abs-2605-28913,
  author       = {Xinyuan Cheng and
                  Beiduo Chen and
                  Philipp Mondorf and
                  Barbara Plank},
  title        = {Reasoning that Travels: Dissecting How Chain-of-Thought Transfers
                  Across Models},
  journal      = {CoRR},
  volume       = {abs/2605.28913},
  year         = {2026},
  url          = {https://doi.org/10.48550/arXiv.2605.28913},
  doi          = {10.48550/ARXIV.2605.28913},
  eprinttype   = {arXiv},
  eprint       = {2605.28913},
  timestamp    = {Sun, 14 Jun 2026 17:03:14 +0200},
  biburl       = {https://dblp.org/rec/journals/corr/abs-2605-28913.bib},
  bibsource    = {dblp computer science bibliography,
                  https://dblp.org}
}
```
