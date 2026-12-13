# Uncertainty-Aware Fine-Tuning of Large Language Models for Autonomous Bioprocess Optimization and Experimental Design: A Case Study in Esterification

A simulation-first final-year research project. The implemented case is an **arbitrary synthetic chemical esterification response**, not enzymatic chemistry, validated kinetics, real data, a robot, or a physical laboratory. “Autonomous” means software chooses the next point in a finite, pre-enumerated virtual pool. The optional data schema permits enzymatic studies, but they must be analyzed separately and need appropriate descriptors and verified measurements.

**Hypothesis.** Compared with the same SFT predictor used without gating, accepting its highest-scoring candidate among the top eight BO candidates only when its validation-calibrated predictive interval is sufficiently narrow and its nearest-training-point distance is below a validation-derived threshold, otherwise using constrained GP Bayesian optimization (BO), reduces final simple regret on held-out study groups under distribution shift. The competing possibility is that the gate rejects useful proposals, or does not protect against confident errors. This is a proposed hypothesis, not an established result or a claim of first use. See [protocol](docs/PROTOCOL.md) and [literature](docs/LITERATURE.md).

## Local language model fine-tuning

This workflow fine-tunes the pretrained [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) model with LoRA on a CPU or on Apple Silicon’s built-in GPU. It saves the adapter, compares the frozen base model with the adapted model on the same held-out study groups, and runs the original matched-budget benchmark. Python 3.10–3.13 is recommended with the pinned PyTorch version. A first run downloads the model and tokenizer. On an Apple Silicon Mac, add `--device mps` to use the built-in GPU. For an offline run, pass `--model-dir /path/to/pinned/snapshot`.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-local.txt
./run_local_sft.sh
```

The trained adapter and results from the completed run are in [results/local-sft](results/local-sft/README.md). The training target is one model token corresponding to a yield bin (0.0 to 1.0 in increments of 0.1). Both versions score the same 11 tokens, using their conditional distribution to compute the mean and spread. The prediction file also records total probability mass on those answer tokens to show how much the restriction affects the base model. Spread is calibrated on separate validation groups. This run measures performance on the synthetic simulator.

## CPU quick start

Python 3.10+; from this directory:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python -m esteropt.cli generate --out work/synthetic.csv --tasks 12 --seed 42
python -m esteropt.cli validate --data work/synthetic.csv
python -m esteropt.cli dummy-predict --data work/synthetic.csv --out work/mock.csv
python -m esteropt.cli calibrate --data work/synthetic.csv --predictions work/mock.csv --out work/calibration.json
python -m esteropt.cli benchmark --config configs/demo.json --data work/synthetic.csv --pretrained work/mock.csv --sft work/mock.csv --calibration work/calibration.json --out work/demo
python -m unittest discover -s tests -v
```

The demo deliberately uses the **same hand-coded mock predictions** for both LLM arms, so these labels in its output exercise software paths only; they are not pretrained/SFT results and cannot test the hypothesis. The generator exposes its own artificial relationship to that mock predictor. `work/demo/trace.csv`, `runs.csv`, `summary.json`, and `manifest.json` are generated locally. Results for the separate local language model run are linked above. Calibrate only on validation tasks, then lock the interval-width gate, OOD threshold, model and config before testing.

## Actual LLM workflow (optional CUDA GPU)

Install a compatible CUDA PyTorch build, then `pip install -r requirements-gpu.txt`. Select an instruction model with a chat template and `q_proj`/`v_proj` modules, such as Qwen/Qwen2.5-0.5B-Instruct; record its license and immutable 40-character Hugging Face commit in `REV` (do not use a moving branch). Data and model downloads require access. Run:

```sh
MODEL=Qwen/Qwen2.5-0.5B-Instruct
REV=REPLACE_WITH_40_CHARACTER_MODEL_COMMIT
python -m esteropt.llm train --data work/synthetic.csv --model "$MODEL" --revision "$REV" --out work/adapter
python -m esteropt.llm predict --data work/synthetic.csv --model "$MODEL" --revision "$REV" --out work/pretrained.csv
python -m esteropt.llm predict --data work/synthetic.csv --model "$MODEL" --revision "$REV" --adapter work/adapter --out work/sft.csv
python -m esteropt.cli calibrate --data work/synthetic.csv --predictions work/sft.csv --out work/sft-calibration.json
python -m esteropt.cli benchmark --config configs/demo.json --data work/synthetic.csv --pretrained work/pretrained.csv --sft work/sft.csv --calibration work/sft-calibration.json --out work/llm-benchmark
```

Replace the `REV` value with an actual 40-character commit before executing. Inference predicts every candidate in validation and test before the loop, without test outcomes. Multiple stochastic numeric generations provide dispersion; the parser stops on malformed output rather than inventing a value. This may require prompt/model adjustment on training/validation data only. Train reads **only train rows**, uses 4-bit NF4 LoRA and loss only on assistant output. The default models are not tested here and GPU memory needs depend on hardware and versions. Save the manifests, hardware/CUDA details, package lock and model license with each run. Model pretraining contamination cannot be ruled out. LLM calls and tokens are not matched to BO's compute cost; experimental evaluations are matched.

## Real-data ingestion

Provide one CSV row per distinct candidate in each **fully measured finite pool**; use the fields and types in [schema](data/SCHEMA.md). Run `validate` before generating predictions. Assign disjoint study groups to train/validation/test before model selection. Each test task must be a genuinely independent campaign; carry the original study and assay provenance and rights. Yield and units must be normalized only from documented sources. Constraints are the **listed feasible pool**: BO and LLM can select only these candidates. Neither this offline replay nor the checks verify physical safety. Do not mix chemical and enzymatic reaction records in a pooled analysis without additional controls and a justified representation. Real-data quality and task counts may not support formal inference; no data are bundled.

## Layout and limitations

`core.py`: data checks, simulator, conformal score, distance gate and GP expected improvement; `cli.py`: workflows and summaries; `llm.py`: GPU training/prediction; `tests/`: invariants. The calibration uses the maximum standardized absolute error per validation task and a finite-sample split-conformal quantile. Simultaneous coverage requires exchangeable independent task groups; there is no general coverage guarantee under distribution shift. The nearest-neighbor cutoff is a heuristic, not a certified OOD detector. The per-point intervals and candidate gate ignore model error correlations. Constraints and known optimum are defined only over the finite input pool. Initial observations count toward the total budget. No wet-lab execution, external automation, or calibrated safety guarantees are included.
