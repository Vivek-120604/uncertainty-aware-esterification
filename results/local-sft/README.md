# Local fine-tuning run

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) was fine-tuned with rank-8 LoRA on the Mac’s built-in Apple GPU (PyTorch MPS). The run used 768 synthetic training rows from 12 independent simulator tasks and seed 42. Another 12 tasks were reserved for interval calibration and 12 for testing. The closed-loop evaluation used three seeds and 12 candidate evaluations per task, including four shared initial evaluations.

The adapter and manifest are in `adapter/`. The pretrained checkpoint is identified by model ID and revision in the manifest. Both prediction passes used the same 11 yield bins. The predicted mean and spread are calculated from the model’s probabilities over these bins. The test set contains new tasks from the same generator.

Reproduce from the repository root with `./run_local_sft.sh --device mps --batch-size 16` after installing `requirements-local.txt`. Use `--device cpu` for a run without a GPU. Both backends use the same settings and may differ slightly in floating point results.

To reload the published adapter and generate its predictions from the included simulator data without training again:

```sh
PYTHONPATH=src python -m esteropt.local_sft predict \
    --data results/local-sft/synthetic.csv \
    --adapter results/local-sft/adapter \
    --out work/reloaded-sft.csv
```
