# Local fine-tuning run

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) was fine-tuned with rank-8 LoRA on the Mac’s built-in Apple GPU (PyTorch MPS). The run used 768 synthetic training rows from 12 independent simulator tasks and seed 42. Another 12 tasks were reserved for interval calibration and 12 for testing. The closed-loop evaluation used three seeds and 12 candidate evaluations per task, including four shared initial evaluations.

The adapter and manifest are in `adapter/`. The pretrained checkpoint is identified by model ID and revision in the manifest. Both prediction passes ran on the CPU with the same 11 yield bins. The predicted mean and spread are calculated from the model’s probabilities over these bins. The test set contains new tasks from the same generator.

Reproduce from the repository root with `./run_local_sft.sh --device mps --batch-size 16` after installing `requirements-local.txt`. Use `--device cpu` for a run without a GPU. Both backends use the same settings and may differ slightly in floating point results.

To reload the published adapter and generate its predictions from the included simulator data without training again:

```sh
PYTHONPATH=src python -m esteropt.local_sft predict \
    --data results/local-sft/synthetic.csv \
    --adapter results/local-sft/adapter \
    --out work/reloaded-sft.csv
```

## Held-out prediction results

| Model | MAE | RMSE | Mean probability on the answer tokens |
|---|---:|---:|---:|
| Pretrained SmolLM2 | 0.1442 | 0.1848 | 0.235 |
| Fine-tuned SmolLM2 | 0.1480 | 0.1785 | 0.991 |

## Optimization results

Lower final regret means the best yield found was closer to the simulator optimum.

| Policy | Mean final regret |
|---|---:|
| Random | 0.1873 |
| BO | 0.0096 |
| Pretrained + BO | 0.0672 |
| Fine-tuned + BO | 0.0061 |
| Gated fine-tuned + BO | 0.0096 |

The uncertainty gate fell back to BO on 100% of its post-initialization decisions. Its mean regret was 0.0034 higher than ungated fine-tuned BO (paired task bootstrap 95% interval [-0.0085, +0.0210]). The ungated fine-tuned arm had lower mean regret than BO, with an interval for their difference that included zero. Simultaneous test-task coverage was 91.7%.

See [prediction metrics](prediction_metrics.json), [benchmark summary](benchmark/summary.json), [per-run results](benchmark/runs.csv), and [individual decisions](benchmark/trace.csv). This run used synthetic data and one training seed. Real measurements and transfer under distribution shift remain untested.
