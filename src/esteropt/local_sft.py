"""Local LoRA on a pretrained causal LM, with a fixed numeric answer vocabulary."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from .core import file_hash, read_rows, validate, write_rows

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
LABELS = "ABCDEFGHIJK"
LEVELS = np.linspace(0, 1, len(LABELS))
RANK = 8
MAX_LENGTH = 192


class LoRA(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.original(hidden) + 2 * self.up(self.down(hidden))


def add_lora(model, layers):
    if not 1 <= layers <= len(model.model.layers):
        raise ValueError("Invalid number of LoRA layers")
    model.requires_grad_(False)
    for layer in model.model.layers[-layers:]:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, LoRA(getattr(layer.self_attn, name)))
    return {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}


def encode(tokenizer, rows):
    mapping = ", ".join(f"{label}={value:.1f}" for label, value in zip(LABELS, LEVELS))
    encoded = []
    for row in rows:
        question = (
            f"Estimate esterification yield. Choose one letter ({mapping}). "
            f"Reaction: {row['reaction_type']}. Enzyme: {row.get('enzyme') or 'none'}. "
            f"Descriptor: {float(row['task_descriptor']):.3f}. "
            f"Temperature: {float(row['temperature_c']):g} C. "
            f"Alcohol:acid ratio: {float(row['molar_ratio']):g}. "
            f"Time: {float(row['time_h']):g} h. Reply with just the letter."
        )
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True
        )
        if len(ids) > MAX_LENGTH:
            raise ValueError(f"Input exceeds {MAX_LENGTH} tokens for {row['task_id']}")
        encoded.append(ids)
    return encoded


def batches(examples, batch_size):
    for start in range(0, len(examples), batch_size):
        yield examples[start:start + batch_size]


def next_logits(model, tokenizer, examples, device):
    lengths = torch.tensor([len(ids) for ids in examples], device=device)
    inputs = tokenizer.pad({"input_ids": examples}, return_tensors="pt").to(device)
    hidden = model.model(**inputs, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(examples), device=device), lengths - 1]
    return model.get_output_embeddings()(last)


@torch.inference_mode()
def predict(model, tokenizer, rows, batch_size, label_ids, device):
    model.eval()
    encoded = encode(tokenizer, rows)
    predictions = []
    for row_batch, token_batch in zip(batches(rows, batch_size), batches(encoded, batch_size)):
        logits = next_logits(model, tokenizer, token_batch, device).float()
        option_logits = logits[:, label_ids]
        probs = option_logits.softmax(dim=-1).cpu().numpy()
        mass = (option_logits.logsumexp(-1) - logits.logsumexp(-1)).exp().cpu().numpy()
        for row, weights, label_mass in zip(row_batch, probs, mass):
            mean = float(np.clip(weights @ LEVELS, 0, 1))
            spread = float(np.sqrt(weights @ (LEVELS - mean) ** 2))
            predictions.append({
                "task_id": row["task_id"], "candidate_id": row["candidate_id"],
                "mean": mean, "spread": spread, "label_mass": float(label_mass),
            })
        if len(predictions) % (20 * batch_size) == 0:
            print(f"Scored {len(predictions)} of {len(rows)} candidates", flush=True)
    return predictions


def train(model, tokenizer, rows, args, label_ids, device):
    adapters = add_lora(model, args.layers)
    model.to(device)
    model.train()
    encoded = encode(tokenizer, rows)
    labels = [label_ids[int(np.argmin(abs(LEVELS - float(row["yield_fraction"]))))] for row in rows]
    optimizer = torch.optim.AdamW(list(adapters.values()), lr=args.learning_rate)
    rng = random.Random(args.seed)
    history = []
    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        losses = []
        for index_batch in batches(order, args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = next_logits(model, tokenizer, [encoded[i] for i in index_batch], device)
            target = torch.tensor([labels[i] for i in index_batch], device=device)
            loss = F.cross_entropy(logits.float(), target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if len(losses) % 20 == 0:
                print(f"Epoch {epoch+1}, batch {len(losses)}: loss {np.mean(losses[-20:]):.4f}", flush=True)
        mean = float(np.mean(losses))
        history.append({"epoch": epoch+1, "steps": len(losses), "train_loss": mean})
        print(f"Epoch {epoch+1} complete: train loss {mean:.4f}", flush=True)
    return adapters, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "predict"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, help="Optional local snapshot of the pinned model")
    parser.add_argument("--adapter", type=Path, help="Adapter directory for inference")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.threads) < 1 or args.learning_rate <= 0:
        parser.error("Batch size, epochs, threads and learning rate must be positive")
    if args.mode == "train" and args.adapter:
        parser.error("--adapter is only for predict")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("This PyTorch session does not have an available MPS device")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    rows = validate(read_rows(args.data))
    data_sha = file_hash(args.data)
    source = str(args.model_dir or MODEL_ID)
    options = {"local_files_only": True} if args.model_dir else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    ids = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    if any(len(tokens) != 1 for tokens in ids) or len({tokens[0] for tokens in ids}) != len(ids):
        raise ValueError("The tokenizer must encode each answer letter as a distinct single token")
    label_ids = [tokens[0] for tokens in ids]
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32, **options).to(device)
    manifest = {
        "model": MODEL_ID, "revision": REVISION, "data_sha256": data_sha,
        "device": str(device), "seed": args.seed, "torch": torch.__version__,
        "transformers": transformers_version, "batch_size": args.batch_size, "threads": args.threads,
        "labels": dict(zip(LABELS, LEVELS.round(1).tolist())),
        "local_snapshot": str(args.model_dir) if args.model_dir else None,
    }
    if args.mode == "train":
        train_rows = [row for row in rows if row["split"] == "train"]
        if not train_rows:
            raise ValueError("No training rows")
        adapters, history = train(model, tokenizer, train_rows, args, label_ids, device)
        args.out.mkdir(parents=True, exist_ok=True)
        weights = args.out / "adapter.safetensors"
        save_file({name: value.detach().cpu().contiguous() for name, value in adapters.items()}, weights)
        manifest.update(
            layers=args.layers, rank=RANK, scale=2, learning_rate=args.learning_rate, epochs=args.epochs,
            train_rows=len(train_rows), train_groups=len({row["study_group"] for row in train_rows}),
            trainable_parameters=sum(parameter.numel() for parameter in adapters.values()),
            adapter_sha256=file_hash(weights), history=history,
        )
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        if args.adapter:
            training = json.loads((args.adapter / "manifest.json").read_text())
            weights = args.adapter / "adapter.safetensors"
            if (
                training["revision"] != REVISION or training["data_sha256"] != data_sha
                or training["rank"] != RANK or training["adapter_sha256"] != file_hash(weights)
            ):
                raise ValueError("Adapter manifest does not match the model, dataset or weights")
            adapters = add_lora(model, training["layers"])
            model.to(device)
            checkpoint = load_file(weights)
            if adapters.keys() != checkpoint.keys():
                raise ValueError("Adapter parameter names differ from the model")
            with torch.no_grad():
                for name, parameter in adapters.items():
                    parameter.copy_(checkpoint[name])
            manifest["adapter_sha256"] = training["adapter_sha256"]
        evaluation_rows = [row for row in rows if row["split"] in ("validation", "test")]
        write_rows(args.out, predict(model, tokenizer, evaluation_rows, args.batch_size, label_ids, device))
        manifest["predictions_sha256"] = file_hash(args.out)
        args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote {len(evaluation_rows)} predictions to {args.out}", flush=True)


if __name__ == "__main__":
    main()
