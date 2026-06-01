import os
import csv
import math
import json
import random
import re
from collections import Counter

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import matplotlib.pyplot as plt

# =========================================================
# Config
# =========================================================
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
OUTPUT_DIR = "stability_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEEDS = [1, 2, 3]
BENCHMARKS = ["snli", "mnli", "boolq"]

NUM_EXAMPLES = 500
NUM_SAMPLES = 5
MAX_NEW_TOKENS = 48
MAX_INPUT_LENGTH = 1024

TEMPERATURE = 0.7
TOP_P = 0.9

THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00]
SAVE_EVERYTHING_JSON = True

LABEL_MAP = {
    "entailment": 0,
    "neutral": 1,
    "contradiction": 2
}

# =========================================================
# Reproducibility
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =========================================================
# Load model/tokenizer
# =========================================================
print(f"Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Loading model: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
model.eval()
model.generation_config.pad_token_id = tokenizer.pad_token_id

# =========================================================
# Utility
# =========================================================
def mean_std(values):
    mean = sum(values) / len(values)
    std = (sum((x - mean) ** 2 for x in values) / len(values)) ** 0.5
    return mean, std

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def save_csv(rows, path):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

# =========================================================
# Prompt builders
# =========================================================
def build_snli_prompt(premise: str, hypothesis: str) -> str:
    return (
        "You are solving a natural language inference task.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n\n"
        "Reason briefly and carefully. Then output exactly one final label from:\n"
        "entailment, neutral, contradiction\n\n"
        "Final label:"
    )
def build_mnli_prompt(premise: str, hypothesis: str) -> str:
    return (
        "You are solving a natural language inference task.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n\n"
        "Reason briefly and carefully. Then output exactly one final label from:\n"
        "entailment, neutral, contradiction\n\n"
        "Final label:"
    )

def build_boolq_prompt(question: str, passage: str) -> str:
    return (
        "You are answering a boolean question based on a passage.\n\n"
        f"Passage: {passage}\n\n"
        f"Question: {question}\n\n"
        "Reason briefly and carefully. Then output exactly one final answer from:\n"
        "yes, no\n\n"
        "Final answer:"
    )

# =========================================================
# Label / answer extraction
# =========================================================
def extract_snli_label(text: str):
    text = text.lower().strip()

    for label in LABEL_MAP.keys():
        if text.endswith(label):
            return label

    found = []
    for label in LABEL_MAP.keys():
        idx = text.rfind(label)
        if idx != -1:
            found.append((idx, label))

    if found:
        found.sort(key=lambda x: x[0])
        return found[-1][1]

    return None
def extract_boolq_label(text: str):
    text = text.lower().strip()

    for label in ["yes", "no"]:
        if text.endswith(label):
            return label

    found = []
    for label in ["yes", "no"]:
        idx = text.rfind(label)
        if idx != -1:
            found.append((idx, label))

    if found:
        found.sort(key=lambda x: x[0])
        return found[-1][1]

    return None

# =========================================================
# Generation
# =========================================================
@torch.no_grad()
def generate_one(prompt: str, do_sample: bool = True):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
        padding=True
    ).to(model.device)

    gen_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }

    if do_sample:
        gen_kwargs["temperature"] = TEMPERATURE
        gen_kwargs["top_p"] = TOP_P

    outputs = model.generate(**inputs, **gen_kwargs)
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return text

# =========================================================
# Stability / voting
# =========================================================
def majority_vote(values):
    return Counter(values).most_common(1)[0][0]

def compute_stability(values):
    count = Counter(values)
    most_common = count.most_common(1)[0][1]
    return most_common / len(values)

def entropy_of_votes(values):
    count = Counter(values)
    total = len(values)
    probs = [v / total for v in count.values()]
    entropy = -sum(p * math.log(p + 1e-12) for p in probs)
    max_entropy = math.log(max(len(count), 1)) if len(count) > 1 else 0.0
    return entropy / max_entropy if max_entropy > 0 else 0.0

def margin_of_votes(values):
    count = Counter(values).most_common()
    top1 = count[0][1]
    top2 = count[1][1] if len(count) > 1 else 0
    return (top1 - top2) / len(values)

# =========================================================
# Dataset loaders
# =========================================================
def load_benchmark_dataset(benchmark_name: str):
    if benchmark_name == "snli":
        dataset = load_dataset("snli", split="test")
        dataset = dataset.filter(lambda x: x["label"] != -1)
        return dataset

    if benchmark_name == "mnli":
        dataset = load_dataset("glue", "mnli", split="validation_matched")
        return dataset

    if benchmark_name == "boolq":
        dataset = load_dataset("boolq", split="validation")
        return dataset

    raise ValueError(f"Unsupported benchmark: {benchmark_name}")

# =========================================================
# Per-benchmark processing
# =========================================================
def build_prompt_and_gold(example, benchmark_name: str):
    if benchmark_name == "snli":
        prompt = build_snli_prompt(example["premise"], example["hypothesis"])
        gold = ["entailment", "neutral", "contradiction"][example["label"]]
        return prompt, gold

    if benchmark_name == "mnli":
        prompt = build_mnli_prompt(example["premise"], example["hypothesis"])
        gold = ["entailment", "neutral", "contradiction"][example["label"]]
        return prompt, gold

    if benchmark_name == "boolq":
        prompt = build_boolq_prompt(example["question"], example["passage"])
        gold = "yes" if example["answer"] else "no"
        return prompt, gold

    raise ValueError(f"Unsupported benchmark: {benchmark_name}")

def extract_prediction(text: str, benchmark_name: str):
    if benchmark_name == "snli":
        return extract_snli_label(text)

    if benchmark_name == "mnli":
        return extract_snli_label(text)

    if benchmark_name == "boolq":
        return extract_boolq_label(text)

    raise ValueError(f"Unsupported benchmark: {benchmark_name}")

# =========================================================
# Collect predictions once
# =========================================================
def collect_predictions(dataset, benchmark_name: str, num_examples=100):
    subset = dataset.select(range(min(num_examples, len(dataset))))
    records = []

    for idx, example in enumerate(tqdm(subset, desc=f"Collecting {benchmark_name} predictions")):
        prompt, gold = build_prompt_and_gold(example, benchmark_name)

        single_text = generate_one(prompt, do_sample=False)
        single_pred = extract_prediction(single_text, benchmark_name)

        sampled_outputs = []
        sampled_preds = []

        for _ in range(NUM_SAMPLES):
            out = generate_one(prompt, do_sample=True)
            pred = extract_prediction(out, benchmark_name)
            sampled_outputs.append(out)
            if pred is not None:
                sampled_preds.append(pred)

        if len(sampled_preds) == 0:
            sc_pred = None
            sc_correct = None
            stability = None
            vote_entropy = None
            vote_margin = None
        else:
            sc_pred = majority_vote(sampled_preds)
            sc_correct = int(sc_pred == gold)
            stability = compute_stability(sampled_preds)
            vote_entropy = entropy_of_votes(sampled_preds)
            vote_margin = margin_of_votes(sampled_preds)

        records.append({
            "index": idx,
            "benchmark": benchmark_name,
            "gold": gold,
            "single_pred": single_pred,
            "single_correct": int(single_pred == gold) if single_pred is not None else None,
            "sc_pred": sc_pred,
            "sc_correct": sc_correct,
            "stability": stability,
            "vote_entropy": vote_entropy,
            "vote_margin": vote_margin,
            "parsed_samples": len(sampled_preds),
            "sampled_preds": sampled_preds,
            "single_output": single_text,
            "sampled_outputs": sampled_outputs,
        })

    return records

# =========================================================
# Evaluate one threshold
# =========================================================
def evaluate_threshold(records, threshold):
    total_examples = len(records)

    single_correct = 0
    single_total = 0

    sc_correct = 0
    sc_total = 0

    stab_correct = 0
    stab_total = 0
    abstained_examples = 0

    threshold_rows = []

    for r in records:
        gold = r["gold"]
        single_pred = r["single_pred"]
        sc_pred = r["sc_pred"]
        stability = r["stability"]

        if single_pred is not None:
            single_total += 1
            if single_pred == gold:
                single_correct += 1

        if sc_pred is not None:
            sc_total += 1
            if sc_pred == gold:
                sc_correct += 1

        abstained = None
        stab_pred = None
        stab_correct_flag = None

        if stability is None or sc_pred is None:
            abstained_examples += 1
        else:
            abstained = int(stability < threshold)
            if abstained:
                abstained_examples += 1
            else:
                stab_pred = sc_pred
                stab_total += 1
                stab_correct_flag = int(stab_pred == gold)
                if stab_pred == gold:
                    stab_correct += 1

        threshold_rows.append({
            "index": r["index"],
            "benchmark": r["benchmark"],
            "gold": gold,
            "single_pred": single_pred,
            "sc_pred": sc_pred,
            "stab_pred": stab_pred,
            "stability": stability,
            "vote_entropy": r["vote_entropy"],
            "vote_margin": r["vote_margin"],
            "abstained": abstained,
            "single_correct": r["single_correct"],
            "sc_correct": r["sc_correct"],
            "stab_correct": stab_correct_flag,
        })

    summary = {
        "threshold": threshold,
        "num_examples": total_examples,
        "num_samples": NUM_SAMPLES,
        "single_pass_accuracy": single_correct / single_total if single_total > 0 else 0.0,
        "self_consistency_accuracy": sc_correct / sc_total if sc_total > 0 else 0.0,
        "stability_guided_accuracy": stab_correct / stab_total if stab_total > 0 else 0.0,
        "coverage": stab_total / total_examples if total_examples > 0 else 0.0,
        "abstention_rate": abstained_examples / total_examples if total_examples > 0 else 0.0,
    }

    return summary, threshold_rows

# =========================================================
# Plot accuracy–coverage
# =========================================================
def plot_accuracy_coverage(aggregated_rows, benchmark_name: str, output_dir: str):
    rows = sorted(aggregated_rows, key=lambda x: x["coverage_mean"])

    x = [r["coverage_mean"] for r in rows]
    y = [r["stab_mean"] for r in rows]
    labels = [f"{r['threshold']:.2f}" for r in rows]

    plt.figure(figsize=(7, 5))
    plt.plot(x, y, marker="o")
    for xi, yi, lab in zip(x, y, labels):
        plt.annotate(lab, (xi, yi), textcoords="offset points", xytext=(5, 5))

    plt.xlabel("Coverage")
    plt.ylabel("Stability-Guided Accuracy")
    plt.title(f"Accuracy–Coverage Curve ({benchmark_name.upper()})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"accuracy_coverage_{benchmark_name}.png"), dpi=300)
    plt.close()

# =========================================================
# Run one benchmark
# =========================================================
def run_benchmark(benchmark_name: str):
    print(f"\n================ Benchmark: {benchmark_name.upper()} ================")
    dataset = load_benchmark_dataset(benchmark_name)

    benchmark_dir = os.path.join(OUTPUT_DIR, benchmark_name)
    os.makedirs(benchmark_dir, exist_ok=True)

    all_seed_results = []

    for seed in SEEDS:
        print(f"\n========== Running {benchmark_name.upper()} Seed {seed} ==========")
        set_seed(seed)

        print("Collecting predictions...")
        records = collect_predictions(dataset, benchmark_name, num_examples=NUM_EXAMPLES)

        seed_summaries = []

        for threshold in THRESHOLDS:
            summary, threshold_rows = evaluate_threshold(records, threshold)
            summary["seed"] = seed
            summary["benchmark"] = benchmark_name
            seed_summaries.append(summary)

            threshold_tag = str(threshold).replace(".", "p")
            save_json(
                summary,
                os.path.join(benchmark_dir, f"summary_seed{seed}_threshold_{threshold_tag}.json")
            )
            save_csv(
                threshold_rows,
                os.path.join(benchmark_dir, f"per_example_seed{seed}_threshold_{threshold_tag}.csv")
            )

        all_seed_results.append(seed_summaries)

        if SAVE_EVERYTHING_JSON:
            save_json(records, os.path.join(benchmark_dir, f"full_records_seed{seed}.json"))

    aggregated_results = []

    for i, threshold in enumerate(THRESHOLDS):
        single_accs = []
        sc_accs = []
        stab_accs = []
        coverages = []
        abstentions = []

        for seed_idx in range(len(SEEDS)):
            result = all_seed_results[seed_idx][i]
            single_accs.append(result["single_pass_accuracy"])
            sc_accs.append(result["self_consistency_accuracy"])
            stab_accs.append(result["stability_guided_accuracy"])
            coverages.append(result["coverage"])
            abstentions.append(result["abstention_rate"])

        single_mean, single_std = mean_std(single_accs)
        sc_mean, sc_std = mean_std(sc_accs)
        stab_mean, stab_std = mean_std(stab_accs)
        coverage_mean, coverage_std = mean_std(coverages)
        abstention_mean, abstention_std = mean_std(abstentions)

        aggregated_results.append({
            "benchmark": benchmark_name,
            "threshold": threshold,
            "single_mean": single_mean,
            "single_std": single_std,
            "sc_mean": sc_mean,
            "sc_std": sc_std,
            "stab_mean": stab_mean,
            "stab_std": stab_std,
            "coverage_mean": coverage_mean,
            "coverage_std": coverage_std,
            "abstention_mean": abstention_mean,
            "abstention_std": abstention_std,
        })

    save_json(aggregated_results, os.path.join(benchmark_dir, "aggregated_results.json"))
    save_csv(aggregated_results, os.path.join(benchmark_dir, "aggregated_results.csv"))
    plot_accuracy_coverage(aggregated_results, benchmark_name, benchmark_dir)

    print(f"\n=========== {benchmark_name.upper()} FINAL RESULTS (MEAN ± STD) ===========")
    for r in aggregated_results:
        print(
            f"Threshold={r['threshold']:.2f} | "
            f"Single={r['single_mean']:.4f}±{r['single_std']:.4f} | "
            f"SC={r['sc_mean']:.4f}±{r['sc_std']:.4f} | "
            f"Stab={r['stab_mean']:.4f}±{r['stab_std']:.4f} | "
            f"Coverage={r['coverage_mean']:.4f}±{r['coverage_std']:.4f}"
        )

# =========================================================
# Main
# =========================================================
def main():
    for benchmark_name in BENCHMARKS:
        run_benchmark(benchmark_name)

if __name__ == "__main__":
    main()