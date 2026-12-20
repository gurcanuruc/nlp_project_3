"""NLP Project III: Map-Reduce summarization of a long document with Ollama.

Full run : python summarize.py --chunk-tokens 1500
Demo run : python summarize.py --chunk-tokens 1500 --part-tokens 8000
"""
import argparse
import json
import random
import re
import time

import ollama
from datasets import load_dataset
from rouge_score import rouge_scorer
from transformers import AutoTokenizer

MODEL = "qwen2.5:3b"
TOKENIZER = "Qwen/Qwen2.5-3B-Instruct"
NUM_CTX = 4096
SEED = 42
TEMPERATURE = 0.0
MAP_OUT = 300      # max tokens of each chunk summary
FINAL_OUT = 1000    # max tokens of the final summary
MARGIN = 200       # room for instructions and chat template

MAP_PROMPT = (
    "Summarize this part of a government report in one dense paragraph. "
    "Keep key findings, numbers, names and recommendations. "
    "Use only information from the text.\n\nTEXT:\n{text}"
)
REDUCE_PROMPT = (
    "Below are summaries of consecutive parts of one government report, in order. "
    "Write a single coherent summary of the whole report in about 500 words. "
    "Cover the beginning, middle and end. Use only information from the summaries."
    "\n\nSUMMARIES:\n{text}"
)
BASELINE_PROMPT = (
    "Summarize this government report in about 500 words. "
    "Use only information from the text.\n\nTEXT:\n{text}"
)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)


def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def truncate(text, max_tokens):
    ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
    return tokenizer.decode(ids)


def load_document(min_tokens=10000, max_tokens=14000):
    """First test report that is much longer than num_ctx but still quick to run."""
    rows = load_dataset("ccdv/govreport-summarization", split="test")
    for index, row in enumerate(rows):
        if min_tokens <= count_tokens(row["report"]) <= max_tokens:
            return {**row, "id": f"test-{index}"}
    raise ValueError("No report in the requested length range")


def split_units(text):
    """Split into sentences (paragraph breaks also end a unit)."""
    units = re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z\"'(])", text)
    return [u.strip() for u in units if u.strip()]


def chunk_text(text, chunk_tokens):
    """Greedily pack whole sentences into chunks of at most chunk_tokens."""
    chunks, current, size = [], [], 0
    for unit in split_units(text):
        n = count_tokens(unit) + 1
        if current and size + n > chunk_tokens:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(unit)
        size += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def generate(prompt, max_out):
    response = ollama.generate(
        model=MODEL,
        prompt=prompt,
        options={
            "num_ctx": NUM_CTX,
            "num_predict": max_out,
            "temperature": TEMPERATURE,
            "seed": SEED,
        },
    )
    print(f"    prompt tokens: {response['prompt_eval_count']}, "
          f"output tokens: {response['eval_count']}")
    return response["response"].strip()


def reduce_summaries(summaries):
    """Reduce; if the summaries do not fit in the window, merge them in groups first."""
    budget = NUM_CTX - FINAL_OUT - MARGIN
    while count_tokens("\n\n".join(summaries)) > budget:
        print("  Summaries do not fit, adding an intermediate reduce level")
        groups = chunk_groups(summaries, budget)
        summaries = [generate(REDUCE_PROMPT.format(text="\n\n".join(g)), MAP_OUT)
                     for g in groups]
    return generate(REDUCE_PROMPT.format(text="\n\n".join(summaries)), FINAL_OUT)


def chunk_groups(summaries, budget):
    groups, current = [], []
    for s in summaries:
        if current and count_tokens("\n\n".join(current + [s])) > budget:
            groups.append(current)
            current = []
        current.append(s)
    groups.append(current)
    return groups


def rouge(reference, summary):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, summary)
    return {k: {"P": round(v.precision, 3), "R": round(v.recall, 3),
                "F1": round(v.fmeasure, 3)} for k, v in scores.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-tokens", type=int, default=1500)
    parser.add_argument("--part-tokens", type=int, help="use only the first N tokens")
    parser.add_argument("--shuffle", action="store_true", help="shuffle before reduce")
    args = parser.parse_args()
    if args.chunk_tokens + MAP_OUT + MARGIN > NUM_CTX:
        parser.error("chunk-tokens is too large for num_ctx")

    row = load_document()
    document = row["report"]
    if args.part_tokens:
        document = truncate(document, args.part_tokens)
    print(f"Document id: {row['id']}")
    print(f"Document tokens: {count_tokens(document)}, num_ctx: {NUM_CTX}")

    chunks = chunk_text(document, args.chunk_tokens)
    print(f"Chunks: {len(chunks)} (max {args.chunk_tokens} tokens)")

    start = time.time()
    summaries = []
    for i, chunk in enumerate(chunks, 1):
        print(f"\n[MAP {i}/{len(chunks)}] {count_tokens(chunk)} tokens")
        summaries.append(generate(MAP_PROMPT.format(text=chunk), MAP_OUT))
        print(summaries[-1])

    ordered = summaries[:]
    if args.shuffle:
        random.Random(SEED).shuffle(ordered)
    print("\n[REDUCE]")
    final = reduce_summaries(ordered)
    pipeline_time = time.time() - start
    print(final)

    print("\n[BASELINE: truncated beginning only]")
    head = truncate(document, NUM_CTX - FINAL_OUT - MARGIN)
    start = time.time()
    baseline = generate(BASELINE_PROMPT.format(text=head), FINAL_OUT)
    baseline_time = time.time() - start
    print(baseline)

    results = {
        "model": MODEL, "num_ctx": NUM_CTX, "seed": SEED, "temperature": TEMPERATURE,
        "document_id": row["id"], "document_tokens": count_tokens(document),
        "chunk_tokens": args.chunk_tokens, "num_chunks": len(chunks),
        "pipeline_seconds": round(pipeline_time, 1),
        "baseline_seconds": round(baseline_time, 1),
        "rouge_pipeline": rouge(row["summary"], final),
        "rouge_baseline": rouge(row["summary"], baseline),
        "map_summaries": summaries, "final_summary": final,
        "baseline_summary": baseline, "reference_summary": row["summary"],
    }
    print("\nROUGE pipeline:", results["rouge_pipeline"])
    print("ROUGE baseline:", results["rouge_baseline"])
    print(f"Time: pipeline {pipeline_time:.1f}s, baseline {baseline_time:.1f}s")

    part = f"_part{args.part_tokens}" if args.part_tokens else ""
    shuf = "_shuffled" if args.shuffle else ""
    path = f"results_chunk{args.chunk_tokens}{part}{shuf}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Saved", path)


if __name__ == "__main__":
    main()