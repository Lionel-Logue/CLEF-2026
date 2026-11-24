#!/usr/bin/env python3
"""
Accelerated evaluation script for CLEF 2026 CheckThat! Task 3.

Usage
─────
# Full run (single session, GPU-accelerated):
python evaluate_fast.py --mode test \
    --generations_path outputs/my_gens.json \
    --out_path outputs/eval_fast.json

# Sharded run across N sessions:
python evaluate_fast.py --mode test --generations_path … \
    --out_path outputs/shard_0.json --shard_index 0 --num_shards 4

python evaluate_fast.py --mode test --generations_path … \
    --out_path outputs/shard_1.json --shard_index 1 --num_shards 4
# … etc …

# Merge shards:
python evaluate_fast.py --merge outputs/shard_0.json outputs/shard_1.json \
    outputs/shard_2.json outputs/shard_3.json --out_path outputs/eval_final.json

# Skip citation metrics (avoids Ollama dependency entirely):
python evaluate_fast.py --mode test --generations_path … \
    --out_path outputs/eval_fast.json --skip_citations
"""

from typing import Optional, List, Dict, Tuple, Any
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── local imports (same directory) ──────────────────────────────────────────
from dataset_loader import load_watclaimcheck_valid, load_test
from entailment_score import chunk_text
from evidence_coverage import calculate_evidence_coverage
from utils import load_generations, get_evidence_texts_for_id

# ── colours ─────────────────────────────────────────────────────────────────
GREEN = "\033[32m"
YELLOW = "\033[33m"
WHITE = "\033[39m"
RESET = "\033[0m"


def info(msg: str) -> None:
    print(f"{GREEN}{msg}{RESET}")


def warn(msg: str) -> None:
    print(f"{YELLOW}{msg}{RESET}")


def _batched_entailment_probs(
    premises: List[str],
    hypotheses: List[str],
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Return entailment probabilities for all (premise, hypothesis) pairs.

    Pairs are sorted by estimated token length so that each batch pads only
    to its own longest sequence, preventing VRAM spikes from padding waste.
    Results are un-sorted before returning.

    Returns a 1-D numpy array of length len(premises).
    """
    assert len(premises) == len(hypotheses)
    n = len(premises)

    # Sort by estimated token count (rough: chars / 4) to group similar lengths
    est_lengths = [len(p) + len(h) for p, h in zip(premises, hypotheses)]
    sorted_indices = sorted(range(n), key=lambda i: est_lengths[i])
    sorted_premises = [premises[i] for i in sorted_indices]
    sorted_hypotheses = [hypotheses[i] for i in sorted_indices]

    sorted_results = np.empty(n, dtype=np.float32)
    model.eval()

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        for start in tqdm(range(0, n, batch_size), desc="  NLI batches",
                          total=(n + batch_size - 1) // batch_size):
            end = min(start + batch_size, n)
            enc = tokenizer(
                sorted_premises[start:end],
                sorted_hypotheses[start:end],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 2]  # entailment index
            sorted_results[start:end] = probs.float().cpu().numpy()
            # Free intermediate tensors to reduce fragmentation
            del enc, logits, probs

    # Un-sort results back to original order
    results = np.empty(n, dtype=np.float32)
    for new_pos, orig_pos in enumerate(sorted_indices):
        results[orig_pos] = sorted_results[new_pos]

    return results


def compute_all_entailment_scores(
    gens: Dict[str, str],
    ref_map: Dict[str, str],
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    device: torch.device,
    chunk_size: int = 3,
    overlap: int = 0,
    batch_size: int = 128,
) -> Dict[str, float]:
    """Compute bidirectional entailment scores for ALL examples at once.

    Instead of calling the model per-example, we:
      1. Pre-chunk every (gen, ref) pair.
      2. Build two giant lists of (premise, hypothesis) covering direction-A
         (ref→gen) and direction-B (gen→ref) for all examples.
      3. Run a single batched pass for each direction.
      4. Scatter results back to per-example scores.

    This eliminates almost all Python/CUDA launch overhead between examples.
    """

    # ── step 1: pre-chunk ────────────────────────────────────────────────
    info("Pre-chunking all generation/reference pairs …")
    example_meta: List[Tuple[str, List[str], List[str]]] = []  # (gid, gen_chunks, ref_chunks)
    for gid, gtext in gens.items():
        rtext = ref_map.get(gid)
        if not rtext:
            continue
        gc = chunk_text(gtext, chunk_size=chunk_size, overlap=overlap)
        rc = chunk_text(rtext, chunk_size=chunk_size, overlap=overlap)
        if gc and rc:
            example_meta.append((gid, gc, rc))

    if not example_meta:
        return {}

    # ── step 2: build mega-lists for direction A (ref is premise) ────────
    info(f"Building mega-batch for {len(example_meta)} examples …")

    dir_a_premises: List[str] = []
    dir_a_hypotheses: List[str] = []
    dir_a_index: List[Tuple[int, int, int]] = []  # (example_idx, n_gen, n_ref)

    dir_b_premises: List[str] = []
    dir_b_hypotheses: List[str] = []
    dir_b_index: List[Tuple[int, int, int]] = []

    for ei, (gid, gc, rc) in enumerate(example_meta):
        n_g, n_r = len(gc), len(rc)

        # Direction A: for each gen chunk, compare against all ref chunks
        for g_chunk in gc:
            dir_a_premises.extend(rc)
            dir_a_hypotheses.extend([g_chunk] * n_r)
        dir_a_index.append((ei, n_g, n_r))

        # Direction B: for each ref chunk, compare against all gen chunks
        for r_chunk in rc:
            dir_b_premises.extend(gc)
            dir_b_hypotheses.extend([r_chunk] * n_g)
        dir_b_index.append((ei, n_r, n_g))

    total_pairs = len(dir_a_premises) + len(dir_b_premises)
    info(f"Total NLI pairs to evaluate: {total_pairs:,}  "
         f"(dir-A: {len(dir_a_premises):,}, dir-B: {len(dir_b_premises):,})")

    # ── step 3: batched inference ────────────────────────────────────────
    info("Running direction-A inference …")
    scores_a = _batched_entailment_probs(
        dir_a_premises, dir_a_hypotheses, model, tokenizer, device, batch_size
    )

    info("Running direction-B inference …")
    scores_b = _batched_entailment_probs(
        dir_b_premises, dir_b_hypotheses, model, tokenizer, device, batch_size
    )

    # ── step 4: scatter back to per-example scores ───────────────────────
    info("Computing per-example bidirectional scores …")
    result_scores: Dict[str, float] = {}
    offset_a = 0
    offset_b = 0
    for idx in range(len(example_meta)):
        gid = example_meta[idx][0]

        _, n_g_a, n_r_a = dir_a_index[idx]
        block_a = scores_a[offset_a: offset_a + n_g_a * n_r_a].reshape(n_g_a, n_r_a)
        A = float(block_a.max(axis=1).mean())
        offset_a += n_g_a * n_r_a

        _, n_r_b, n_g_b = dir_b_index[idx]
        block_b = scores_b[offset_b: offset_b + n_r_b * n_g_b].reshape(n_r_b, n_g_b)
        B = float(block_b.max(axis=1).mean())
        offset_b += n_r_b * n_g_b

        result_scores[gid] = (A + B) / 2.0

    return result_scores

def _try_compute_citations(
    gens: Dict[str, str],
    results_map: Dict[str, Dict],
    input_data: List,
    model_name: str,
    num_workers: int = 4,
) -> None:
    """Parallel citation computation using ThreadPoolExecutor.

    Each example's citations are independent, so we evaluate multiple examples
    concurrently.  Ollama handles concurrent requests via its internal queue.

    Set OLLAMA_NUM_PARALLEL=<num_workers> before starting the Ollama server to
    allow true parallel inference (otherwise requests are queued sequentially
    and threading only hides network latency).

    Skips gracefully if Ollama is down or citation module is not importable.
    """
    try:
        from citation_precision_recall import calculate_citation_precision_recall
    except ImportError:
        warn("citation_precision_recall not importable – skipping citations.")
        return

    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Build work items: only examples that are in results_map
    work_items = [
        (gid, gtext) for gid, gtext in gens.items() if gid in results_map
    ]

    info(f"Running citation P/R with {num_workers} parallel workers "
         f"for {len(work_items)} examples …")

    def _process_one(gid: str, gtext: str) -> Tuple[str, float, float]:
        try:
            cp, cr = calculate_citation_precision_recall(
                gtext, gid, input_data, model=model_name
            )
        except Exception as e:
            warn(f"  citation error for {gid}: {e}")
            cp, cr = 0.0, 0.0
        return gid, cp, cr

    completed = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(_process_one, gid, gtext): gid
            for gid, gtext in work_items
        }
        for future in as_completed(futures):
            gid, cp, cr = future.result()
            results_map[gid].update({
                "citation_precision": cp,
                "citation_recall": cr,
            })
            completed += 1
            if completed % 50 == 0 or completed == len(work_items):
                info(f"  Citation P/R progress: {completed}/{len(work_items)}")

def _compute_evidence_coverage(
    gens: Dict[str, str],
    results_map: Dict[str, Dict],
    input_data: List,
) -> None:
    for gid, gtext in tqdm(gens.items(), desc="Evidence coverage"):
        if gid not in results_map:
            continue
        ev = get_evidence_texts_for_id(gid, input_data)
        cov = calculate_evidence_coverage(gtext, ev)
        results_map[gid]["evidence_coverage"] = cov

def evaluate(
    mode: str,
    generations_path: str,
    out_path: str,
    eval_len: int = -1,
    entailment_model_name: str = "roberta-large-mnli",
    entailment_model_name_LLM: str = "llama3.2:1b",
    chunk_size: int = 3,
    overlap: int = 0,
    batch_size: int = 128,
    skip_citations: bool = False,
    shard_index: int = 0,
    num_shards: int = 1,
    citation_workers: int = 4,
) -> Dict:
    t0 = time.time()

    # ── load data ────────────────────────────────────────────────────────
    info("Loading generations …")
    gens = load_generations(generations_path, eval_len=eval_len)
    info(f"  {len(gens)} generations loaded.")

    if mode == "test":
        info("Loading test data …")
        input_data, refs = load_test()
    else:
        info("Loading validation data …")
        input_data, refs = load_watclaimcheck_valid()

    ref_map: Dict[str, str] = {
        str(item.get("id")): item.get("factchecking_article")
        for item in refs
        if item.get("factchecking_article")
    }

    # ── apply sharding ──────────────────────────────────────────────────
    if num_shards > 1:
        all_ids = list(gens.keys())
        shard_ids = [
            gid for i, gid in enumerate(all_ids)
            if i % num_shards == shard_index
        ]
        gens = {gid: gens[gid] for gid in shard_ids}
        info(f"Shard {shard_index}/{num_shards}: evaluating {len(gens)} examples")

    # ── load model (FP16 on GPU) ────────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    info(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(entailment_model_name)
    if device.type == "cuda":
        model = AutoModelForSequenceClassification.from_pretrained(
            entailment_model_name, torch_dtype=torch.float16
        ).to(device)
        info("Model loaded in FP16 on CUDA.")
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            entailment_model_name
        ).to(device)
        info("Model loaded in FP32 (non-CUDA device).")

    # ── entailment scores (the big bottleneck → now mega-batched) ───────
    entailment_scores = compute_all_entailment_scores(
        gens, ref_map, model, tokenizer, device,
        chunk_size=chunk_size, overlap=overlap, batch_size=batch_size,
    )

    results_map: Dict[str, Dict] = {
        gid: {"id": gid, "entailment_score": sc}
        for gid, sc in entailment_scores.items()
    }
    info(f"Entailment done for {len(results_map)} examples in "
         f"{time.time() - t0:.1f}s")

    # Free GPU memory before citation step (Ollama may want it)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ── citation precision / recall ─────────────────────────────────────
    if skip_citations:
        warn("Skipping citation metrics (--skip_citations).")
        for gid in results_map:
            results_map[gid].update({
                "citation_precision": None,
                "citation_recall": None,
            })
    else:
        _try_compute_citations(gens, results_map, input_data, entailment_model_name_LLM,
                               num_workers=citation_workers)

    # ── evidence coverage ───────────────────────────────────────────────
    _compute_evidence_coverage(gens, results_map, input_data)

    # ── aggregate & save ────────────────────────────────────────────────
    results = [results_map[gid] for gid in gens if gid in results_map]

    def _safe_mean(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    agg = {
        "mean_entailment_score": _safe_mean("entailment_score"),
        "mean_citation_precision": _safe_mean("citation_precision"),
        "mean_citation_recall": _safe_mean("citation_recall"),
        "mean_evidence_coverage": _safe_mean("evidence_coverage"),
    }
    valid_means = [v for v in agg.values() if v is not None]
    agg["mean_score"] = sum(valid_means) / len(valid_means) if valid_means else None
    agg["per_example"] = results
    agg["shard_index"] = shard_index
    agg["num_shards"] = num_shards
    agg["elapsed_seconds"] = time.time() - t0

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    info(f"Results saved to {out_path}")
    info(f"Total wall time: {agg['elapsed_seconds']:.1f}s")
    for k in ["mean_entailment_score", "mean_citation_precision",
              "mean_citation_recall", "mean_evidence_coverage", "mean_score"]:
        v = agg[k]
        info(f"  {k}: {v:.4f}" if v is not None else f"  {k}: N/A")

    return agg

def merge_shards(shard_paths: List[str], out_path: str) -> Dict:
    """Merge per-example results from multiple shard JSON files."""
    all_examples: List[Dict] = []
    seen_ids = set()

    for sp in shard_paths:
        info(f"Loading shard: {sp}")
        with open(sp, "r", encoding="utf-8") as f:
            data = json.load(f)
        for ex in data.get("per_example", []):
            eid = ex["id"]
            if eid not in seen_ids:
                seen_ids.add(eid)
                all_examples.append(ex)

    info(f"Merged {len(all_examples)} unique examples from {len(shard_paths)} shards.")

    def _safe_mean(key):
        vals = [ex[key] for ex in all_examples if ex.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    agg = {
        "mean_entailment_score": _safe_mean("entailment_score"),
        "mean_citation_precision": _safe_mean("citation_precision"),
        "mean_citation_recall": _safe_mean("citation_recall"),
        "mean_evidence_coverage": _safe_mean("evidence_coverage"),
    }
    valid_means = [v for v in agg.values() if v is not None]
    agg["mean_score"] = sum(valid_means) / len(valid_means) if valid_means else None
    agg["per_example"] = all_examples
    agg["merged_from"] = shard_paths

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    info(f"Merged results saved to {out_path}")
    for k in ["mean_entailment_score", "mean_citation_precision",
              "mean_citation_recall", "mean_evidence_coverage", "mean_score"]:
        v = agg[k]
        info(f"  {k}: {v:.4f}" if v is not None else f"  {k}: N/A")

    return agg

def run_citations_only(
    mode: str,
    generations_path: str,
    existing_results_path: str,
    out_path: str,
    entailment_model_name_LLM: str = "llama3.2:1b",
    eval_len: int = -1,
    num_workers: int = 4,
) -> Dict:
    """Load existing results (with entailment + evidence coverage) and compute
    only the citation precision/recall scores, then save the merged output."""
    t0 = time.time()

    # Load existing results
    info(f"Loading existing results from {existing_results_path} …")
    with open(existing_results_path, "r", encoding="utf-8") as f:
        existing = json.load(f)

    per_example = existing.get("per_example", [])
    results_map: Dict[str, Dict] = {ex["id"]: ex for ex in per_example}
    info(f"  {len(results_map)} examples found in existing results.")

    # Load generations
    info("Loading generations …")
    gens = load_generations(generations_path, eval_len=eval_len)

    # Load dataset (needed for evidence texts)
    if mode == "test":
        info("Loading test data …")
        input_data, _ = load_test()
    else:
        info("Loading validation data …")
        input_data, _ = load_watclaimcheck_valid()

    # Run citation P/R
    _try_compute_citations(gens, results_map, input_data, entailment_model_name_LLM,
                           num_workers=num_workers)

    # Rebuild results list preserving original order
    results = [results_map[ex["id"]] for ex in per_example if ex["id"] in results_map]

    def _safe_mean(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    agg = {
        "mean_entailment_score": _safe_mean("entailment_score"),
        "mean_citation_precision": _safe_mean("citation_precision"),
        "mean_citation_recall": _safe_mean("citation_recall"),
        "mean_evidence_coverage": _safe_mean("evidence_coverage"),
    }
    valid_means = [v for v in agg.values() if v is not None]
    agg["mean_score"] = sum(valid_means) / len(valid_means) if valid_means else None
    agg["per_example"] = results
    agg["elapsed_seconds"] = time.time() - t0

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    info(f"Results saved to {out_path}")
    for k in ["mean_entailment_score", "mean_citation_precision",
              "mean_citation_recall", "mean_evidence_coverage", "mean_score"]:
        v = agg[k]
        info(f"  {k}: {v:.4f}" if v is not None else f"  {k}: N/A")

    return agg

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Accelerated evaluation for CLEF 2026 CheckThat! Task 3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", choices=["validation", "test"], default="test")
    parser.add_argument("--generations_path", type=str,
                        default="./outputs/baseline_outputs.json")
    parser.add_argument("--out_path", type=str,
                        default="./outputs/eval_results_fast.json")
    parser.add_argument("--eval_len", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=128,
                        help="NLI batch size (increase to fill VRAM)")
    parser.add_argument("--skip_citations", action="store_true",
                        help="Skip citation P/R (avoids Ollama dependency)")

    # Sharding
    parser.add_argument("--shard_index", type=int, default=0,
                        help="This shard's index (0-based)")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Total number of shards (1 = no sharding)")

    # Merge mode
    parser.add_argument("--merge", nargs="+", metavar="SHARD_JSON",
                        help="Merge mode: provide shard JSON paths to merge")

    # Citations-only mode
    parser.add_argument("--only_citations", type=str, metavar="EXISTING_RESULTS",
                        help="Run only citation P/R on an existing results JSON "
                             "(with entailment + coverage already computed)")

    # Citation parallelism
    parser.add_argument("--citation_workers", type=int, default=4,
                        help="Number of parallel threads for Ollama citation calls "
                             "(set OLLAMA_NUM_PARALLEL to match for true parallelism)")

    args = parser.parse_args()

    if args.merge:
        merge_shards(args.merge, args.out_path)
    elif args.only_citations:
        run_citations_only(
            mode=args.mode,
            generations_path=args.generations_path,
            existing_results_path=args.only_citations,
            out_path=args.out_path,
            eval_len=args.eval_len,
            num_workers=args.citation_workers,
        )
    else:
        evaluate(
            mode=args.mode,
            generations_path=args.generations_path,
            out_path=args.out_path,
            eval_len=args.eval_len,
            batch_size=args.batch_size,
            skip_citations=args.skip_citations,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            citation_workers=args.citation_workers,
        )
