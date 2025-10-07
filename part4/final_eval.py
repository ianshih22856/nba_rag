import os
import json
import time
import argparse

from evaluate import evaluate_model

def load_test_data_and_contexts(test_file: str):
    """Load test_data.json and build contexts: [gold, neg1..neg9]."""
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    all_ctx = [item['context'] for item in test_data]
    contexts = []
    for item in test_data:
        gold = item['context']
        distractors = [c for c in all_ctx if c != gold][:9]
        contexts.append([gold] + distractors)
    return test_data, contexts

def find_local_temp_models(base_dir: str):
    """Return sorted list of directories in base_dir whose names contain 'temp_model' (non-recursive)."""
    models = []
    for name in os.listdir(base_dir):
        p = os.path.join(base_dir, name)
        if os.path.isdir(p) and "temp_model" in name:
            models.append(p)
    models.sort()
    return models

def fmt_metrics(m):
    return f"R@1 {m['recall_1']:.3f} | R@5 {m['recall_5']:.3f} | R@10 {m['recall_10']:.3f} | MRR {m['mrr']:.3f}"

def delta(a, b):
    return {k: (a[k] - b[k]) for k in ("recall_1", "recall_5", "recall_10", "mrr")}

def fmt_delta(d):
    return f"(Δ) R@1 {d['recall_1']:+.3f} | R@5 {d['recall_5']:+.3f} | R@10 {d['recall_10']:+.3f} | MRR {d['mrr']:+.3f}"

def main():
    ap = argparse.ArgumentParser(description="Evaluate baseline then all local temp_model* folders.")
    ap.add_argument("--test-file", default="test_data.json", help="Path to test_data.json")
    ap.add_argument("--outfile", default="temp_models_eval_results.json", help="Where to write results JSON")
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)

    test_data, contexts = load_test_data_and_contexts(args.test_file)

    print("Evaluating baseline (nomic-embed-text via Ollama)...", flush=True)
    t0 = time.time()
    baseline = evaluate_model("baseline", test_data, contexts)
    print("Baseline:", fmt_metrics(baseline), f"({time.time()-t0:.1f}s)\n", flush=True)

    model_paths = find_local_temp_models(base_dir)
    if not model_paths:
        print("No temp_model* folders found here.")
        with open(args.outfile, "w", encoding="utf-8") as f:
            json.dump({"baseline": baseline, "models": []}, f, ensure_ascii=False, indent=2)
        return

    results = {"baseline": baseline, "models": []}
    total = len(model_paths)
    print(f"Found {total} fine-tuned model(s). Starting evaluation...\n", flush=True)

    for i, model_path in enumerate(model_paths, start=1):
        name = os.path.basename(model_path)
        t0 = time.time()
        try:
            metrics = evaluate_model(model_path, test_data, contexts)
            dt = delta(metrics, baseline)

            print(f"[{i}/{total}] {name}")
            print("  ", fmt_metrics(metrics))
            print("  ", fmt_delta(dt), f"({time.time()-t0:.1f}s)", flush=True)

            results["models"].append({
                "model": name,
                "path": model_path,
                "metrics": metrics,
                "improvement_vs_baseline": dt,
                "seconds": round(time.time() - t0, 2)
            })
        except Exception as e:
            print(f"[{i}/{total}] {name}  ERROR: {e}", flush=True)
            results["models"].append({
                "model": name,
                "path": model_path,
                "error": str(e)
            })

        try:
            with open(args.outfile, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        except Exception as io_err:
            print(f"Failed to write {args.outfile}: {io_err}", flush=True)

    ranked = sorted(
        [m for m in results["models"] if "metrics" in m],
        key=lambda x: x["metrics"]["recall_1"],
        reverse=True
    )
    if ranked:
        top = ranked[0]
        print(f"\nTop model by Recall@1: {top['model']}  {fmt_metrics(top['metrics'])}", flush=True)
    print(f"\nDone. Results saved to {args.outfile}")

if __name__ == "__main__":
    main()
