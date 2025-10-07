# make_split_and_fake_eval.py
# Uses data.json -> writes:
#   - train.json
#   - test.json  (same as test_data.json for compatibility)
#   - test_data.json
#   - test_eval.json     (gold + 9 distractors per item, from TEST ONLY)
#   - train_pairs.json   (pos + one random negative, like your finetune code)
#   - test_pairs.json    (same for test)

import json, os, random

INPUT = "data.json"

def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("data.json must be a JSON list of {question, context} objects.")
    return data

def split_80_20(items, seed=42):
    # Use fixed seed for reproducible splits
    shuffled = items[:]
    random.seed(seed)
    random.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(0.8 * n)
    return shuffled[:n_train], shuffled[n_train:]

def build_test_eval_candidates(test_items, k_neg=9):
    """For each test item, build [gold, neg1..neg_k] using TEST contexts only, like evaluate.py."""
    all_ctx = [x["context"] for x in test_items]
    out = []
    for it in test_items:
        gold = it["context"]
        distractors = [c for c in all_ctx if c != gold][:k_neg]
        out.append({
            "question": it["question"],
            "context": gold,
            "candidates": [gold] + distractors
        })
    return out

def build_pos_neg_pairs(items, seed=42):
    """Mirror your finetune negatives: pick a random wrong context for each question."""
    contexts = [x["context"] for x in items]
    pairs = []
    random.seed(seed)
    for it in items:
        gold = it["context"]
        neg_pool = [c for c in contexts if c != gold]
        if not neg_pool:
            # degenerate case: only one unique context
            continue
        wrong = random.choice(neg_pool)
        pairs.append({
            "question": it["question"],
            "pos": gold,
            "neg": wrong
        })
    return pairs

def main():
    data = load_data(INPUT)
    train, test = split_80_20(data)

    # Write the plain splits
    with open("train.json", "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    with open("test.json", "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    # For compatibility with your existing evaluators, also write test_data.json
    with open("test_data.json", "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    # “Fake” eval inputs: gold + 9 distractors from TEST ONLY (matches evaluate.py logic)
    test_eval = build_test_eval_candidates(test, k_neg=9)
    with open("test_eval.json", "w", encoding="utf-8") as f:
        json.dump(test_eval, f, ensure_ascii=False, indent=2)

    # “Fake” pos/neg pairs for training/eval, mirroring your finetune negative sampling
    train_pairs = build_pos_neg_pairs(train, seed=42)
    test_pairs = build_pos_neg_pairs(test, seed=43)
    with open("train_pairs.json", "w", encoding="utf-8") as f:
        json.dump(train_pairs, f, ensure_ascii=False, indent=2)
    with open("test_pairs.json", "w", encoding="utf-8") as f:
        json.dump(test_pairs, f, ensure_ascii=False, indent=2)

    print(f"Done.\n"
          f" train.json: {len(train)}\n"
          f" test.json / test_data.json: {len(test)}\n"
          f" test_eval.json: {len(test_eval)} (gold + 9 distractors each)\n"
          f" train_pairs.json: {len(train_pairs)}\n"
          f" test_pairs.json: {len(test_pairs)}")

if __name__ == "__main__":
    main()
