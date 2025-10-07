import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import requests

def ollama_embed(text):
    """Get embeddings from Ollama nomic-embed-text model"""
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text}
    )
    return np.array(response.json()["embedding"])

def calculate_recall_at_k(similarities, k):
    """Calculate Recall@k - whether correct answer is in top k results"""
    top_k_indices = np.argsort(similarities)[-k:]
    return 1 if 0 in top_k_indices else 0

def calculate_mrr(similarities):
    """Calculate Mean Reciprocal Rank"""
    sorted_indices = np.argsort(similarities)[::-1]
    rank = np.where(sorted_indices == 0)[0][0] + 1
    return 1.0 / rank

def evaluate_model(model_name, test_data, contexts):
    """Evaluate a model on test data"""
    if model_name == "baseline":
        embed_func = ollama_embed
    else:
        model = SentenceTransformer(model_name)
        embed_func = model.encode
    
    recall_1, recall_5, recall_10 = [], [], []
    mrr_scores = []
    
    for i, item in enumerate(test_data):
        item_contexts = contexts[i]
        
        question_embedding = embed_func(item['question'])
        context_embeddings = np.array([embed_func(ctx) for ctx in item_contexts])
        
        similarities = cosine_similarity([question_embedding], context_embeddings)[0]
        
        recall_1.append(calculate_recall_at_k(similarities, 1))
        recall_5.append(calculate_recall_at_k(similarities, 5))
        recall_10.append(calculate_recall_at_k(similarities, 10))
        mrr_scores.append(calculate_mrr(similarities))
    
    return {
        'recall_1': np.mean(recall_1),
        'recall_5': np.mean(recall_5),
        'recall_10': np.mean(recall_10),
        'mrr': np.mean(mrr_scores)
    }

def main():
    with open('test_data.json', 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    
    all_ctx = [x['context'] for x in test_data]
    contexts = []
    for item in test_data:
        gold = item['context']
        distractors = [c for c in all_ctx if c != gold][:9]  # test-only + string compare
        contexts.append([gold] + distractors)

    

    print("Evaluating models...")
    
    baseline_results = evaluate_model("baseline", test_data, contexts)
    print(f"Baseline (nomic-embed-text) Results:")
    print(f"  Recall@1: {baseline_results['recall_1']:.3f}")
    print(f"  Recall@5: {baseline_results['recall_5']:.3f}")
    print(f"  Recall@10: {baseline_results['recall_10']:.3f}")
    print(f"  MRR: {baseline_results['mrr']:.3f}")
    
    try:
        finetuned_results = evaluate_model("./temp_model_0.001_16_2_0_Adam_0.01_1.0", test_data, contexts)
        print(f"\nFine-tuned E5 Results:")
        print(f"  Recall@1: {finetuned_results['recall_1']:.3f}")
        print(f"  Recall@5: {finetuned_results['recall_5']:.3f}")
        print(f"  Recall@10: {finetuned_results['recall_10']:.3f}")
        print(f"  MRR: {finetuned_results['mrr']:.3f}")
        
        print(f"\nImprovement:")
        print(f"  Recall@1: {finetuned_results['recall_1'] - baseline_results['recall_1']:+.3f}")
        print(f"  Recall@5: {finetuned_results['recall_5'] - baseline_results['recall_5']:+.3f}")
        print(f"  Recall@10: {finetuned_results['recall_10'] - baseline_results['recall_10']:+.3f}")
        print(f"  MRR: {finetuned_results['mrr'] - baseline_results['mrr']:+.3f}")
        
    except Exception as e:
        print(f"Error evaluating fine-tuned model: {e}")

if __name__ == "__main__":
    main()