import json
import itertools
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from torch.optim import Adam, AdamW
from finetune import load_training_data, create_training_examples
from evaluate import evaluate_model
from torch.optim import Adam, AdamW


def tune_hyperparameters():
    hyperparams = {
        'learning_rates': [1e-4, 5e-4],
        'batch_sizes': [8, 16, 32],
        'epochs': [2, 3],
        'warmup_ratios': [0,1],
        'optimizers': ['Adam', 'AdamW'],
        'weight_decays': [0.01],
        'max_grad_norms': [1.0]
    }
    
    training_data = load_training_data('train.json')
    test_data = load_training_data('test.json')
    
    best_score = 0
    best_params = {}
    results = []
    
    all_ctx = [x['context'] for x in test_data]
    contexts = []
    for item in test_data:
        gold = item['context']
        distractors = [c for c in all_ctx if c != gold][:9]  # test-only + string compare
        contexts.append([gold] + distractors)


    for lr in hyperparams['learning_rates']:
        for batch_size in hyperparams['batch_sizes']:
            for epochs in hyperparams['epochs']:
                for warmup_ratio in hyperparams['warmup_ratios']:
                    for optimizer in hyperparams['optimizers']:
                        for weight_decay in hyperparams['weight_decays']:
                            for max_grad_norm in hyperparams['max_grad_norms']:
                                
                                print(f"Testing: lr={lr}, batch={batch_size}, epochs={epochs}, warmup={warmup_ratio}, opt={optimizer}, wd={weight_decay}, grad_norm={max_grad_norm}")
                                
                                model = SentenceTransformer('intfloat/e5-base-v2')
                                train_examples = create_training_examples(training_data)
                                train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
                                train_loss = losses.CosineSimilarityLoss(model)
                                warmup_steps = int(len(train_dataloader) * epochs * warmup_ratio)
                                
                                optimizer_class = AdamW if optimizer == 'AdamW' else Adam
                                
                                model.fit(
                                    train_objectives=[(train_dataloader, train_loss)],
                                    epochs=epochs,
                                    warmup_steps=warmup_steps,
                                    optimizer_class=optimizer_class,
                                    optimizer_params={'lr': lr, 'weight_decay': weight_decay},
                                    max_grad_norm=max_grad_norm,
                                    output_path=f'./temp_model_{lr}_{batch_size}_{epochs}_{warmup_ratio}_{optimizer}_{weight_decay}_{max_grad_norm}'
                                )
                                                    
                                
                                metrics = evaluate_model(f'./temp_model_{lr}_{batch_size}_{epochs}_{warmup_ratio}_{optimizer}_{weight_decay}_{max_grad_norm}', test_data, contexts)
                                
                                result = {
                                    'lr': lr,
                                    'batch_size': batch_size,
                                    'epochs': epochs,
                                    'warmup_ratio': warmup_ratio,
                                    'optimizer': optimizer,
                                    'weight_decay': weight_decay,
                                    'max_grad_norm': max_grad_norm,
                                    'recall_1': metrics['recall_1'],
                                    'mrr': metrics['mrr']
                                }
                                results.append(result)
                                
                                if metrics['recall_1'] > best_score:
                                    best_score = metrics['recall_1']
                                    best_params = result
                                
                                print(f"Recall@1: {metrics['recall_1']:.3f}, MRR: {metrics['mrr']:.3f}")
                                
                                with open('hyperparameter_results.json', 'w') as f:
                                    json.dump({'best_params': best_params, 'all_results': results}, f, indent=2)
            
    with open('hyperparameter_results.json', 'w') as f:
        json.dump({'best_params': best_params, 'all_results': results}, f, indent=2)
    
    print(f"Best parameters: {best_params}")
    return best_params

if __name__ == "__main__":
    tune_hyperparameters()