import json
import random
import logging
try:
    from sentence_transformers import SentenceTransformer, InputExample, losses
except ImportError:
    print("Installing compatible versions...")
    import subprocess
    subprocess.run(["pip", "install", "sentence-transformers==2.2.2", "huggingface_hub<0.17.0"])
    from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO)

def load_training_data(file_path):
    """Load question-context pairs from JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_training_examples(data):
    """Create positive and negative training examples"""
    examples = []
    contexts = [item['context'] for item in data]
    
    random.seed(42)
    for item in data:
        examples.append(InputExample(texts=[item['question'], item['context']], label=1.0))
    
    for item in data:
        wrong_context = random.choice([c for c in contexts if c != item['context']])
        examples.append(InputExample(texts=[item['question'], wrong_context], label=0.0))
    
    return examples

def main():
    model = SentenceTransformer('intfloat/e5-base-v2')
    
    training_data = load_training_data('train.json')
    train_examples = create_training_examples(training_data)
    
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
    
    train_loss = losses.CosineSimilarityLoss(model)
    
    num_epochs = 2
    warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)
    
    logging.info(f"Training with {len(train_examples)} examples for {num_epochs} epochs")
    logging.info(f"Batch size: 16, Warmup steps: {warmup_steps}")
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        optimizer_params={'lr': 1e-3},
        output_path='./fine_tuned_model'
    )
    
    logging.info("Fine-tuning completed. Model saved to ./fine_tuned_model")

if __name__ == "__main__":
    main()