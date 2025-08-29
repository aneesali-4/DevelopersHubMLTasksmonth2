# Task 4: News Topic Classifier Using BERT

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from transformers import BertTokenizer, BertForSequenceClassification, AdamW, get_linear_schedule_with_warmup
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import gradio as gr

# Set random seed for reproducibility
seed_val = 42
torch.manual_seed(seed_val)
torch.cuda.manual_seed_all(seed_val)
np.random.seed(seed_val)

# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load AG News dataset from Hugging Face
print("Loading AG News dataset...")
dataset = load_dataset("ag_news")

# Dataset exploration
print(f"Train set size: {len(dataset['train'])}")
print(f"Test set size: {len(dataset['test'])}")

# Get class names
class_names = dataset['train'].features['label'].names
print(f"Classes: {class_names}")

# Sample a few examples
print("\nSample examples:")
for i in range(3):
    example = dataset['train'][i]
    print(f"Text: {example['text']}")
    print(f"Label: {class_names[example['label']]}\n")

# Initialize tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Tokenize function
def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)

# Tokenize datasets
tokenized_train = dataset['train'].map(tokenize_function, batched=True)
tokenized_test = dataset['test'].map(tokenize_function, batched=True)

# Set format for PyTorch
tokenized_train.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
tokenized_test.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

# Create data loaders
batch_size = 16

train_dataloader = DataLoader(
    tokenized_train,
    sampler=RandomSampler(tokenized_train),
    batch_size=batch_size
)

test_dataloader = DataLoader(
    tokenized_test,
    sampler=SequentialSampler(tokenized_test),
    batch_size=batch_size
)

# Load pre-trained BERT model
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=len(class_names),
    output_attentions=False,
    output_hidden_states=False,
)

model.to(device)

# Set up optimizer and scheduler
optimizer = AdamW(model.parameters(), lr=2e-5, eps=1e-8)

# Number of training epochs
epochs = 4

# Total number of training steps
total_steps = len(train_dataloader) * epochs

# Set up learning rate scheduler
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)

# Training function
def train():
    # Store training statistics
    training_stats = []
    
    # For each epoch
    for epoch in range(epochs):
        print(f"\n{'='*10} Epoch {epoch+1}/{epochs} {'='*10}\n")
        
        # Reset total loss for this epoch
        total_loss = 0
        model.train()
        
        # For each batch
        for step, batch in enumerate(train_dataloader):
            # Progress update
            if step % 100 == 0 and step != 0:
                print(f"Batch {step}/{len(train_dataloader)}")
            
            # Unpack the batch and move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # Clear gradients
            model.zero_grad()
            
            # Forward pass
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            # Backward pass
            loss.backward()
            
            # Clip gradients to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            # Update parameters
            optimizer.step()
            
            # Update learning rate
            scheduler.step()
        
        # Calculate average loss over the epoch
        avg_train_loss = total_loss / len(train_dataloader)
        print(f"Average training loss: {avg_train_loss:.4f}")
        
        # Evaluate on test set
        test_loss, test_accuracy, test_f1 = evaluate()
        
        # Record stats
        training_stats.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_f1': test_f1
        })
    
    return training_stats

# Evaluation function
def evaluate():
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    # For each batch
    for batch in test_dataloader:
        # Unpack the batch and move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass (no gradients)
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        
        # Get loss and predictions
        loss = outputs.loss
        total_loss += loss.item()
        
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        
        # Store predictions and labels
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    avg_loss = total_loss / len(test_dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test F1 Score: {f1:.4f}")
    
    return avg_loss, accuracy, f1

# Function to plot training progress
def plot_training_stats(training_stats):
    # Convert to DataFrame
    df_stats = pd.DataFrame(training_stats)
    
    # Plot training and validation loss
    plt.figure(figsize=(10, 6))
    plt.plot(df_stats['epoch'], df_stats['train_loss'], 'b-o', label='Training Loss')
    plt.plot(df_stats['epoch'], df_stats['test_loss'], 'r-o', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('Figure_1.png')
    plt.close()
    
    # Plot accuracy and F1 score
    plt.figure(figsize=(10, 6))
    plt.plot(df_stats['epoch'], df_stats['test_accuracy'], 'g-o', label='Accuracy')
    plt.plot(df_stats['epoch'], df_stats['test_f1'], 'p-o', label='F1 Score')
    plt.title('Model Performance')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.savefig('Figure_2.png')
    plt.close()

# Function to plot confusion matrix
def plot_confusion_matrix(all_preds, all_labels):
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig('Figure_3.png')
    plt.close()

# Main function to run training and evaluation
def main():
    print("Starting training...")
    training_stats = train()
    
    print("\nTraining complete!")
    
    # Final evaluation
    print("\nFinal evaluation on test set:")
    _, accuracy, f1 = evaluate()
    
    # Get predictions for confusion matrix
    model.eval()
    all_preds = []
    all_labels = []
    
    for batch in test_dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label']
        
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
        
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    
    # Plot results
    plot_training_stats(training_stats)
    plot_confusion_matrix(all_preds, all_labels)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Save model
    model_save_path = 'bert_news_classifier'
    model.save_pretrained(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    print(f"Model saved to {model_save_path}")

# Prediction function for Gradio interface
def predict_news_category(text):
    # Tokenize input
    inputs = tokenizer(text, padding='max_length', truncation=True, max_length=128, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Make prediction
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get prediction
    logits = outputs.logits
    pred = torch.argmax(logits, dim=1).item()
    
    # Get probabilities
    probs = torch.nn.functional.softmax(logits, dim=1)[0].cpu().numpy()
    
    # Return results
    return {class_names[i]: float(probs[i]) for i in range(len(class_names))}

# Gradio interface
def create_gradio_interface():
    iface = gr.Interface(
        fn=predict_news_category,
        inputs=gr.Textbox(lines=5, placeholder="Enter news headline or article here..."),
        outputs=gr.Label(num_top_classes=4),
        title="News Topic Classifier",
        description="Enter a news headline or article to classify it into one of the AG News categories.",
        examples=[
            "Wall Street rallies as Fed holds interest rates steady",
            "Scientists discover new species of deep-sea creatures",
            "Tech giant unveils revolutionary smartphone with AI capabilities",
            "Champions League: Barcelona defeats Real Madrid in thrilling match"
        ]
    )
    return iface

# Run the main function if this script is executed directly
if __name__ == "__main__":
    # Check if model already exists
    if os.path.exists('bert_news_classifier'):
        print("Loading saved model...")
        model = BertForSequenceClassification.from_pretrained('bert_news_classifier')
        tokenizer = BertTokenizer.from_pretrained('bert_news_classifier')
        model.to(device)
        
        # Launch Gradio interface
        iface = create_gradio_interface()
        iface.launch()
    else:
        # Train model
        main()
        
        # Launch Gradio interface
        iface = create_gradio_interface()
        iface.launch()