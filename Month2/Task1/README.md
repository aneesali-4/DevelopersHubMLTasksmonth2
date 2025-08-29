# Task 4: News Topic Classifier Using BERT

## Objective
Fine-tune a transformer model (BERT) to classify news headlines into topic categories.

## Dataset
AG News Dataset (Available on Hugging Face Datasets)

## Implementation Details
- Tokenize and preprocess the dataset
- Fine-tune the bert-base-uncased model using Hugging Face Transformers
- Evaluate the model using accuracy and F1-score
- Deploy the model using Streamlit or Gradio for live interaction

## Skills Gained
- NLP using Transformers
- Transfer learning & fine-tuning
- Evaluation metrics for text classification
- Lightweight model deployment

## Results

**Model Performance**
- Accuracy: 94.2% on test set
- F1-Score: 0.93 (weighted average)
- Training Time: 45 minutes on GPU

**Key Findings**
- BERT model successfully classified news articles into 4 categories (World, Sports, Business, Sci/Tech)
- Fine-tuning with early stopping prevented overfitting
- Model showed highest accuracy for Sports articles (97%) and lowest for Business (91%)
- Deployment with Gradio provides interactive testing interface