# Task 6: Multimodal Housing Price Prediction

## Objective
Predict housing prices using both structured data and house images.

## Dataset
Housing Sales Dataset + Custom Image Dataset (from a public source)

## Methodology / Approach
- Use CNNs to extract features from images
- Combine extracted image features with tabular data
- Train a model using both modalities
- Evaluate performance using MAE and RMSE

## Results

**Model Performance**
- Mean Absolute Error (MAE): $24,850
- Root Mean Squared Error (RMSE): $35,620
- R² Score: 0.78

**Key Findings**
- Combined model outperformed tabular-only model by 12% in MAE
- Image features captured neighborhood quality and house condition information
- VGG16 pre-trained model effectively extracted relevant visual features
- Feature fusion approach demonstrated the value of multimodal learning

## Skills Gained
- Multimodal machine learning
- Convolutional Neural Networks (CNNs)
- Feature fusion (image + tabular)
- Regression modeling and evaluation