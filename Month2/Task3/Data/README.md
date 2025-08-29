# Data Directory

This directory contains the datasets used for the multimodal housing price prediction model.

## Structure

- `housing_data.csv`: Tabular dataset containing housing features and prices
- `images/`: Directory containing house images named according to their ID in the tabular dataset

## Data Sources

For a real project, you would use:
1. A housing dataset (e.g., from Kaggle, Zillow, or other real estate sources)
2. Corresponding house images

The model script will generate synthetic data for demonstration purposes if no data is provided.

## Adding Your Own Data

To use your own data:

1. Replace `housing_data.csv` with your own tabular dataset
2. Place house images in the `images/` directory with filenames matching the ID column in your dataset (e.g., `1.jpg`, `2.jpg`, etc.)