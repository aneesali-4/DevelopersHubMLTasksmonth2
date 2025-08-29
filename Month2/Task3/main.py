import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from PIL import Image
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGE_DIR = os.path.join(DATA_DIR, 'images')
TABULAR_FILE = os.path.join(DATA_DIR, 'housing_data.csv')

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

# Function to download sample dataset if not available
def download_sample_data():
    """
    Downloads sample housing dataset and images if not available locally.
    For a real project, you would use your own dataset or a specific public dataset.
    """
    print("Note: In a real project, you would use your own dataset or download a specific public dataset.")
    print("For this demo, we'll generate synthetic data.")
    
    # Generate synthetic tabular data
    n_samples = 1000
    np.random.seed(42)
    
    # Generate synthetic features
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    sqft_living = np.random.randint(500, 5000, n_samples)
    sqft_lot = np.random.randint(1000, 20000, n_samples)
    floors = np.random.choice([1, 1.5, 2, 2.5, 3], n_samples)
    waterfront = np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    view = np.random.randint(0, 5, n_samples)
    condition = np.random.randint(1, 6, n_samples)
    grade = np.random.randint(1, 11, n_samples)
    yr_built = np.random.randint(1900, 2020, n_samples)
    
    # Generate target variable (price) with some relationship to features
    price = 50000 + 10000 * bedrooms + 20000 * bathrooms + 200 * sqft_living \
            + 2 * sqft_lot + 15000 * floors + 100000 * waterfront \
            + 10000 * view + 5000 * condition + 20000 * grade \
            - 100 * (2020 - yr_built) + np.random.normal(0, 50000, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'id': range(1, n_samples + 1),
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'sqft_living': sqft_living,
        'sqft_lot': sqft_lot,
        'floors': floors,
        'waterfront': waterfront,
        'view': view,
        'condition': condition,
        'grade': grade,
        'yr_built': yr_built,
        'price': price
    })
    
    # Save to CSV
    df.to_csv(TABULAR_FILE, index=False)
    print(f"Synthetic tabular data saved to {TABULAR_FILE}")
    
    # For a real project, you would download or use actual house images
    print("Note: In a real project, you would use actual house images.")
    print("For this demo, we'll assume images are available in the 'data/images' directory.")
    print(f"Place house images in {IMAGE_DIR} with filenames matching the 'id' column in the CSV.")
    print("For example, for id=1, the image should be named '1.jpg'.")

# Load and preprocess tabular data
def load_tabular_data():
    """
    Load and preprocess the tabular housing data.
    """
    # Check if data exists, if not download/generate sample data
    if not os.path.exists(TABULAR_FILE):
        download_sample_data()
    
    # Load data
    df = pd.DataFrame()
    try:
        df = pd.read_csv(TABULAR_FILE)
        print(f"Loaded tabular data with {df.shape[0]} rows and {df.shape[1]} columns.")
    except Exception as e:
        print(f"Error loading tabular data: {e}")
        return None
    
    # Basic data exploration
    print("\nData Overview:")
    print(df.head())
    print("\nData Info:")
    print(df.info())
    print("\nData Statistics:")
    print(df.describe())
    
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.sum() > 0:
        print("\nMissing Values:")
        print(missing_values[missing_values > 0])
        # Handle missing values (simple imputation for demo)
        df = df.fillna(df.mean())
    
    return df

# Preprocess tabular data
def preprocess_tabular_data(df):
    """
    Preprocess tabular data for modeling.
    """
    # Separate features and target
    X = df.drop(['price', 'id'], axis=1)
    y = df['price']
    ids = df['id']
    
    # Split data
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, ids_train, ids_test, scaler, X.columns

# Image preprocessing
def setup_image_preprocessing(img_size=(224, 224)):
    """
    Set up image preprocessing for CNN feature extraction.
    """
    # Image data generator for preprocessing
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    return datagen, img_size

# Load and preprocess images
def load_images(ids, img_dir, img_size):
    """
    Load and preprocess images for the given IDs.
    """
    images = []
    valid_ids = []
    
    for id_val in ids:
        # Try different image extensions
        for ext in ['jpg', 'jpeg', 'png']:
            img_path = os.path.join(img_dir, f"{id_val}.{ext}")
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path)
                    img = img.resize(img_size)
                    img = np.array(img)
                    
                    # Handle grayscale images
                    if len(img.shape) == 2:
                        img = np.stack((img,) * 3, axis=-1)
                    elif img.shape[2] == 1:
                        img = np.concatenate([img, img, img], axis=2)
                    elif img.shape[2] == 4:  # RGBA
                        img = img[:, :, :3]  # Remove alpha channel
                    
                    images.append(img)
                    valid_ids.append(id_val)
                    break
                except Exception as e:
                    print(f"Error processing image {img_path}: {e}")
    
    if len(images) == 0:
        print("No valid images found. Please ensure images are available in the correct format.")
        print(f"Images should be in {img_dir} with filenames matching the 'id' column (e.g., '1.jpg').")
        return None, None
    
    return np.array(images), np.array(valid_ids)

# Build CNN model for image feature extraction
def build_image_model(img_size):
    """
    Build a CNN model for image feature extraction using VGG16.
    """
    # Load pre-trained VGG16 model without top layers
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=(img_size[0], img_size[1], 3)
    )
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False
    
    # Add custom top layers for feature extraction
    x = base_model.output
    x = Flatten()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    image_features = Dense(128, activation='relu', name='image_features')(x)
    
    # Create model
    image_model = Model(inputs=base_model.input, outputs=image_features)
    
    return image_model

# Build combined model (image + tabular)
def build_combined_model(img_size, tabular_shape):
    """
    Build a combined model that uses both image and tabular data.
    """
    # Image input branch
    image_input = Input(shape=(img_size[0], img_size[1], 3), name='image_input')
    image_model = build_image_model(img_size)
    image_features = image_model(image_input)
    
    # Tabular input branch
    tabular_input = Input(shape=(tabular_shape,), name='tabular_input')
    tabular_features = Dense(64, activation='relu')(tabular_input)
    tabular_features = Dropout(0.3)(tabular_features)
    tabular_features = Dense(32, activation='relu')(tabular_features)
    
    # Combine features
    combined = Concatenate()([image_features, tabular_features])
    combined = Dense(128, activation='relu')(combined)
    combined = Dropout(0.5)(combined)
    combined = Dense(64, activation='relu')(combined)
    combined = Dropout(0.3)(combined)
    output = Dense(1, activation='linear', name='price')(combined)
    
    # Create and compile model
    model = Model(inputs=[image_input, tabular_input], outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

# Train model
def train_model(model, X_train_img, X_train_tab, y_train, X_val_img=None, X_val_tab=None, y_val=None, epochs=50, batch_size=32):
    """
    Train the combined model.
    """
    # Set up callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    ]
    
    # If validation data is not provided, use a portion of training data
    if X_val_img is None or X_val_tab is None or y_val is None:
        history = model.fit(
            [X_train_img, X_train_tab], y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1
        )
    else:
        history = model.fit(
            [X_train_img, X_train_tab], y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=([X_val_img, X_val_tab], y_val),
            callbacks=callbacks,
            verbose=1
        )
    
    return model, history

# Evaluate model
def evaluate_model(model, X_test_img, X_test_tab, y_test):
    """
    Evaluate the model on test data.
    """
    # Make predictions
    y_pred = model.predict([X_test_img, X_test_tab])
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"\nModel Evaluation:")
    print(f"Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
    
    # Plot actual vs predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Actual vs Predicted Housing Prices')
    plt.savefig(os.path.join(BASE_DIR, 'actual_vs_predicted.png'))
    plt.close()
    
    # Plot error distribution
    errors = y_test - y_pred.flatten()
    plt.figure(figsize=(10, 6))
    sns.histplot(errors, kde=True)
    plt.xlabel('Prediction Error')
    plt.ylabel('Frequency')
    plt.title('Distribution of Prediction Errors')
    plt.savefig(os.path.join(BASE_DIR, 'error_distribution.png'))
    plt.close()
    
    return mae, rmse

# Feature importance analysis
def analyze_feature_importance(model, feature_names):
    """
    Analyze feature importance for the tabular part of the model.
    """
    # This is a simplified approach for demonstration
    # For a real project, you would use more sophisticated methods
    
    # Get weights from the first dense layer after tabular input
    tabular_weights = model.get_layer('dense_1').get_weights()[0]
    
    # Calculate importance as the sum of absolute weights for each feature
    importance = np.sum(np.abs(tabular_weights), axis=1)
    
    # Create a DataFrame for visualization
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })
    importance_df = importance_df.sort_values('Importance', ascending=False)
    
    # Plot feature importance
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=importance_df)
    plt.title('Tabular Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'feature_importance.png'))
    plt.close()
    
    return importance_df

# Main function
def main():
    print("\n===== Multimodal Housing Price Prediction =====\n")
    
    # Load tabular data
    print("\n1. Loading and preprocessing tabular data...")
    df = load_tabular_data()
    if df is None:
        return
    
    # Preprocess tabular data
    X_train_tab, X_test_tab, y_train, y_test, ids_train, ids_test, scaler, feature_names = preprocess_tabular_data(df)
    
    # Set up image preprocessing
    print("\n2. Setting up image preprocessing...")
    datagen, img_size = setup_image_preprocessing()
    
    # Load images
    print("\n3. Loading and preprocessing images...")
    print("Note: This step requires actual images in the data/images directory.")
    print("If you don't have images yet, you can add them later and rerun the script.")
    
    # Try to load images, but continue with a warning if not available
    X_train_img, valid_ids_train = load_images(ids_train, IMAGE_DIR, img_size)
    X_test_img, valid_ids_test = load_images(ids_test, IMAGE_DIR, img_size)
    
    # If no images are available, create dummy images for demonstration
    if X_train_img is None or X_test_img is None:
        print("\nCreating dummy images for demonstration purposes...")
        # Create random dummy images
        X_train_img = np.random.rand(len(ids_train), img_size[0], img_size[1], 3)
        X_test_img = np.random.rand(len(ids_test), img_size[0], img_size[1], 3)
        valid_ids_train = ids_train
        valid_ids_test = ids_test
        print("Dummy images created. For a real project, replace with actual house images.")
    
    # Build combined model
    print("\n4. Building multimodal model...")
    model = build_combined_model(img_size, X_train_tab.shape[1])
    print(model.summary())
    
    # Train model
    print("\n5. Training model...")
    model, history = train_model(
        model, X_train_img, X_train_tab, y_train.values,
        epochs=20,  # Reduced for demonstration
        batch_size=16
    )
    
    # Plot training history
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'])
    plt.plot(history.history['val_mae'])
    plt.title('Model MAE')
    plt.ylabel('MAE')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'training_history.png'))
    plt.close()
    
    # Evaluate model
    print("\n6. Evaluating model...")
    mae, rmse = evaluate_model(model, X_test_img, X_test_tab, y_test.values)
    
    # Analyze feature importance
    print("\n7. Analyzing feature importance...")
    importance_df = analyze_feature_importance(model, feature_names)
    print("\nFeature Importance:")
    print(importance_df)
    
    print("\n===== Analysis Complete =====")
    print(f"Results saved to {BASE_DIR}")
    print(f"MAE: ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")

if __name__ == "__main__":
    main()