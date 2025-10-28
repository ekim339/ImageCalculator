import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import to_categorical

def load_h5_data(file_path):
    """Load data from h5 file."""
    print(f"Loading data from {file_path}...")
    data = {}
    with h5py.File(file_path, 'r') as f:
        print("Keys in file:", list(f.keys()))
        for key in f.keys():
            data[key] = f[key][()]
            print(f"Loaded '{key}' with shape {data[key].shape}")
    return data

def preprocess_data(X, y, test_size=0.2, validation_size=0.1):
    """
    Preprocess the data for CNN training.
    
    Args:
        X: Input images
        y: Labels
        test_size: Proportion of data for testing
        validation_size: Proportion of training data for validation
    """
    print("\nPreprocessing data...")
    
    # Normalize pixel values to [0, 1]
    X = X.astype('float32')
    if X.max() > 1:
        X = X / 255.0
    
    # Ensure data has the right shape for CNN (add channel dimension if needed)
    if len(X.shape) == 3:
        X = np.expand_dims(X, axis=-1)
    
    print(f"Input shape: {X.shape}")
    print(f"Label shape: {y.shape}")
    print(f"Unique labels: {np.unique(y)}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    # Encode labels
    if y.dtype == object or isinstance(y[0], (str, bytes)):
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
        print(f"Label classes: {label_encoder.classes_}")
    else:
        label_encoder = None
    
    # Convert labels to categorical
    num_classes = len(np.unique(y))
    y_categorical = to_categorical(y, num_classes)
    
    # Split data into train, validation, and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=test_size, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=validation_size, random_state=42
    )
    
    print(f"\nData split:")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Validation set: {X_val.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, num_classes, label_encoder

def build_cnn_model(input_shape, num_classes):
    """
    Build a CNN model for image classification.
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of output classes
    """
    print("\nBuilding CNN model...")
    
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(model.summary())
    return model

def plot_training_history(history, save_path='training_history.png'):
    """Plot training and validation accuracy/loss."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nTraining history plot saved to {save_path}")
    plt.show()

def visualize_predictions(model, X_test, y_test, label_encoder=None, num_samples=10):
    """Visualize model predictions on test samples."""
    # Get random samples
    indices = np.random.choice(len(X_test), min(num_samples, len(X_test)), replace=False)
    
    # Make predictions
    predictions = model.predict(X_test[indices])
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_test[indices], axis=1)
    
    # Plot
    cols = 5
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes = axes.flatten() if num_samples > 1 else [axes]
    
    for i, idx in enumerate(indices):
        ax = axes[i]
        img = X_test[idx].squeeze()
        ax.imshow(img, cmap='gray')
        
        pred_label = predicted_classes[i]
        true_label = true_classes[i]
        
        if label_encoder:
            pred_label = label_encoder.classes_[pred_label]
            true_label = label_encoder.classes_[true_label]
        
        color = 'green' if pred_label == true_label else 'red'
        ax.set_title(f'Pred: {pred_label}\nTrue: {true_label}', color=color)
        ax.axis('off')
    
    # Hide extra subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('predictions_visualization.png', dpi=300, bbox_inches='tight')
    print("Predictions visualization saved to predictions_visualization.png")
    plt.show()

def main():
    # Load data
    file_path = "handwritten_math_symbols.h5"
    data = load_h5_data(file_path)
    
    # Extract features and labels
    # Adjust these key names based on your actual h5 file structure
    # Common variations: 'X', 'images', 'data', 'features' for inputs
    # and 'y', 'labels', 'targets' for outputs
    possible_x_keys = ['X', 'x', 'images', 'data', 'features', 'X_train', 'train_data']
    possible_y_keys = ['y', 'Y', 'labels', 'targets', 'y_train', 'train_labels']
    
    X = None
    y = None
    
    for key in possible_x_keys:
        if key in data:
            X = data[key]
            print(f"\nUsing '{key}' as input data")
            break
    
    for key in possible_y_keys:
        if key in data:
            y = data[key]
            print(f"Using '{key}' as labels")
            break
    
    if X is None or y is None:
        print("\nAvailable keys in h5 file:", list(data.keys()))
        print("\nPlease specify which keys to use for X and y:")
        print("Available keys:", list(data.keys()))
        if len(data.keys()) >= 2:
            keys = list(data.keys())
            X = data[keys[0]]
            y = data[keys[1]]
            print(f"\nAutomatically using '{keys[0]}' as X and '{keys[1]}' as y")
        else:
            raise ValueError("Could not determine input data and labels from h5 file")
    
    # Preprocess data
    X_train, X_val, X_test, y_train, y_val, y_test, num_classes, label_encoder = preprocess_data(X, y)
    
    # Build model
    input_shape = X_train.shape[1:]
    model = build_cnn_model(input_shape, num_classes)
    
    # Define callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            'best_model.keras',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
    ]
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Plot training history
    plot_training_history(history)
    
    # Visualize predictions
    visualize_predictions(model, X_test, y_test, label_encoder)
    
    # Save model
    model.save('math_symbols_classifier.keras')
    print("\nModel saved to 'math_symbols_classifier.keras'")
    
    return model, history, label_encoder

if __name__ == "__main__":
    model, history, label_encoder = main()

