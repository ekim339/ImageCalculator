import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import h5py
import pickle

def load_model_and_encoder(model_path='math_symbols_classifier.keras', encoder_path='label_encoder.pkl'):
    """Load the trained model and label encoder."""
    print(f"Loading model from {model_path}...")
    model = keras.models.load_model(model_path)
    
    # Try to load label encoder if it exists
    label_encoder = None
    try:
        with open(encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)
        print(f"Label encoder loaded from {encoder_path}")
    except FileNotFoundError:
        print("Label encoder not found. Using numeric labels.")
    
    return model, label_encoder

def predict_single_image(model, image, label_encoder=None):
    """
    Make a prediction for a single image.
    
    Args:
        model: Trained Keras model
        image: Input image (will be preprocessed)
        label_encoder: Optional label encoder for class names
    
    Returns:
        predicted_class, confidence, all_probabilities
    """
    # Ensure image is in the right format
    if len(image.shape) == 2:
        image = np.expand_dims(image, axis=-1)
    if len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)
    
    # Normalize if needed
    if image.max() > 1:
        image = image.astype('float32') / 255.0
    
    # Make prediction
    predictions = model.predict(image, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    
    # Convert to label name if encoder exists
    if label_encoder is not None:
        predicted_class = label_encoder.classes_[predicted_class]
    
    return predicted_class, confidence, predictions[0]

def predict_batch(model, images, label_encoder=None, visualize=True):
    """
    Make predictions for a batch of images.
    
    Args:
        model: Trained Keras model
        images: Batch of input images
        label_encoder: Optional label encoder for class names
        visualize: Whether to visualize the predictions
    """
    # Ensure proper format
    if len(images.shape) == 3:
        images = np.expand_dims(images, axis=-1)
    
    # Normalize if needed
    if images.max() > 1:
        images = images.astype('float32') / 255.0
    
    # Make predictions
    predictions = model.predict(images, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    confidences = np.max(predictions, axis=1)
    
    results = []
    for i in range(len(images)):
        pred_class = predicted_classes[i]
        if label_encoder is not None:
            pred_class = label_encoder.classes_[pred_class]
        results.append({
            'class': pred_class,
            'confidence': confidences[i],
            'probabilities': predictions[i]
        })
    
    if visualize:
        visualize_batch_predictions(images, results, label_encoder)
    
    return results

def visualize_batch_predictions(images, results, label_encoder=None):
    """Visualize predictions for a batch of images."""
    num_images = len(images)
    cols = min(5, num_images)
    rows = (num_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    if num_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i in range(num_images):
        ax = axes[i]
        img = images[i].squeeze()
        ax.imshow(img, cmap='gray')
        
        pred_class = results[i]['class']
        confidence = results[i]['confidence']
        
        ax.set_title(f'Pred: {pred_class}\nConf: {confidence:.2%}')
        ax.axis('off')
    
    # Hide extra subplots
    for i in range(num_images, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Example usage of the prediction functions."""
    # Load model
    model, label_encoder = load_model_and_encoder()
    
    # Load test data from h5 file
    print("\nLoading test data...")
    try:
        with h5py.File('handwritten_math_symbols.h5', 'r') as f:
            # Try to find test data
            if 'X_test' in f:
                X_test = f['X_test'][()]
            elif 'X' in f:
                X_test = f['X'][()][:10]  # Use first 10 samples
            elif 'x' in f:
                X_test = f['x'][()][:10]
            else:
                keys = list(f.keys())
                X_test = f[keys[0]][()][:10]
            
            print(f"Loaded {len(X_test)} test samples")
    except Exception as e:
        print(f"Error loading test data: {e}")
        print("Creating random test data for demonstration...")
        X_test = np.random.rand(5, 28, 28)  # Adjust shape as needed
    
    # Make predictions
    print("\nMaking predictions...")
    results = predict_batch(model, X_test, label_encoder, visualize=True)
    
    # Print results
    print("\nPrediction Results:")
    print("-" * 60)
    for i, result in enumerate(results):
        print(f"Sample {i+1}:")
        print(f"  Predicted Class: {result['class']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        
        # Show top 3 predictions
        top_3_indices = np.argsort(result['probabilities'])[-3:][::-1]
        print("  Top 3 predictions:")
        for idx in top_3_indices:
            prob = result['probabilities'][idx]
            class_name = label_encoder.classes_[idx] if label_encoder else idx
            print(f"    {class_name}: {prob:.2%}")
        print()

if __name__ == "__main__":
    main()

