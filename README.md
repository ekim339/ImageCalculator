# Handwritten Math Symbols CNN Classifier

This project contains scripts to load, train, and use a CNN classifier for handwritten mathematical symbols.

## Setup

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Scripts

### 1. `load_h5_data.py`
Loads and explores the structure of the h5 data file.

**Usage:**
```bash
python load_h5_data.py
```

**Output:**
- Displays all keys in the h5 file
- Shows the shape and data type of each dataset
- Prints sample data

### 2. `cnn_classifier.py`
Trains a CNN classifier on the handwritten math symbols dataset.

**Usage:**
```bash
python cnn_classifier.py
```

**Features:**
- Automatically loads data from `handwritten_math_symbols.h5`
- Preprocesses and normalizes the data
- Splits data into training, validation, and test sets
- Builds a deep CNN model with:
  - 3 convolutional blocks
  - Batch normalization
  - Dropout for regularization
  - Dense layers for classification
- Trains with:
  - Early stopping
  - Learning rate reduction
  - Model checkpointing
- Evaluates on test set
- Generates visualization plots

**Output:**
- `best_model.keras` - Best model during training
- `math_symbols_classifier.keras` - Final trained model
- `training_history.png` - Training and validation accuracy/loss curves
- `predictions_visualization.png` - Sample predictions on test data

### 3. `predict.py`
Makes predictions using the trained model.

**Usage:**
```bash
python predict.py
```

**Features:**
- Loads the trained model
- Makes predictions on test samples
- Visualizes predictions with confidence scores
- Shows top-3 predictions for each sample

## Model Architecture

The CNN model consists of:
- **Input Layer**: Grayscale images
- **3 Convolutional Blocks**: Each with:
  - 2x Conv2D layers (32, 64, 128 filters)
  - Batch Normalization
  - MaxPooling2D
  - Dropout (0.25)
- **Dense Layers**:
  - Flatten
  - Dense(256) + BatchNorm + Dropout(0.5)
  - Dense(128) + BatchNorm + Dropout(0.5)
  - Dense(num_classes) with softmax activation

## Training Details

- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy
- **Metrics**: Accuracy
- **Batch Size**: 32
- **Max Epochs**: 50 (with early stopping)
- **Data Split**: 80% train, 10% validation, 10% test

## Customization

To modify the model architecture, edit the `build_cnn_model()` function in `cnn_classifier.py`.

To change training parameters (epochs, batch size, etc.), modify the values in the `main()` function.

## Requirements

- Python 3.8+
- TensorFlow 2.13+
- h5py
- NumPy
- Matplotlib
- scikit-learn

