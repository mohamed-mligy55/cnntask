import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

def create_simple_cnn(input_shape=(28, 28, 1), num_classes=10):
    """
    Create a simple CNN model
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def train_model(model, x_train, y_train, x_test, y_test, epochs=10, batch_size=128):
    """
    Train the CNN model
    
    Args:
        model: Keras model to train
        x_train: Training images
        y_train: Training labels
        x_test: Test images
        y_test: Test labels
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    print("\nModel Architecture:")
    model.summary()
    
    # Train the model
    print("\nTraining the model...")
    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_test, y_test),
        verbose=1
    )
    
    # Evaluate the model
    print("\nEvaluating the model...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    return history, model

def main():
    """Main function to run the simple CNN example"""
    print("Loading MNIST dataset...")
    
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Normalize pixel values to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape data to include channel dimension
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
    
    print(f"Training samples: {x_train.shape[0]}")
    print(f"Test samples: {x_test.shape[0]}")
    print(f"Image shape: {x_train.shape[1:]}")
    
    # Create the model
    model = create_simple_cnn(input_shape=(28, 28, 1), num_classes=10)
    
    # Train the model
    history, trained_model = train_model(
        model, x_train, y_train, x_test, y_test,
        epochs=5,
        batch_size=128
    )
    
    # Save the model
    model.save('simple_cnn_model.h5')
    print("\nModel saved as 'simple_cnn_model.h5'")
    
    return trained_model, history

if __name__ == "__main__":
    model, history = main()
