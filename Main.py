# Import required libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import os
import pickle
import time

# Enable mixed precision training for faster performance
tf.keras.mixed_precision.set_global_policy('mixed_float16')


# Set up data generators with augmentation
def create_data_generators(data_dir, img_size=(224, 224), batch_size=32):
    """
    Create train, validation, and test data generators
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Validation and test - only rescaling
    val_test_datagen = ImageDataGenerator(rescale=1. / 255)

    # Train generator
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    # Validation generator
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'val'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    # Test generator
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator


# Build a simple CNN from scratch
def build_cnn_model(input_shape=(224, 224, 3), num_classes=2):
    """
    Build a CNN model from scratch
    """
    model = models.Sequential([
        # First convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Second convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Third convolutional block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Fourth convolutional block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Dense layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax', dtype='float32')
    ])

    return model


# Create transfer learning model with ResNet50
def build_resnet50_model(input_shape=(224, 224, 3), num_classes=2):
    """
    Build transfer learning model using ResNet50
    """
    # Load pre-trained ResNet50 without top layers
    base_model = applications.ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )

    # Freeze the base model
    base_model.trainable = False

    # Create new model on top
    inputs = keras.Input(shape=input_shape)

    # Preprocessing (ResNet50 specific)
    x = applications.resnet.preprocess_input(inputs)

    # Pass through base model
    x = base_model(x, training=False)

    # Add new layers
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)

    model = keras.Model(inputs, outputs)

    return model, base_model


# Compile and train model with fast training techniques
def train_model_fast(model, train_gen, val_gen, epochs=20, model_name='model'):
    """
    Train model with optimized settings for speed
    """
    # Compile model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks for faster and better training
    callbacks = [
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            f'best_{model_name}.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
    ]

    # Train the model
    start_time = time.time()

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")

    return history, model


# Fine-tune the model
def fine_tune_model(model, base_model, train_gen, val_gen, epochs=10):
    """
    Fine-tune the model by unfreezing some layers
    """
    # Unfreeze top layers of base model
    base_model.trainable = True

    # Freeze first 100 layers (adjust based on your needs)
    for layer in base_model.layers[:100]:
        layer.trainable = False

    # Recompile with lower learning rate
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Fine-tune
    history_fine = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        verbose=1
    )

    return history_fine, model


# Evaluate model
def evaluate_model(model, test_gen):
    """
    Evaluate model on test set
    """
    # Get predictions
    test_gen.reset()
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    # Get class labels
    class_labels = list(test_gen.class_indices.keys())

    # Classification report
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_labels,
                yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()

    return predictions, y_pred, y_true, class_labels


# Plot training history
def plot_history(history, model_name):
    """
    Plot training history
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title(f'{model_name} - Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Plot loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title(f'{model_name} - Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


# Main training pipeline
def main_training_pipeline(data_dir, img_size=(224, 224), batch_size=32):
    """
    Complete training pipeline
    """
    print("Setting up data generators...")
    train_gen, val_gen, test_gen = create_data_generators(
        data_dir, img_size, batch_size
    )

    num_classes = len(train_gen.class_indices)
    print(f"Number of classes: {num_classes}")
    print(f"Class labels: {list(train_gen.class_indices.keys())}")

    # Save class indices for later use
    with open('class_indices.pkl', 'wb') as f:
        pickle.dump(train_gen.class_indices, f)

    # Model 1: Train CNN from scratch
    print("\n" + "=" * 50)
    print("Training CNN from scratch...")
    print("=" * 50)

    cnn_model = build_cnn_model(
        input_shape=(img_size[0], img_size[1], 3),
        num_classes=num_classes
    )

    cnn_history, cnn_model = train_model_fast(
        cnn_model, train_gen, val_gen,
        epochs=4,  # Adjust based on your needs
        model_name='cnn_model'
    )

    # Evaluate CNN
    print("\nEvaluating CNN model...")
    evaluate_model(cnn_model, test_gen)
    plot_history(cnn_history, 'CNN Model')

    # Model 2: Transfer Learning with ResNet50
    print("\n" + "=" * 50)
    print("Training ResNet50 with Transfer Learning...")
    print("=" * 50)

    resnet_model, base_model = build_resnet50_model(
        input_shape=(img_size[0], img_size[1], 3),
        num_classes=num_classes
    )

    # Initial training
    resnet_history, resnet_model = train_model_fast(
        resnet_model, train_gen, val_gen,
        epochs=20,  # Fewer epochs for transfer learning
        model_name='resnet50_model'
    )

    # Fine-tuning
    print("\n" + "=" * 50)
    print("Fine-tuning ResNet50...")
    print("=" * 50)

    resnet_fine_history, resnet_model = fine_tune_model(
        resnet_model, base_model, train_gen, val_gen, epochs=10
    )

    # Evaluate ResNet50
    print("\nEvaluating ResNet50 model...")
    evaluate_model(resnet_model, test_gen)
    plot_history(resnet_history, 'ResNet50 Model')

    # Save the best model
    print("\n" + "=" * 50)
    print("Saving models...")
    print("=" * 50)

    # Save both models
    cnn_model.save('cnn_fish_classifier.h5')
    resnet_model.save('resnet50_fish_classifier.h5')

    print("Models saved successfully!")

    # Compare model performances
    print("\n" + "=" * 50)
    print("Model Comparison")
    print("=" * 50)

    # Evaluate both models on test set
    print("\n1. CNN Model Performance:")
    test_gen.reset()
    cnn_loss, cnn_acc = cnn_model.evaluate(test_gen, verbose=0)
    print(f"   Test Accuracy: {cnn_acc:.4f}")
    print(f"   Test Loss: {cnn_loss:.4f}")

    print("\n2. ResNet50 Model Performance:")
    test_gen.reset()
    resnet_loss, resnet_acc = resnet_model.evaluate(test_gen, verbose=0)
    print(f"   Test Accuracy: {resnet_acc:.4f}")
    print(f"   Test Loss: {resnet_loss:.4f}")

    return {
        'cnn_model': cnn_model,
        'resnet_model': resnet_model,
        'class_indices': train_gen.class_indices
    }


# Run training
if __name__ == "__main__":
    # Specify your dataset directory
    data_dir = 'data'  # Update this path

    # Check if directory exists
    if os.path.exists(data_dir):
        # Train models
        results = main_training_pipeline(
            data_dir=data_dir,
            img_size=(128, 128),
            batch_size=32
        )
    else:
        print(f"Directory {data_dir} does not exist!")
        print("Please update the data_dir variable with your dataset path.")