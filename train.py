import os
# Set this to the index of your external GPU BEFORE importing TensorFlow
os.environ['CUDA_VISIBLE_DEVICES'] = '0' 
import tensorflow as tf
# the model-building function from your model.py file
from model import build_cnn_model

# --- Configuration ---
PROCESSED_DATA_DIR = 'processed_images'
IMG_SIZE = 512
BATCH_SIZE = 16 # A smaller batch size is safer for memory
EPOCHS = 25

# --- Main Training Logic ---
if __name__ == '__main__':
    # Define the paths to your training and validation data
    # NOTE: This assumes your 'processed_images' folder contains 'train' and 'val' subdirectories
    train_dir = f'{PROCESSED_DATA_DIR}/train'
    val_dir = f'{PROCESSED_DATA_DIR}/val'

    # --- Create Data Generators ---
    # This is the new, memory-efficient way to load data.
    # It creates datasets that load images from disk in batches.
    print("--- Setting up data generators ---")

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels='inferred',       # Labels are inferred from the folder names ('0', '1', etc.)
        label_mode='int',        # We will use integer labels
        image_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',  # Our images are single-channel
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels='inferred',
        label_mode='int',
        image_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        batch_size=BATCH_SIZE,
        shuffle=False            # No need to shuffle validation data
    )

    # --- Normalize the data ---
    # We create a normalization layer that will be applied to the data on-the-fly.
    normalization_layer = tf.keras.layers.Rescaling(1./255)
    train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
    validation_dataset = validation_dataset.map(lambda x, y: (normalization_layer(x), y))

    # Build the model
    print("--- Building Model ---")
    model = build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 1))
    
    # Configure the optimizer
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.003, momentum=0.9, nesterov=True)

    # Compile the model
    # We use 'sparse_categorical_crossentropy' because our labels are integers, not one-hot encoded
    print("--- Compiling Model ---")
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    
    # Train the model using the data generators
    print("--- Starting Training ---")
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS
    )

    # Save the trained model
    print("--- Training Complete. Saving model. ---")
    model.save('dr_model.h5')
    print("Model saved to dr_model.h5")