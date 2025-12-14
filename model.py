import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn_model(input_shape=(512, 512, 1)):
    """
    Builds the CNN model based on the architecture from the Doshi et al. paper.
    This implementation is based on 'Model 3' from Table II.
    """
    model = models.Sequential()

    # --- Feature Extraction Blocks ---
    # The architecture consists of 5 blocks of Convolution, Pooling, and Dropout.
    
    # Input Layer
    model.add(layers.Input(shape=input_shape))

    # Block 1
    model.add(layers.Conv2D(16, (5, 5), strides=2, padding='same', name='conv1'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Conv2D(16, (3, 3), strides=1, padding='same', name='conv2'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.1))

    # Block 2
    model.add(layers.Conv2D(32, (3, 3), strides=2, padding='same', name='conv3'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Conv2D(32, (3, 3), strides=1, padding='same', name='conv4'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.2))

    # Block 3
    model.add(layers.Conv2D(64, (3, 3), strides=1, padding='same', name='conv5'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Conv2D(64, (3, 3), strides=1, padding='same', name='conv6'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Conv2D(64, (3, 3), strides=1, padding='same', name='conv7'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.3))

    # Block 4
    model.add(layers.Conv2D(96, (3, 3), strides=1, padding='same', name='conv8'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Conv2D(96, (3, 3), strides=1, padding='same', name='conv9'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Conv2D(96, (3, 3), strides=1, padding='same', name='conv10'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.4))

    # Block 5
    model.add(layers.Conv2D(128, (3, 3), strides=1, padding='same', name='conv11'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Conv2D(128, (3, 3), strides=1, padding='same', name='conv12'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.5))

    # --- Classification Head ---
    model.add(layers.Flatten())

    # Hidden Layer 1
    model.add(layers.Dense(256, name='hidden1'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Dropout(0.5))
    
    # Hidden Layer 2
    model.add(layers.Dense(256, name='hidden2'))
    model.add(layers.LeakyReLU(alpha=0.01))
    model.add(layers.Dropout(0.5))

    # Output Layer
    model.add(layers.Dense(5, activation='softmax', name='output'))

    return model

if __name__ == '__main__':
    # Build the model
    dr_model = build_cnn_model()
    # Print a summary of the architecture
    dr_model.summary()