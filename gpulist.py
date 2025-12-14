import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')

if gpus:
  print(f"Found {len(gpus)} GPUs:")
  # Loop through the available GPUs and print their details
  for i, gpu in enumerate(gpus):
    print(f"  GPU Index {i}: {gpu.name} - Type: {gpu.device_type}")
else:
  print("No GPUs found by TensorFlow.")