import cv2
import os
from tqdm import tqdm

# --- Configuration ---
# IMPORTANT: Point this to the parent directory containing 'test', 'train', and 'val'
INPUT_DIR = r'E:\Diebatic Retenopathy\archive\augmented_resized_v2' 
OUTPUT_DIR = 'processed_images'
IMAGE_SIZE = 512

# --- Main Script ---
def preprocess_images_recursive():
    """
    Recursively finds all images in the INPUT_DIR, applies pre-processing,
    and saves them to the OUTPUT_DIR while maintaining the original folder structure.
    """
    image_paths = []
    # Use os.walk() to find all image files in all subdirectories
    print("Finding all image files...")
    for root, dirs, files in os.walk(INPUT_DIR):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(root, file))

    if not image_paths:
        print(f"Error: No images found in '{INPUT_DIR}' or its subdirectories.")
        return

    print(f"Found {len(image_paths)} images. Starting pre-processing...")

    # Process each image with a progress bar
    for input_path in tqdm(image_paths, desc="Processing Images"):
        try:
            # Create the corresponding output path by replacing the input base with the output base
            output_path = input_path.replace(INPUT_DIR, OUTPUT_DIR)
            
            # Ensure the output directory for the current image exists
            output_subdir = os.path.dirname(output_path)
            if not os.path.exists(output_subdir):
                os.makedirs(output_subdir)

            # Read the original image
            image = cv2.imread(input_path)
            if image is None:
                print(f"\nWarning: Could not read image {input_path}. Skipping.")
                continue

            # Step 2.1: Resize the image
            image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

            # Step 2.2: Extract the green channel
            green_channel = image[:, :, 1]

            # Step 2.3: Apply histogram equalization
            equalized_green_channel = cv2.equalizeHist(green_channel)

            # Save the final processed image
            cv2.imwrite(output_path, equalized_green_channel)

        except Exception as e:
            print(f"\nError processing {input_path}: {e}")

    print("\nPre-processing complete!")
    print(f"All processed images are saved in '{OUTPUT_DIR}', maintaining the original structure.")

if __name__ == '__main__':
    preprocess_images_recursive()