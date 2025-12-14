# Diabetic Retinopathy Detection using CNN

A deep learning project that utilizes a Convolutional Neural Network (CNN) to detect and classify stages of Diabetic Retinopathy from retinal fundus images. The model is built using TensorFlow/Keras and achieves classification across 5 severity levels.

## 📌 Project Overview

Diabetic Retinopathy (DR) is a complication of diabetes that affects the eyes. Early detection is crucial to prevent blindness. This project automates the screening process by analyzing retinal images.

  * **Model Architecture:** Custom CNN inspired by Doshi et al. (Table II, Model 3).
  * **Input:** 512x512 grayscale retinal images.
  * **Output:** Classification into 5 classes (0-4 severity).
  * **Tech Stack:** Python, TensorFlow, Keras, OpenCV, NumPy.

## 📂 Dataset

**Source:** [Diabetic Retinopathy Detection (Kaggle)](https://www.kaggle.com/c/diabetic-retinopathy-detection/data)  
*(Note: You can also use the APTOS 2019 Blindness Detection dataset for a smaller, cleaner alternative).*

### Data Structure

To run this project, you must download the dataset and organize it into the following folder structure. The code expects the images to be pre-split into `train` and `val` folders, and inside those, organized by class (0, 1, 2, 3, 4).

```text
processed_images/
├── train/
│   ├── 0/   (No DR)
│   ├── 1/   (Mild)
│   ├── 2/   (Moderate)
│   ├── 3/   (Severe)
│   └── 4/   (Proliferative DR)
└── val/
    ├── 0/
    ├── 1/
    ├── ...
```

## 🛠️ Installation

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/YOUR_USERNAME/Diabetic-Retinopathy-Detection.git
    cd Diabetic-Retinopathy-Detection
    ```

2.  **Create a virtual environment (Recommended):**

    ```bash
    python -m venv dr_env
    # Windows
    .\dr_env\Scripts\activate
    # Mac/Linux
    source dr_env/bin/activate
    ```

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

## 🚀 How to Run

### 1\. Preprocessing (Optional)

If you have raw images and need to resize/gray-scale them, you can write a script using OpenCV. Ensure your final images are **512x512** and placed in the `processed_images` directory as shown above.

### 2\. Training the Model

To start the training process, run the training script. This will compile the CNN, set up data generators, and save the trained model as `dr_model.h5`.

```bash
python train.py
```

  * **Batch Size:** 16 (Adjust based on GPU memory)
  * **Epochs:** 25
  * **Learning Rate:** 0.003 (SGD)

### 3\. Using the GPU

This project is configured to run on NVIDIA GPUs for faster training. Ensure you have the correct NVIDIA Drivers and CUDA Toolkit installed.

  * **Check GPU availability:**
    ```python
    python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
    ```

## 📊 Model Architecture Details

The model consists of 5 convolutional blocks followed by a classification head:

1.  **Conv Blocks:** 5 blocks with increasing filters (16, 32, 64, 96, 128). Each block contains Conv2D layers, LeakyReLU activation, MaxPooling, and Dropout.
2.  **Dense Layers:** Two fully connected layers with 256 neurons each.
3.  **Output Layer:** Softmax activation with 5 units (one for each class).

## 📄 License

[MIT](https://choosealicense.com/licenses/mit/)

-----

### **Next Steps for You**

1.  **Create the File:** Create a file named `README.md` in your folder.
2.  **Paste & Edit:** Paste the text above. **Make sure to replace** `YOUR_USERNAME` in the clone link with your actual GitHub username.
3.  **Push:** Add, commit, and push this file to GitHub just like you did with your code.

<!-- end list -->

```powershell
git add README.md
git commit -m "Add documentation"
git push
```
