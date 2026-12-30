# COVID-19 Chest X-Ray Image Classification

A deep-learning project that classifies chest X-ray images into three categories — **COVID-19**, **Normal**, and **Viral Pneumonia** — using convolutional neural networks (CNNs). A Streamlit application provides an interface for uploading an X-ray image and viewing the model's predicted class and class probabilities.

> **Important:** This is an educational demonstration, not a medical device. It must not be used to diagnose, screen, or make treatment decisions.

## Live Demo

[Open the Streamlit application](https://anikettiwari670-covid-19-image-detection-app-szcztn.streamlit.app)

## Project Overview

The project explores three image-classification approaches:

| Model | Test accuracy | Weighted F1-score |
|---|---:|---:|
| Basic CNN | 92.06% | 0.92 |
| VGG16 transfer learning | 33.33% | 0.17 |
| ResNet50 with augmentation | 31.75% | 0.15 |

*These values were listed in the repository's earlier README. The notebook currently committed does not contain saved training/evaluation outputs, so the figures cannot be independently verified from the repository. Re-run the notebook and publish the resulting classification reports and confusion matrices before treating them as validated results.*

The Basic CNN was selected as the deployed model based on the model-comparison workflow in the notebook.

## Dataset

The notebook can download the **COVID-19 Image Dataset** from Kaggle using the Kaggle CLI:

[ pranavraikokte/covid19-image-dataset ](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset)

Configure Kaggle credentials locally (for example, in `~/.kaggle/kaggle.json`) and never commit API credentials. The notebook extracts the archive under the ignored `data/` directory and saves the trained model in the repository root for `app.py`.

The three classes used by the project are:

- **Covid**
- **Normal**
- **Viral Pneumonia**

The notebook documents 251 images loaded for the experiment. It reads images from the dataset's `train` directory and resizes them to 128 × 128 pixels. Check the dataset's licence and terms before redistributing the images.

## Model Development

The notebook (`CNN_Mini_Project.ipynb`) covers the following workflow:

1. Configure Kaggle CLI credentials locally, then run the notebook download and extraction cells. The notebook uses a repository-relative `data/` directory and no longer requires Google Drive or Colab.
2. Load the three image classes and resize images to 128 × 128 pixels.
3. Normalize pixel values to the range [0, 1].
4. Encode class labels for multiclass classification.
5. Split the data into training, validation, and test sets.
6. Train and compare a basic CNN, VGG16 transfer-learning model, and ResNet50 transfer-learning model with image augmentation.
7. Evaluate the models using accuracy, classification reports, confusion matrices, and weighted F1-score.
8. Save the selected Basic CNN model as `COVID-19_best_model.keras`.

### Note about the data split

Although the notebook comment says 70/15/15, the actual `train_test_split` calls use a 50% first split followed by dividing that half equally into validation and test sets. This results in approximately **50% training, 25% validation, and 25% testing**. Update the notebook comment or split code so the documentation and implementation agree.

## Streamlit Application

The application (`app.py`) allows a user to:

1. Upload a chest X-ray image in JPG, JPEG, or PNG format.
2. Preview the uploaded image.
3. Receive a predicted class: Covid, Normal, or Viral Pneumonia.
4. View the model's confidence for the predicted class and the probability scores for all three classes.

### Image preprocessing in the app

- Convert the uploaded image to RGB using Pillow.
- Convert RGB to BGR for OpenCV processing.
- Resize the image to 128 × 128 pixels.
- Normalize pixel values by dividing by 255.
- Add a batch dimension before passing the image to the CNN.

The preprocessing must remain consistent with the model's training pipeline.

## Repository Structure

```text
COVID-19-Image-Detection/
├── CNN_Mini_Project.ipynb
├── COVID-19_best_model.keras
├── Covid19_Chest_Xrays.docx
├── app.py
├── requirements.txt
├── runtime.txt
├── .gitattributes
└── README.md
```

| File | Description |
|---|---|
| `CNN_Mini_Project.ipynb` | Notebook for data preparation, CNN training, model comparison, and evaluation |
| `COVID-19_best_model.keras` | Saved Basic CNN model (stored using Git LFS) |
| `Covid19_Chest_Xrays.docx` | Supporting project document |
| `app.py` | Streamlit image-classification application |
| `requirements.txt` | Python dependencies |
| `runtime.txt` | Python runtime declaration |
| `.gitattributes` | Git LFS tracking configuration for Keras model files |

## Run Locally

### 1. Clone the repository

The model is tracked with Git LFS. Install Git LFS before cloning so the actual model file is downloaded rather than only its pointer.

```bash
git lfs install
git clone https://github.com/anikettiwari670-alt/COVID-19-Image-Detection.git
cd COVID-19-Image-Detection
```

If you already cloned the repository without downloading LFS files, run:

```bash
git lfs pull
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Streamlit app

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Technology Stack

- **Python** — application and model-development language
- **TensorFlow / Keras** — CNN construction, training, and inference
- **OpenCV** — image resizing and colour-space conversion
- **Pillow** — image loading
- **NumPy** — image-array processing
- **Pandas** — tabular result handling in the notebook
- **Scikit-learn** — data splitting, label encoding, class weights, and evaluation metrics
- **Streamlit** — interactive web application
- **Jupyter / Kaggle CLI** — notebook execution and dataset download

## Limitations and Responsible Use

- The dataset used in the notebook is small (251 images documented in the notebook), so the model may not generalize to images from other hospitals, scanners, populations, or acquisition protocols.
- A model's confidence score is not the same as diagnostic certainty or a clinically validated probability.
- The project has not established clinical validity, external validation, or suitability for real-world patient care.
- The repository's notebook does not include saved evaluation outputs, and the previously listed metrics should be independently reproduced.
- The notebook loads the dataset's `train` directory and performs its own split; verify that there is no patient-level overlap or other data leakage before interpreting test performance.
- The model artifact is stored through Git LFS. A normal clone without Git LFS may leave only a small pointer file, preventing the app from loading the model.

**Do not use this application for medical diagnosis or clinical decision-making.** A qualified healthcare professional must interpret medical images in the appropriate clinical context.

## Future Improvements

- Re-run the experiment and commit reproducible evaluation outputs, including per-class precision, recall, F1-score, and confusion matrices.
- Use a larger, diverse, appropriately licensed dataset and an independent external test set.
- Review the train/validation/test split and check for patient-level leakage.
- Add automated tests for image preprocessing, model loading, and prediction.
- Document dataset attribution, model limitations, and the intended scope of use.
- Consider adding explainability visualizations only after validating that they are implemented and interpreted appropriately.

## Model File Safety

Load model files only from trusted sources. Keep the model artifact and its preprocessing assumptions versioned together.

---

*Created as an educational deep-learning project for multiclass chest X-ray image classification.*
