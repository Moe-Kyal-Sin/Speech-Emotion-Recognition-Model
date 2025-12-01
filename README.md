# SpeechEmotionRecognition
Coursework submission for Module 6001CMD Machine Learning.
# Machine Learning Coursework (6001CMD)

**Student Name:** Moe Kyal Sin
**Student ID:** 16588433
**Module:** 6001CMD Machine Learning
**Submission Date:** December 1st, 2025

---

## 1. Project Overview
This project focuses on **Speech Emotion Recognition (SER)**, a classification problem aiming to identify human emotions (Anger, Disgust, Fear, Happiness, Neutral, Sadness) from raw audio signals.

The project implements a rigorous data processing pipeline including audio normalization, silence trimming, and unsupervised anomaly detection. Three machine learning models are compared:
1.  Random Forest Classifier.
2.  Support Vector Machine (SVM).
2.  Convolutional Recurrent Neural Network (CRNN) with Attention Pooling, tuned using Keras Tuner.

## 2. Dataset Information
**Source URL:** [https://github.com/CheyneyComputerScience/CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)

* **Dataset Name:** CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset).
* **Description:** A dataset of 7,442 original clips from 91 actors. These clips were filmed with actors speaking from a selection of 12 sentences using one of 6 different emotions (Anger, Disgust, Fear, Happy, Neutral, and Sad).
* **Modality:** This project utilizes the **Audio** modality only.

### Feature Engineering Versions
To optimize model performance, feature engineering evolved across three versions:

* **Version 1 (Baseline): MFCC-13**
    * Features: Classic 13 MFCCs.
    * Outcome: Simple efficient, but resulted in confusion between high-energy emotions (Anger vs. Happiness).
* **Version 2 (High Res): MFCC-40**
    * Features: Increased MFCC detail to 40 coefficients.
    * Outcome: Improved representation but still lacked pitch/texture cues.
* **Version 3 (Final Hybrid): Multi-Modal Acoustic Features**
    * Features: MFCC-40 + Chroma STFT (Pitch) + Spectral Contrast (Texture) + Deltas (Temporal Dynamics).
    * Outcome: Best performance. This version is used for the final CRNN training.

## 3. Repository Contents
* **`SpeechEmotionRecognition.ipynb`**: The complete Jupyter Notebook containing data loading, cleaning, feature extraction, model training (Random Forest & CRNN), hyperparameter tuning, and evaluation.
* **`VideoDemographics.csv`**: Metadata file containing actor demographics (Age, Race, Ethnicity).
* **`Demo_vid.mp4`**: A 5-minute video demonstrating the execution of the pipeline and results.

## 4. How to Run
**Note:** This notebook was developed in **Google Colab** using data mounted from Google Drive.

### Prerequisites
* Python 3.x
* Libraries: `librosa`, `noisereduce`, `tensorflow`, `keras_tuner`, `pandas`, `numpy`, `sklearn`, `matplotlib`, `seaborn`.

### Execution Steps
1.  **Data Setup:**
    * Download the AudioWAV files from the CREMA-D source link.
    * Ensure `VideoDemographics.csv` is available.
    * *If running locally:* Update the `data_dir` path in the notebook to point to your local folder containing the .wav files.
    * *If running in Colab:* Upload the audio folder and CSV to your Google Drive and mount the drive as shown in the notebook code blocks.

2.  **Feature Extraction Pipeline:**
    * Run the cells under "Dataset Derivation Pipeline". This will load raw audio, trim silence, resample, and extract the Hybrid Features (Version 3).
    * *Note:* This process utilizes `ProcessPoolExecutor` for parallel processing but may take time depending on hardware.

3.  **Model Training:**
    * **Random Forest:** Run the cells under "Random Forest" to flattening features and train.
    * **SVM** Run the cells under "Support Vector Machine" to flattening features and train.
    * **CRNN:** Run the cells under "Convolutional Neural Network" to build the tensor inputs and perform Hyperband tuning via Keras Tuner.

---
**Declaration:** This work is my own independent work for the Coventry University Group assessment.
