import librosa
import numpy as np

def extract_and_normalize_features(file_path):
    """
    Extracts MFCCs from a given audio file and normalizes them,
    matching the training pipeline perfectly.
    """
    # 1. Load audio
    audio_signal, sample_rate = librosa.load(file_path, sr=None)
    
    # 2. Extract MFCCs
    mfcc_features = librosa.feature.mfcc(y=audio_signal, sr=sample_rate, n_mfcc=13, n_fft=512)
    mfcc_features = mfcc_features.T 
    
    # 3. Normalize (Mean=0, Variance=1)
    mean = np.mean(mfcc_features, axis=0)
    std = np.std(mfcc_features, axis=0) + 1e-8
    normalized_features = (mfcc_features - mean) / std
    
    return normalized_features

def predict_digit(file_path, trained_models_dict):
    """
    Takes an audio file path and a dictionary of trained models (0-9).
    Outputs the digit that is being spoken based on the highest log-likelihood.
    """

    features = extract_and_normalize_features(file_path)
    
   
    scores = []
    for digit in range(10):
  
        log_likelihood = trained_models_dict[digit].score(features)
        scores.append(log_likelihood)
  
    predicted_digit = np.argmax(scores)
    
    return predicted_digit

