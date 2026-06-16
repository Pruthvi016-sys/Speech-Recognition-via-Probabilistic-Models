import os
import librosa
import numpy as np
import pandas as pd

folder_path = "recordings" 
all_files = os.listdir(folder_path)

data_list = []
print("Starting to process audio files...")

for file_name in all_files:

    parts = file_name.split("_")
        
    digit_label = int(parts[0])

    speaker_id = int(parts[1].replace("speaker", ""))

    file_full_path = os.path.join(folder_path, file_name)
        
    audio_signal, sample_rate = librosa.load(file_full_path, sr=None)
    
    mfcc_features = librosa.feature.mfcc(y=audio_signal, sr=sample_rate, n_mfcc=13, n_fft = 512)
    
    mfcc_features = mfcc_features.T 
    
    data_list.append([digit_label, speaker_id, mfcc_features])

df = pd.DataFrame(data_list, columns=['digit', 'speaker', 'features'])

train_df = df[df['speaker'] <= 5]
test_df = df[df['speaker'] == 6]

print(f"Total files processed: {len(df)}")
print(f"Training samples: {len(train_df)}")
print(f"Testing samples: {len(test_df)}")

# print("\n--- DataFrame Summary ---")
# print(train_df.head())

# first_recording_features = train_df.iloc[0]['features']
# print(f"\nShape of features for the first recording: {first_recording_features.shape}")


# print("\nFirst 5 time-frames of MFCCs (Row = Time, Col = Feature):")
# print(first_recording_features[:5, :])