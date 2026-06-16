import numpy as np
import itertools

# Import your data, models, and custom evaluation functions
from feature_extraction import train_df, test_df
from models import GMM, ContinuousHMM, DiscreteHMM
from evaluate import accuracy, confusion_matrix, per_digit_metrics

# -------------------------------------------------------------------
# Custom Utilities
# -------------------------------------------------------------------
def custom_stratified_split(X_list, y_array, test_size=0.2, random_state=42):
    """Custom train-validation split that preserves class proportions."""
    np.random.seed(random_state)
    X_train, X_val, y_train, y_val = [], [], [], []
    
    unique_classes = np.unique(y_array)
    for cls in unique_classes:
        cls_indices = np.where(y_array == cls)[0]
        np.random.shuffle(cls_indices)
        
        split_idx = int(len(cls_indices) * (1 - test_size))
        
        train_idx = cls_indices[:split_idx]
        val_idx = cls_indices[split_idx:]
        
        for idx in train_idx:
            X_train.append(X_list[idx])
            y_train.append(y_array[idx])
            
        for idx in val_idx:
            X_val.append(X_list[idx])
            y_val.append(y_array[idx])
            
    train_shuffle = np.random.permutation(len(X_train))
    val_shuffle = np.random.permutation(len(X_val))
    
    return ([X_train[i] for i in train_shuffle],
            [X_val[i] for i in val_shuffle],
            np.array(y_train)[train_shuffle],
            np.array(y_val)[val_shuffle])

def normalize_mfccs(X_list):
    """Standardizes MFCCs to have mean=0 and variance=1 per utterance."""
    normalized_X = []
    for x in X_list:
        mean = np.mean(x, axis=0)
        std = np.std(x, axis=0) + 1e-8
        normalized_X.append((x - mean) / std)
    return normalized_X

def predict_dataset(models_dict, X_data):
    """Scores features against 10 models and returns the highest-scoring index."""
    predictions = []
    for x in X_data:
        scores = [models_dict[d].score(x) for d in range(10)]
        predictions.append(np.argmax(scores))
    return np.array(predictions)

# -------------------------------------------------------------------
# Tuning & Evaluation Logic
# -------------------------------------------------------------------
def tune_model(ModelClass, param_grid, X_train, y_train, X_val, y_val):
    """Finds the best hyperparameters using the validation set."""
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    best_acc = -1
    best_params = None
    
    print(f"\n--- Tuning {ModelClass.__name__} ---")
    
    for idx, params in enumerate(combinations):
        print(f"  [{idx + 1}/{len(combinations)}] Testing {params}...", end=" ", flush=True)
        
        models_dict = {}
        for digit in range(10):
            digit_features = [X_train[i] for i in range(len(y_train)) if y_train[i] == digit]
            
            X_fit = np.vstack(digit_features) if ModelClass.__name__ == "GMM" else digit_features
                
            model = ModelClass(**params)
            model.fit(X_fit)
            models_dict[digit] = model
            
        val_preds = predict_dataset(models_dict, X_val)
        acc = accuracy(y_val, val_preds)
        print(f"Val Acc: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_params = params
            
    print(f"-> BEST {ModelClass.__name__} Params: {best_params} (Val Acc: {best_acc:.4f})")
    return best_params

def train_and_evaluate_final(ModelClass, best_params, X_train_full, y_train_full, X_test, y_test):
    """Trains on all Speaker 1-5 data and evaluates on Speaker 6 data."""
    print(f"\nTraining Final {ModelClass.__name__} on Speakers 1-5...")
    final_models = {}
    
    for digit in range(10):
        digit_features = [X_train_full[i] for i in range(len(y_train_full)) if y_train_full[i] == digit]
        X_fit = np.vstack(digit_features) if ModelClass.__name__ == "GMM" else digit_features
        
        model = ModelClass(**best_params)
        model.fit(X_fit)
        final_models[digit] = model
        
    print(f"Testing Final {ModelClass.__name__} on Speaker 6...")
    test_preds = predict_dataset(final_models, X_test)
    
    
    final_acc = accuracy(y_test, test_preds)
    conf_mat = confusion_matrix(y_test, test_preds)
    metrics = per_digit_metrics(y_test, test_preds)
    
    print(f"==================================================")
    print(f"FINAL TEST ACCURACY ({ModelClass.__name__}): {final_acc:.4f}")
    print(f"==================================================")
    print("Confusion Matrix:")
    print(conf_mat)
    print("\nPer-Digit Metrics:")
    for d, m in metrics.items():
        print(f"  Digit {d}: Precision: {m['precision']:.4f}, Recall: {m['recall']:.4f}, F1: {m['f1']:.4f}")
    print(f"==================================================\n")

# -------------------------------------------------------------------
# Main Execution
# -------------------------------------------------------------------
if __name__ == "__main__":
    print("Preparing and Normalizing Data...")
    # Training Data (Speakers 1-5)
    X_train_full = normalize_mfccs(train_df['features'].tolist())
    y_train_full = train_df['digit'].values
    
    # Testing Data (Speaker 6)
    X_test = normalize_mfccs(test_df['features'].tolist())
    y_test = test_df['digit'].values
    
    # Create sub-split for tuning
    X_train_sub, X_val, y_train_sub, y_val = custom_stratified_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42
    )

    # Define grids to search
    gmm_grid = {'n_components': [3, 5, 8], 'max_iter': [50]}
    chmm_grid = {'n_states': [3, 5, 7], 'max_iter': [50]}
    dhmm_grid = {'n_states': [3, 5], 'n_observations': [16, 32], 'max_iter': [50]}

    print("================ STAGE 1: HYPERPARAMETER TUNING ================")
    best_gmm_params = tune_model(GMM, gmm_grid, X_train_sub, y_train_sub, X_val, y_val)
    best_chmm_params = tune_model(ContinuousHMM, chmm_grid, X_train_sub, y_train_sub, X_val, y_val)
    best_dhmm_params = tune_model(DiscreteHMM, dhmm_grid, X_train_sub, y_train_sub, X_val, y_val)
    
    print("\n================ STAGE 2: FINAL EVALUATION (SPEAKER 6) ================")
    train_and_evaluate_final(GMM, best_gmm_params, X_train_full, y_train_full, X_test, y_test)
    train_and_evaluate_final(ContinuousHMM, best_chmm_params, X_train_full, y_train_full, X_test, y_test)
    train_and_evaluate_final(DiscreteHMM, best_dhmm_params, X_train_full, y_train_full, X_test, y_test)