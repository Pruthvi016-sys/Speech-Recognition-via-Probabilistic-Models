import numpy as np

# Import your exact DataFrames, custom models, and custom evaluation metrics
from feature_extraction import train_df, test_df
from models import GMM, ContinuousHMM, DiscreteHMM 
from evaluate import accuracy, confusion_matrix, per_digit_metrics
from plots import plot_confusion_matrix, plot_overall_accuracy, plot_per_digit_f1, plot_em_convergence
# -------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------
def normalize_mfccs(X_list):
    """Standardizes MFCCs to have mean=0 and variance=1 per utterance."""
    normalized_X = []
    for x in X_list:
        mean = np.mean(x, axis=0)
        std = np.std(x, axis=0) + 1e-8
        normalized_X.append((x - mean) / std)
    return normalized_X

def predict_dataset(models_dict, X_data):
    """Scores a list of features against all 10 digit models and picks the best one."""
    predictions = []
    for x in X_data:
        scores = [models_dict[d].score(x) for d in range(10)]
        predictions.append(np.argmax(scores))
    return np.array(predictions)

# -------------------------------------------------------------------
# Main Training & Evaluation
# -------------------------------------------------------------------
if __name__ == "__main__":
    
    print("\nPreparing and Normalizing Data...")
    
    # Train purely on Speakers 1-5
    X_train = normalize_mfccs(train_df['features'].tolist())
    y_train = train_df['digit'].values
    
    # Test purely on Speaker 6
    X_test = normalize_mfccs(test_df['features'].tolist())
    y_test = test_df['digit'].values

    # -------------------------------------------------------------------
    # 1. Train GMMs
    # BEST GMM Params: {'n_components': 8, 'max_iter': 50}
    # -------------------------------------------------------------------
    print("\n--- Training GMMs ---")
    gmm_models = {}
    for digit in range(10):
        digit_features = [X_train[i] for i in range(len(y_train)) if y_train[i] == digit]
        X_stacked = np.vstack(digit_features)
        
        model = GMM(n_components=8, max_iter=50) 
        model.fit(X_stacked)
        gmm_models[digit] = model

    # -------------------------------------------------------------------
    # 2. Train Continuous HMMs
    # BEST ContinuousHMM Params: {'n_states': 5, 'max_iter': 50}
    # -------------------------------------------------------------------
    print("\n--- Training Continuous HMMs ---")
    hmm_models = {}
    for digit in range(10):
        digit_features = [X_train[i] for i in range(len(y_train)) if y_train[i] == digit]
        
        model = ContinuousHMM(n_states=5, max_iter=50) 
        model.fit(digit_features)
        hmm_models[digit] = model

    # -------------------------------------------------------------------
    # 3. Train Discrete HMMs
    # BEST DiscreteHMM Params: {'n_states': 5, 'n_observations': 32, 'max_iter': 50}
    # -------------------------------------------------------------------
    print("\n--- Training Discrete HMMs ---")
    dhmm_models = {}
    for digit in range(10):
        digit_features = [X_train[i] for i in range(len(y_train)) if y_train[i] == digit]
        
        model = DiscreteHMM(n_states=5, n_observations=32, max_iter=50) 
        model.fit(digit_features)
        dhmm_models[digit] = model

    
    # -------------------------------------------------------------------
    # Evaluate All Models & Generate Plots
    # -------------------------------------------------------------------
    model_configs = [
        ("GMM", gmm_models), 
        ("Continuous HMM", hmm_models),
        ("Discrete HMM", dhmm_models)
    ]

    model_names = []
    test_accuracies = []
    all_digit_metrics = []

    for model_name, trained_models in model_configs:
        print(f"\n================ {model_name} EVALUATION ================")
        
        # Test Metrics (Speaker 6 Only)
        test_preds = predict_dataset(trained_models, X_test)
        test_acc = accuracy(y_test, test_preds)
        print(f"Test Accuracy (Speaker 6): {test_acc:.4f}")
        
        model_names.append(model_name)
        test_accuracies.append(test_acc)
        
        print("\n--- Confusion Matrix (Speaker 6) ---")
        conf_mat = confusion_matrix(y_test, test_preds, n_classes=10)
        print(conf_mat)
        plot_confusion_matrix(conf_mat, model_name) # <-- Generates heatmap
        
        print("\n--- Per-Digit Metrics (Speaker 6) ---")
        digit_metrics = per_digit_metrics(y_test, test_preds, n_classes=10)
        all_digit_metrics.append(digit_metrics)
        for d in range(10):
            print(f"Digit {d}: Precision = {digit_metrics[d]['precision']:.4f}, "
                  f"Recall = {digit_metrics[d]['recall']:.4f}, "
                  f"F1 = {digit_metrics[d]['f1']:.4f}")

        # Plot convergence for Digit 0 as an example for the report
        if hasattr(trained_models[0], 'log_likelihood_history'):
            plot_em_convergence(trained_models[0].log_likelihood_history, digit=0, model_name=model_name)

    # Generate comparative plots
    plot_overall_accuracy(model_names, test_accuracies)
    plot_per_digit_f1(all_digit_metrics, model_names)
    
    print("\nAll plots have been saved to the 'plots/' directory!")