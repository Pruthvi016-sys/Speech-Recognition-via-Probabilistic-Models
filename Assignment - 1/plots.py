import matplotlib.pyplot as plt
import numpy as np
import os


if not os.path.exists("plots"):
    os.makedirs("plots")

def plot_confusion_matrix(conf_matrix, model_name):
    """Generates and saves a clearly labeled confusion matrix heatmap."""
    plt.figure(figsize=(8, 6))
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix: {model_name}')
    plt.colorbar(label='Number of Occurrences')
    
    classes = np.arange(10)
    plt.xticks(classes, classes)
    plt.yticks(classes, classes)
    
    plt.xlabel('Predicted Digit')
    plt.ylabel('True Digit')


    thresh = conf_matrix.max() / 2.
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            plt.text(j, i, int(conf_matrix[i, j]),
                     ha="center", va="center",
                     color="white" if conf_matrix[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(f'plots/conf_matrix_{model_name.replace(" ", "_")}.png')
    plt.close()


def plot_overall_accuracy(model_names, accuracies):
    """Bar chart comparing overall test accuracy."""
    plt.figure(figsize=(7, 5))
    bars = plt.bar(model_names, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'])
    
    plt.title('Overall Test Accuracy on Speaker 6')
    plt.xlabel('Model Architecture')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.05) 

   
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.4f}', ha='center')

    plt.tight_layout()
    plt.savefig('plots/overall_accuracy.png')
    plt.close()


def plot_per_digit_f1(metrics_dicts, model_names):
    """Grouped bar chart for per-digit F1-Scores across all models."""
    plt.figure(figsize=(12, 6))
    
    digits = np.arange(10)
    bar_width = 0.25
    
  
    r1 = np.arange(len(digits))
    r2 = [x + bar_width for x in r1]
    r3 = [x + bar_width for x in r2]
    positions = [r1, r2, r3]
    colors = ['#3498db', '#2ecc71', '#e74c3c']

    for i, model_name in enumerate(model_names):
        f1_scores = [metrics_dicts[i][d]['f1'] for d in digits]
        plt.bar(positions[i], f1_scores, color=colors[i], width=bar_width, edgecolor='white', label=model_name)

    plt.title('Per-Digit F1-Score Comparison')
    plt.xlabel('Spoken Digit')
    plt.ylabel('F1-Score')
    plt.xticks([r + bar_width for r in range(len(digits))], digits)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('plots/per_digit_f1.png')
    plt.close()


def plot_em_convergence(ll_history, digit, model_name):
    """Plots the log-likelihood history to show EM convergence."""
    if not ll_history:
        return
        
    plt.figure(figsize=(7, 4))
    iterations = np.arange(1, len(ll_history) + 1)
    plt.plot(iterations, ll_history, marker='o', linestyle='-', color='purple')
    
    plt.title(f'EM Convergence ({model_name} - Digit {digit})')
    plt.xlabel('EM Iteration')
    plt.ylabel('Total Log-Likelihood')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f'plots/convergence_{model_name.replace(" ", "_")}_digit_{digit}.png')
    plt.close()