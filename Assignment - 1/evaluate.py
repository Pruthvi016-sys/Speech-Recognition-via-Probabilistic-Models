import numpy as np

def accuracy(y_true, y_pred) :
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true, y_pred, n_classes = 10) :
    
    # C[i, j] = number of samples with true label i predicted as j.
    
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)
    conf_matrix  = np.zeros((n_classes, n_classes), dtype=int)

    for true, pred in zip(y_true, y_pred):
        conf_matrix[true, pred] += 1

    return conf_matrix


def per_digit_metrics(y_true, y_pred, n_classes = 10) :

    conf_matrix = confusion_matrix(y_true, y_pred, n_classes)
    metrics = {}

    for d in range(n_classes):
        true_pos = conf_matrix[d, d]
        false_pos = conf_matrix[:, d].sum() - true_pos
        false_neg = conf_matrix[d, :].sum() - true_pos

        precision = true_pos / (true_pos + false_pos + 1e-10)
        recall    = true_pos / (true_pos + false_neg + 1e-10)
        f1        = 2 * precision * recall / (precision + recall + 1e-10)

        metrics[d] = {
            "precision": round(float(precision), 4),
            "recall"   : round(float(recall),    4),
            "f1"       : round(float(f1),         4),
        }

    return metrics

