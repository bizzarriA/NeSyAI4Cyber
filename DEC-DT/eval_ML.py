import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score, f1_score, ConfusionMatrixDisplay

import matplotlib.pyplot as plt
import pandas as pd

def find_optimal_threshold(y_test, y_probabilities):
    thresholds = np.arange(0.1, 1.0, 0.1)
    best_f1_score = 0
    best_accuracy = 0
    optimal_threshold = 0

    for threshold in thresholds:
        preds = [0 if prob < threshold else 1 for prob in y_probabilities]

        f1 = f1_score(y_test, preds)
        accuracy = accuracy_score(y_test, preds)

        if f1 > best_f1_score:
            best_f1_score = f1
            best_accuracy = accuracy
            optimal_threshold = threshold

    return optimal_threshold  # , best_f1_score, best_accuracy


def evalXG(bst, X_test, y_test, y_real, index=None, name="attack_estimators_depth"):
    y_probabilities = bst.predict_proba(X_test)[:, 1]
    if index is not None:
        y_probabilities = y_probabilities[index]
        y_test = y_test.iloc[index]
    if name == 'UNSW':
        y_probabilities = np.concatenate([y_probabilities, np.random.rand(100)])
    feature_names = [f"f_{i}" for i in range(X_test.shape[1])]
    threshold = find_optimal_threshold(y_test, y_probabilities)
    preds = [0 if prob < threshold else 1 for prob in y_probabilities]
    df = pd.DataFrame(X_test, columns=feature_names)
    df['prob_XGB'] = y_probabilities
    df['OOD'] = np.array(y_test)
    df['real_label'] = np.array(y_real)
    df['pred_XGB'] = preds
    df.to_csv(f"{name}_XGBoost_output.csv")
    print(f"\tthreshold:{threshold}")
    acc = accuracy_score(y_test, preds)
    print(f"\tacc: {acc}")
    f1 = f1_score(y_test, preds)
    print(f"\tf1-score: {f1}")
    n_class = len(np.unique(y_test))
    if n_class > 1:
        auroc = roc_auc_score(y_test, y_probabilities)
        print(f"\tAUROC: {roc_auc_score(y_test, y_probabilities)}")
    else:
        auroc = None
    cm = confusion_matrix(y_test, preds)
    print(f"\tconfusion matrix: \n{cm}")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.savefig(f"{name}_OOD.png")
    #
    # TNR, TPR = true_negative_rate(y_probabilities, y_test)
    #
    # print(f"True Negative Rate (TNR) @ 95% TPR: {TNR} (@{TPR})")

    return auroc


def true_negative_rate(probs, labels, specificity=0.95):
    specificity_val = 0.0

    # Adattamento del threshold per ottenere il 95% di specificità
    threshold = 0.3
    while specificity_val < specificity and threshold > 0:
        preds = [0 if prob < threshold else 1 for prob in probs]
        tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
        specificity_val = tp / (tp + fn) if (tp + fn) != 0 else 0.0
        threshold -= 0.001
    print(threshold + 0.001)
    # Calcolo di TNR
    TNR = tn / (tn + fp) if (tn + fp) != 0 else 0.0
    return TNR, specificity_val


def eval_LoOP(y_test, y_probabilities, threshold=0.5, name='test'):
    preds = [0 if prob < threshold else 1 for prob in y_probabilities]
    print(f"\tthreshold:{threshold}")
    print(f"\tacc: {accuracy_score(y_test, preds)}")
    print(f"\tf1-score: {f1_score(y_test, preds)}")
    n_class = len(np.unique(y_test))
    if n_class == 2:
        print(f"\tAUROC: {roc_auc_score(y_test, y_probabilities)}")
    cm = confusion_matrix(y_test, preds)
    print(f"\tconfusion matrix: \n{cm}")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.savefig(f"{name}_OOD.png")
    return preds
