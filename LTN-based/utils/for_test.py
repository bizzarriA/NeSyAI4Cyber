import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

import numpy as np

def test_net(model, x, y_true, name, verbose=1, activacion=False, matrix=True):
    if activacion:
        y_probs = tf.keras.activations.softmax(model(x, training=False))
    else:
        y_probs = model(x, training=False)
    y_pred = []
    for p in y_probs:
        y_pred.append(np.argmax(p))
    n = len(np.unique(y_true))
    accuracy = accuracy_score(y_pred, y_true)
    loss = np.mean(tf.losses.sparse_categorical_crossentropy(y_true, y_probs))
    y_true_bin = [0 if y == 0 else 1 for y in y_true]
    y_pred_bin = [0 if y == 0 else 1 for y in y_pred]
    accuracy_bin = accuracy_score(y_pred_bin, y_true_bin)
    if verbose > 0:
        print(f"Loss {name} classification: {loss}", flush=True)
        print(f"Acc {name} {n} classes: {accuracy}", flush=True)
        print(f"Acc {name} {n} class binary: {accuracy_bin}", flush=True)
    if matrix:
        cm = confusion_matrix(y_true_bin, y_pred_bin)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.savefig(f"{img_dir}/{name}_CM_{n}.png")
    return (accuracy, accuracy_bin, loss)


def plot_metrics(val, train, img_dir, name_metrics='acc', name_net='LTN'):
    plt.plot(val)
    plt.plot(train)
    plt.title(f'model {name_metrics}')
    plt.ylabel(f'{name_metrics}')
    plt.xlabel('epoch')
    plt.legend([f'Val {name_metrics}', f'Train {name_metrics}'], loc='upper left')
    plt.savefig(f"{img_dir}/{name_net}_{name_metrics}.png")
    plt.show()