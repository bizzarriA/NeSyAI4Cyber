import torch
import pandas as pd
import numpy as np

from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay, confusion_matrix, \
    roc_curve, auc, classification_report
from scipy.optimize import linear_sum_assignment
from sklearn.tree import _tree

import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams.update({'font.size': 16})

from scipy.optimize import linear_sum_assignment

def map_clusters_to_labels(true_labels, predicted_clusters):
    # true_labels_tensor = torch.from_numpy(np.array(true_labels))  # Converti in array NumPy prima di creare il tensore
    # predicted_clusters_tensor = torch.from_numpy(np.array(predicted_clusters))  # Converti in array NumPy prima di creare il tensore

    unique_true_labels = np.unique(true_labels)
    unique_predicted_clusters = np.unique(true_labels)

    cost_matrix = confusion_matrix(true_labels, predicted_clusters)
    row_ind, col_ind = linear_sum_assignment(cost_matrix, maximize=True)
    print(unique_predicted_clusters, unique_true_labels)
    mapping = {unique_predicted_clusters[j]: unique_true_labels[i] for i, j in zip(row_ind, col_ind)}

    # Mappa i cluster predetti alle vere etichette
    mapped_labels = np.vectorize(mapping.get)(predicted_clusters)
    print(mapping)
    return mapped_labels



def eval_DEC(name, OOD_ds, out_dir, test_ds=None, far_OOD=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"{name} test OOD ad ID")
    print()
    print('*' * 50)
    print('load the best DEC ...')
    dec = torch.load(f'{out_dir}/DEC.pt', device)
    print('Evaluate ...')
    print('*' * 50)
    feature_tmp, y_tmp, ood_tmp, pred_tmp = [], [], [], []
    dec.eval()
    feature, y, ood_id, pred = [], [], [], []
    with torch.no_grad():
        for batch in OOD_ds:
            data, label = batch
            data = data.to(device)
            x = dec.encoder(data)
            feature.append(x)
            ood_id.append(torch.full(label.shape, 1))
            y.append(label)
        feature, y, ood_id = torch.cat(feature).to(device), torch.cat(y), torch.cat(ood_id)
        pred = dec.cluster(feature).max(1)[1].cpu().numpy()
        if test_ds is not None:
            for batch in test_ds:
                data, label = batch
                data = data.to(device)
                x = dec.encoder(data)
                feature_tmp.append(x)
                ood_tmp.append(torch.full(label.shape, 0))
                y_tmp.append(label)
            feature_tmp, y_tmp, ood_tmp = torch.cat(feature_tmp).to(device), torch.cat(y_tmp), torch.cat(ood_tmp)
            pred_tmp = dec.cluster(feature_tmp).max(1)[1].cpu().numpy()
            pred_tmp = map_clusters_to_labels(y_tmp, pred_tmp)
            pred = np.concatenate([pred_tmp, pred], axis=0)
            y = np.concatenate([y_tmp, y], axis=0)
            ood_id = np.concatenate([ood_tmp, ood_id], axis=0)
            feature = np.concatenate([feature_tmp, feature])
            pred = map_clusters_to_labels(y, pred)
        if far_OOD is not None:
            feature_tmp, y_tmp, ood_tmp, pred_tmp = [], [], [], []
            for batch in far_OOD:
                data, label = batch
                data = data.to(device)
                x = dec.encoder(data)
                feature_tmp.append(x)
                ood_tmp.append(torch.full(label.shape, 1))
                y_tmp.append(label)
            feature_tmp, y_tmp, ood_tmp = torch.cat(feature_tmp).to(device), torch.cat(y_tmp), torch.cat(ood_tmp)
            pred_tmp = dec.cluster(feature_tmp).max(1)[1].cpu().numpy()
            print('save csv ...')
            feature_names = [f"f_{i}" for i in range(feature.shape[1])]
            df_far = pd.DataFrame(feature_tmp, columns=feature_names)
            df_far['real_label'] = y_tmp
            df_far['pred'] = pred_tmp
            df_far['OOD'] = ood_tmp

            df_far.to_csv(out_dir + '/result_DEC_far_OOD.csv', index=False)

        print('save csv ...')
        feature_names = [f"f_{i}" for i in range(feature.shape[1])]
        df = pd.DataFrame(feature, columns=feature_names)
        df['real_label'] = y
        df['pred'] = pred
        df['OOD'] = ood_id

        df.to_csv(out_dir + f'/{name}_result_test.csv', index=False)


def show_DT_result(model, X_test, y_test, name):
    ood_predictions = model.estimators_[1].predict(X_test)
    ood_real = y_test['OOD']
    print("Accuracy detection OOD vs ID: ", accuracy_score(ood_real, ood_predictions))
    print("F1-score detection OOD vs ID: ", f1_score(ood_real, ood_predictions))
    cm = confusion_matrix(ood_real, ood_predictions)
    # cm = cm / cm.sum()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.savefig(f"{name}_OOD_ID.png")
    not_classify_list = ['MNIST', 'faschion', 'cifar10', 'roman']
    cyber = all(substring not in name for substring in not_classify_list)
    if cyber:
        ood_indices = np.where(ood_predictions == 1)[0]
        id_indices = np.where(ood_predictions == 0)[0]

        y_pred = model.estimators_[0].predict(X_test)
        y_real = y_test['real_label']
        accuracy_all = accuracy_score(y_real, y_pred)
        print(f'Accuracy on all examples: {accuracy_all}')
        if max(y_real) == 1:
            f1_all = f1_score(y_real, y_pred)
            print(f'F1-score on all examples: {f1_all}')
        cm = confusion_matrix(y_real, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.savefig(f"{name}_all.png")

        df_ood = X_test.iloc[ood_indices]
        if len(df_ood) > 0:
            y_real_ood = y_test.iloc[ood_indices].real_label
            y_pred_ood = model.estimators_[0].predict(df_ood)
            accuracy_ood = accuracy_score(y_real_ood, y_pred_ood)
            print(f'Accuracy on OOD examples: {accuracy_ood}')
            if max(y_real) == 1:
                f1_ood = f1_score(y_real_ood, y_pred_ood)
                print(f'F1-score on OOD examples: {f1_ood}')
            cm = confusion_matrix(y_real_ood, y_pred_ood)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot()
            plt.savefig(f"{name}_OOD.png")
        df_id = X_test.iloc[id_indices]
        if len(df_id) > 0:
            y_real_id = y_test.iloc[id_indices].real_label
            y_pred_id = model.estimators_[0].predict(df_id)
            accuracy_id = accuracy_score(y_real_id, y_pred_id)
            print(f'Accuracy on ID examples: {accuracy_id}')
            if max(y_real) == 1:
                f1_id = f1_score(y_real_id, y_pred_id)
                print(f'F1-score on ID examples: {f1_id}')
            cm = confusion_matrix(y_real_id, y_pred_id)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot()
            plt.savefig(f"{name}_ID.png")
    else:
        y_real = y_test['real_label']
        id_indices = np.where(ood_predictions == 0)[0]
        df_id = X_test[id_indices]
        if len(df_id) > 0:
            y_real_id = y_real[id_indices]
            y_pred_id = y_test[id_indices].pred
            accuracy_id = accuracy_score(y_real_id, y_pred_id)
            print(f'Accuracy on ID classified examples: {accuracy_id}')
            if max(y_real) == 1:
                f1_id = f1_score(y_real_id, y_pred_id)
                print(f'F1-score on ID classified examples: {f1_id}')
            cm = confusion_matrix(y_real_id, y_pred_id)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot()
            plt.savefig(f"{name}_ID_classified.png")
        id_indices = np.where(y_test['OOD'] == 0)[0]
        df_id = X_test[id_indices]
        if len(df_id) > 0:
            y_real_id = y_test[id_indices].real_label
            y_pred_id = y_test[id_indices].pred
            accuracy_id = accuracy_score(y_real_id, y_pred_id)
            print(f'Accuracy on ID real examples: {accuracy_id}')
            if max(y_real) == 1:
                f1_id = f1_score(y_real_id, y_pred_id)
                print(f'F1-score on ID real examples: {f1_id}')
            cm = confusion_matrix(y_real_id, y_pred_id)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot()
            plt.savefig(f"{name}_ID_real.png")


def show_KNN_result(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_real = y_test['OOD']
    print("Accuracy detection OOD vs ID: ", accuracy_score(y_real, y_pred))
    print("F1-score detection OOD vs ID: ", f1_score(y_real, y_pred))
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_real, y_pred)
    classification_report_str = classification_report(y_real, y_pred)

    # Print the results
    print("Accuracy:", accuracy)
    print("\nConfusion Matrix:\n", conf_matrix)
    print("\nClassification Report:\n", classification_report_str)
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    disp.plot()

    plt.savefig(f"{name}_KNN.png")

    y_probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_probabilities)

    # Calculate AUROC
    roc_auc = auc(fpr, tpr)
    # Alternatively, you can use roc_auc_score directly
    # roc_auc = roc_auc_score(y_test, y_probabilities)

    # Plot ROC curve
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = {:.2f})'.format(roc_auc))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.savefig(f"{name}_AUROC_KNN.png")

    # Print AUROC score
    print("AUROC:", roc_auc)


def get_rule(tree, feature_names, class_names, n_sample=1000):
    tree_ = tree  # .tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    paths = []
    path = []

    def recurse(node, path, paths):

        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            p1, p2 = list(path), list(path)
            p1 += [f"({name} <= {np.round(threshold, 3)})"]
            recurse(tree_.children_left[node], p1, paths)
            p2 += [f"({name} > {np.round(threshold, 3)})"]
            recurse(tree_.children_right[node], p2, paths)
        else:
            path += [(tree_.value[node], tree_.n_node_samples[node])]
            paths += [path]

    recurse(0, path, paths)

    # sort by samples count
    samples_count = [p[-1][1] for p in paths]
    ii = list(np.argsort(samples_count))
    paths = [paths[i] for i in reversed(ii)]

    rules = []
    for path in paths:
        if path[-1][1] > n_sample:
            rule = "if "
            for p in path[:-1]:
                if rule != "if ":
                    rule += " and "
                rule += str(p)
            rule += " then "
            if class_names is None:
                rule += "response: " + str(np.round(path[-1][0][0][0], 3))
            else:
                classes = path[-1][0][0]
                l = np.argmax(classes)
                rule += f"class: {class_names[l]} (proba: {np.round(100.0 * classes[l] / np.sum(classes), 2)}%)"
            rule += f" | based on {path[-1][1]:,} samples"
            rules += [rule]

    print("*" * 50)
    print(f"RULE for {class_names}:\n")
    for r in rules:
        print(r)
    print("*" * 50)

    return rules