from sklearn.metrics import f1_score, ConfusionMatrixDisplay, accuracy_score, confusion_matrix
import pandas as pd
import tensorflow as tf
import numpy as np

import matplotlib.pyplot as plt
from tabulate import tabulate
import math


class tfUQ():
    def __init__(self, data, label_dictionary, classification, predictions, benign_value):  # ,data=pd.DataFrame()):
        self.data = data
        self.label_dict = label_dictionary
        self.y_pred = predictions
        self.pred_label = self.pred_to_labels()
        self.check = pd.DataFrame(classification, columns=['classification_cat'])
        self.check.reset_index = range(len(self.check))
        # self.check['classification_cat'] = classification
        self.check['prediction'] = self.pred_label
        self.benign_value = benign_value
        self.certainty_scores = self.get_certainty_scores()
        self.min_certainty_scores = self.min_certainty_score()

    def get_scores(self):
        """ Collapses all non-safe values to a single category .Then find the following values
        :condition positive (P): the number of real 'positive' cases
        :condition negative (N): the number real 'negative'/benign/safe cases in the data
        :misclassified positive (MP): the number of real, but incorrectly classified positive cases in data
        :true positive (TP): a test result that correctly indicates the presence of a condition
        :true negative (TN): a test result that correctly indicates the absence of a condition
        :false positive (FP): a test result which wrongly indicates that a particular condition is present
        :false negative (FN): a test result which wrongly indicates that a particular condition is absent
        :sensitivity (TPR): TP/P
        :specificity (TNR): TN/N
        :precision (PPV): TP/(TP+FP)
        :negative predictive value (NPV): TN/(TN+FN)
        :miss rate (FNR): FN/P
        :fall-out (FPR): FP/N
        :false discovery rate (FDR): 1-PPV
        :false omission rate (FOR): 1-NPV
        :Positive Likelihood ratio (LR+): TPR/FPR
        :negative likelihood ratio (LR-): FNR/TNR
        :prevalence threshhold (PT): sqrt(FPR)/(sqrt(TPR)+sqrt(FPR))
        :threat score (TS): TP/(TP+FN+FP)
        :prevalence: P/(P+N)
        :accuracy (ACC): (TP+TN)/(P+N)
        :balance accuracy (BA): (TPR+TNR)/2
        :F1 score: 2TP/(2TP+FP+FN)
        :phi coefficient (MCC): (TPxTN - FPxFN)/sqrt((TP+FP)(TP+TN)(TN+FP)(TN+FN))
        :Fowlkes-Mallows Index (FM): sqrt(PPVxTPR)
        :informedness (BM): TPR+TNR-1
        :markedness (MK): PPV+NPV-1
        :diagnostic odds ratio(DOR): LR+/LR-
        """
        thesaurus = dict()
        scores = dict()
        thesaurus.__setitem__("condition Positive", "P")
        thesaurus.__setitem__("condition Negative", "N")
        thesaurus.__setitem__("true Postive", "TP")
        thesaurus.__setitem__("true Negative", "TN")
        thesaurus.__setitem__("misclassified Positive", "MP")
        thesaurus.__setitem__("false Positive", "FP")
        thesaurus.__setitem__("false Negative", "FN")
        thesaurus.__setitem__("sensitivity/true Positive rate", "TPR")
        thesaurus.__setitem__("specificity/true Negative rate", "TNR")
        thesaurus.__setitem__("misclassified Positive rate", "MPR")
        thesaurus.__setitem__("precision", "PPV")
        thesaurus.__setitem__("negative predictive value", "NPV")
        thesaurus.__setitem__("miss rate", "FNR")
        thesaurus.__setitem__("fall out", "FPR")
        thesaurus.__setitem__("false discovery rate", "FDR")
        thesaurus.__setitem__("false omission rate", "FOR")
        thesaurus.__setitem__("Error Rate", "ER")
        thesaurus.__setitem__("Catastrophic Error Ratio", "CER")
        thesaurus.__setitem__("Positive likelihood ratio", "LR+")
        thesaurus.__setitem__("Negative likelihood ratio", "LR-")
        thesaurus.__setitem__("Threat Score", "TS")
        thesaurus.__setitem__("Prevalence", "Prevalence")
        thesaurus.__setitem__("Binary Accuracy", "ACC")
        thesaurus.__setitem__("Balanced Accuracy", "BA")
        thesaurus.__setitem__("F1 Score", "F1")
        thesaurus.__setitem__("Matthews Correlation Coefficient", "MCC")
        thesaurus.__setitem__("Fowlkes-Mallows Index", "FM")
        thesaurus.__setitem__("Informedness", "BM")
        thesaurus.__setitem__("Markedness", "MK")
        thesaurus.__setitem__("Diagnostic Odds Ratio", "DOR")
        scores.__setitem__("P", len(self.check.loc[self.check.classification_cat != self.benign_value]))
        scores.__setitem__("N", len(self.check.loc[self.check.classification_cat == self.benign_value]))
        scores.__setitem__("MP", len(self.check.loc[(self.check.classification_cat != self.benign_value) & (
                    self.check.prediction != self.check.classification_cat)]))
        scores.__setitem__("TP", len(self.check.loc[(self.check.classification_cat != self.benign_value) & (
                    self.check.prediction != self.benign_value)]))
        scores.__setitem__("TN", len(self.check.loc[(self.check.classification_cat == self.benign_value) & (
                    self.check.prediction == self.benign_value)]))
        scores.__setitem__("FP", len(self.check.loc[(self.check.classification_cat == self.benign_value) & (
                    self.check.prediction != self.benign_value)]))
        scores.__setitem__("FN", len(self.check.loc[(self.check.classification_cat != self.benign_value) & (
                    self.check.prediction == self.benign_value)]))
        scores.__setitem__("TPR", scores['TP'] / scores['P'] if (scores['P']) > 0 else '')
        scores.__setitem__("TNR", scores['TN'] / scores['N'] if (scores['N']) > 0 else '')
        scores.__setitem__("ER", (scores['MP'] + scores['FP'] + scores['FN']) / (scores['P'] + scores['N']) if (scores[
                                                                                                                    'P'] +
                                                                                                                scores[
                                                                                                                    'N']) > 0 else '')
        scores.__setitem__("MPR", scores['MP'] / scores['P'] if (scores['P']) > 0 else '')
        scores.__setitem__("PPV",
                           scores['TP'] / (scores['TP'] + scores['FP']) if (scores['TP'] + scores['FP']) > 0 else '')
        scores.__setitem__("NPV",
                           scores['TN'] / (scores['TN'] + scores['FN']) if (scores['TN'] + scores['FN']) > 0 else '')
        scores.__setitem__("FNR", scores['FP'] / scores['P'] if (scores['P']) > 0 else '')
        scores.__setitem__("FPR", scores['FP'] / scores['N'] if (scores['N']) > 0 else '')
        scores.__setitem__("FDR",
                           scores['FP'] / (scores['FP'] + scores['TP']) if (scores['TP'] + scores['FP']) > 0 else '')
        scores.__setitem__("FOR",
                           scores['FN'] / (scores['FN'] + scores['TN']) if (scores['TN'] + scores['FN']) > 0 else '')
        scores.__setitem__("CER",
                           scores['FP'] / (scores['MP'] + scores['FN']) if (scores['MP'] + scores['FN']) > 0 else '')
        scores.__setitem__("LR+", scores['TPR'] / scores['FPR'] if scores['FPR'] != '' and scores['FPR'] > 0.0 else '')
        scores.__setitem__("LR-", scores['FNR'] / scores['TNR'] if scores['TNR'] != '' and scores['TNR'] > 0.0 else '')
        scores.__setitem__("PT",
                           math.sqrt(scores['FPR']) / (math.sqrt(scores['TPR']) + math.sqrt(scores['FPR'])) if scores[
                                                                                                                   'FPR'] != '' and
                                                                                                               scores[
                                                                                                                   'TPR'] != '' else '')
        scores.__setitem__("TS", scores['TP'] / (scores['TP'] + scores['FN'] + scores['FP']) if (scores['TP'] + scores[
            'FN'] + scores['FP']) > 0.0 else '')
        scores.__setitem__("Prevalence", scores['P'] / (scores['P'] + scores['N']))
        scores.__setitem__("ACC", (scores['TP'] + scores['TN']) / (scores['P'] + scores['N']))
        scores.__setitem__("BA",
                           (scores['TPR'] + scores['TNR']) / 2 if scores['TPR'] != '' and scores['TNR'] != '' else '')
        scores.__setitem__("F1", (2 * scores['TP']) / (2 * scores['TP'] + scores['FP'] + scores['FN']) if (2 * scores[
            'TP'] + scores['FP'] + scores['FN']) > 0.0 else '')
        scores.__setitem__("MCC", (scores['TP'] * scores['TN'] - scores['FP'] * scores['FN']) / (math.sqrt(
            (scores['TP'] + scores['FP']) * (scores['TP'] + scores['FN']) * (scores['TN'] + scores['FP']) * (
                        scores['TN'] + scores['FN']))) if (math.sqrt(
            (scores['TP'] + scores['FP']) * (scores['TP'] + scores['FN']) * (scores['TN'] + scores['FP']) * (
                        scores['TN'] + scores['FN']))) > 0.0 else '')
        scores.__setitem__("FM", math.sqrt(scores['PPV'] * scores['TPR']) if scores['PPV'] != '' and scores[
            'TPR'] != '' else '')
        scores.__setitem__("BM",
                           scores['TPR'] + scores['TNR'] - 1 if scores['TPR'] != '' and scores['TNR'] != '' else '')
        scores.__setitem__("MK",
                           scores['PPV'] + scores['NPV'] - 1 if scores['PPV'] != '' and scores['NPV'] != '' else '')
        scores.__setitem__("DOR", scores['LR+'] / scores['LR-'] if scores['LR+'] != '' and scores['LR-'] != '' else '')
        return thesaurus, scores

    def pred_to_labels(self):
        labeled_pred = np.empty(len(self.y_pred), dtype=int)
        for i in range(len(self.y_pred)):
            index = np.argmax(self.y_pred[i])
            labeled_pred[i] = index
        return np.array(labeled_pred)

    def get_certainty_scores(self):
        cert_scores = np.empty(shape=self.y_pred.shape)
        for i in range(self.y_pred.shape[0]):
            for j in range(self.y_pred.shape[1]):
                cert_scores[i][j] = self.y_pred[i, self.pred_label[i]] - self.y_pred[i][j]
                if np.isnan(cert_scores[i][j]):
                    cert_scores[i][j] = 0
                if j == self.pred_label[i]:
                    cert_scores[i][j] = 1
        return cert_scores

    def min_certainty_score(self):
        min_scores = np.empty(shape=self.certainty_scores.shape[0])
        for i in range(self.certainty_scores.shape[0]):
            index = np.min(self.certainty_scores[i])
            min_scores[i] = index
        return min_scores

    def accuracy_scores(self):
        """ Produces the confusion matrix values, AUROC, AUPR, and F-Stats1 scores against the benign values and the (multiple) hostile categories"""
        # First, extract the number of different categories
        # Then compute Sensitivity/TruePositiveRate, Specficity/TrueNegativeRate, precision/PositivePredictiveValue, NegativePredictiveValue,FalseNegativeRate
        # Fall-out, FalseDiscoveryRate, FalseOmissionRate
        thes, scores = self.get_scores()
        for key in thes:
            print(f'{key}: {scores[thes[key]]}')

    def make_classification_matrix(self):
        """ Produces a data frame  whose rows correspond to the true category and whose columns correspond to the predicted category
        Correct values are listed along the diagonal. The output is raw predictions"""
        index_names_num = self.check.classification_cat.unique()
        index_names = [self.label_dict[x] for x in index_names_num]
        column_names_num = self.check.prediction.unique()
        column_names = [self.label_dict[x] for x in column_names_num]
        mat = []
        for i in index_names_num:
            inn = []
            for j in column_names_num:
                inn.append(len(self.check.loc[(self.check.classification_cat == i) & (self.check.prediction == j)]))
            mat.append(inn)
        return pd.DataFrame(mat, index=index_names, columns=column_names)

    def make_doubt_matrix(self):
        """ Produces matrix of average doubt within grouping by (Actual category,predicted category)"""
        # names = [self.label_dict[n] for n in self.label_dict.keys()]
        # colnames =['C: '+self.label_dict[n][0] if n in self.label_dict.keys() else str(n) for n in range(self.certainty_scores.shape[1])]
        # t= pd.DataFrame(self.certainty_scores,columns= colnames)
        index_names_num = self.check.classification_cat.unique()
        index_names = [self.label_dict[x] for x in index_names_num]
        column_names_num = [x for x in self.label_dict.keys()]  # self.check.prediction.unique()
        column_names = [self.label_dict[x] for x in column_names_num]
        cdf = pd.DataFrame(self.min_certainty_scores, columns=['certainty_score'])  # column_names)
        cdf.index = range(len(cdf))
        mat = []
        d = self.check
        d.index = range(len(d))
        d['certainty_score'] = cdf.certainty_score
        # for name in column_names:
        #    d[name]=cdf[name]
        mat = []
        for i in index_names_num:
            inn = []
            for j in column_names_num:
                # get corresponding statistics for mean and sd of
                df = d.loc[(d.classification_cat == i) & (d.prediction == j)]
                m, s = '', ''
                if (len(df) > 0):
                    m = df.certainty_score.mean()  # column_names[j]].mean()
                    s = df.certainty_score.std()  # column_names[j]].std()
                output = (m, s)
                inn.append(output)
            mat.append(inn)
        return pd.DataFrame(mat, index=index_names, columns=column_names)

    def classification_matrix(self):
        df = self.make_classification_matrix()
        print('Actual \ Predicted')
        print(tabulate(df, showindex=True, headers=df.columns, tablefmt="latex"))

    def internal_performance(self):
        df = self.make_classification_matrix()
        internals = dict()
        for i in range(len(df.index)):
            internals.__setitem__(df.index[i], [df.sum(axis=1)[:][i],
                                                df[df.index[i]][df.index[i]] / df.sum(axis=1)[df.index[i]] if df.index[
                                                                                                                  i] in df.columns else 0,
                                                1 - df[df.index[i]][df.index[i]] / df.sum(axis=1)[df.index[i]] if
                                                df.index[i] in df.columns else 1])
        df = pd.DataFrame.from_dict(internals, orient='index', columns=['Total In Sample',
                                                                        'True Positive Rate',
                                                                        'False Negative Rate'])
        print(tabulate(df, showindex=True, headers=df.columns))

    def pooled_doubt(self):
        """ Prints table of average doubt within grouping by (actual category,predicted category).
        """
        df = self.make_doubt_matrix()
        print('Actual\Predicted (mean,sd) of Doubt')
        print(tabulate(df, showindex=True, headers=df.columns, tablefmt="latex"))

    def experimental_doubt_matrix(self, experimental_y_value, experimental_predicted_value, experimental_predictions,
                                  label_dictionary):
        """This function should return a dataframe whose indices are the unique labels of the omitted data and whose columns are the remaining labels, and whose
        cells are the point-statistics of the certainty score. I.e. it is a matrix of the average certainty score and the standard deviation of the certainty score by
        (actual label, predicted label).

        This function takes the experimental_y_value , i.e. the true label of the omitted data,
        experimental_predictions, i.e. the models predicted label, and the label dictionary for our original dataset"""
        ex_labels = experimental_y_value.unique()

        ex_cindex, ex_columns = [], []
        check = pd.DataFrame(experimental_y_value, columns=["Category"])
        check["Predicted Category"] = experimental_predicted_value

        check.index = range(len(check))

        for i in label_dictionary.keys():
            if label_dictionary[i] not in ex_labels:
                ex_cindex.append(i)
                ex_columns.append(label_dictionary[i])

        def pred_to_labels(experimental_predictions):
            labeled_pred = np.empty(len(experimental_predictions), dtype=int)
            for i in range(len(experimental_predictions)):
                index = np.argmax(experimental_predictions[i])
                labeled_pred[i] = index
            return np.array(labeled_pred)

        labeled_pred = pred_to_labels(experimental_predictions)

        def get_certainty_scores(experimental_predictions):
            pred_label = pred_to_labels(experimental_predictions)
            cert_scores = np.empty(shape=experimental_predictions.shape)
            min_cert_scores = np.empty(shape=experimental_predictions.shape[0])
            for i in range(experimental_predictions.shape[0]):
                for j in range(experimental_predictions.shape[1]):
                    cert_scores[i][j] = experimental_predictions[i, pred_label[i]] - experimental_predictions[i][j]
                    if np.isnan(cert_scores[i][j]):
                        cert_scores[i][j] = 0
                    if j == labeled_pred[i]:
                        cert_scores[i][j] = 1
                min_cert_scores[i] = np.min(cert_scores[i])
            return cert_scores, min_cert_scores

        cert_scores, min_cert_scores = get_certainty_scores(experimental_predictions)

        cert_columns = [f'C:{name}' for name in ex_columns]
        cdf = pd.DataFrame(cert_scores, columns=cert_columns)
        mcdf = pd.DataFrame(min_cert_scores, columns=['certainty_score'])

        check['certainty_score'] = mcdf.certainty_score

        mat = []
        # for name in ex_columns:
        # check[f'C:{name}']=cdf[f'C:{name}']

        for i in ex_labels:
            inn = []
            for j in range(len(ex_cindex)):
                df = check.loc[(check.Category == i) & (check['Predicted Category'] == ex_cindex[j])]
                m, s = '', ''
                if len(df) > 0:
                    m = df.certainty_score.mean()  # df[cert_columns[j]].mean()
                    s = df.certainty_score.std()  # df[cert_columns[j]].std()
                output = (m, s)
                inn.append(output)
            mat.append(inn)
        ex_labels = [label_dictionary[x] for x in ex_labels]
        return pd.DataFrame(mat, index=ex_labels, columns=ex_columns)


def calculate_bin_metrics(name, probs, y_true, matrix=True):
    y_pred = [np.argmax(p) for p in probs]
    y_true_bin = [0 if y == 0 else 1 for y in y_true]
    y_pred_bin = [0 if y == 0 else 1 for y in y_pred]
    accuracy_bin = accuracy_score(y_pred_bin, y_true_bin)
    f1 = f1_score(y_true_bin, y_pred_bin)
    print(f"\t\tAccuracy: {accuracy_bin}\n\t\tF1-socre: {f1}")
    n = len(np.unique(y_true))
    if matrix:
        plt.rcParams.update({'font.size': 24, 'figure.figsize': (9,8)})
        cm = confusion_matrix(y_true_bin, y_pred_bin)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.savefig(f"img/{name}_CM_{n}.png")

def pred_to_labels(y_pred):
    labeled_pred = np.empty(len(y_pred), dtype=int)
    for i in range(len(y_pred)):
        index = np.argmax(y_pred[i])
        labeled_pred[i] = index
    return np.array(labeled_pred)


# name = '../model/FT_NN_11-14-2023_17-31/'
# names = os.listdir('../model')
names = ['FTexpBasic-bin-LTN_LTN', 'FTexpBasic-multi-LTN_LTN', '50_epoche_LTN_exp2', '50_epoche_NN_exp3']
df_test = pd.read_csv("../dataset/payload_test_resampled.csv").sample(frac=1)
df_c = pd.read_csv("../dataset/zero_day_dataset.csv").sample(frac=1)
classes = ['normal', 'backdoor', 'dos', 'exploits', 'fuzzers', 'generic',
           'analysis', 'reconnaissance', 'shellcode', 'worms']
label_dictionary = {0: 'normal', 1: 'backdoor', 2: 'dos', 3: 'exploits', 4: 'fuzzers', 5: 'generic',
                    6: 'analysis', 7: 'reconnaissance', 8: 'shellcode', 9: 'worms'}

fc_x_test = df_test.iloc[:, :-1].values.astype('float32')
fc_y_test = df_test.iloc[:, -1].values.astype('float32')
X_c = df_c.iloc[:, 1:-1].values.astype('float32')
Y_c = df_c.iloc[:, -1].values.astype('float32')
x_test = np.concatenate((fc_x_test, X_c), axis=0)
y_test = np.concatenate((fc_y_test, Y_c), axis=0)

fc_x_test = np.expand_dims(fc_x_test, axis=1)
x_test = np.expand_dims(x_test, axis=1)
X_c = np.expand_dims(X_c, axis=1)
for name in names:
    if name == '.DS_Store':
        continue
    print("Metrics model: ", name)
    model = tf.keras.models.load_model('../model/' + name, compile=False)
    probs = model.predict(fc_x_test, verbose=0)
    print("\tKnown attacks: ")
    calculate_bin_metrics(name, probs, fc_y_test)
    print("\tWhole test set (known and unknown): ")
    probs = model.predict(x_test, verbose=0)
    calculate_bin_metrics(name, probs, y_test)
    print("\tUnknown attack: ")
    probs = model.predict(X_c, verbose=0)
    calculate_bin_metrics(name, probs, Y_c)
