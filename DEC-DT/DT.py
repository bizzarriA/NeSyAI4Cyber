import pandas as pd
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
import joblib
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, accuracy_score, f1_score
from matplotlib import pyplot as plt
import numpy as np

from eval import show_DT_result, get_rule

import argparse


def get_arg():
    arg = argparse.ArgumentParser()
    arg.add_argument('--name', required=True, type=str,
                     help='Name of experiments, must be the same of experiments sub dir')
    arg.add_argument('--save_dir', default='results/', help='location where model and assets will be saved')
    arg.add_argument('--rules', type=bool, default=False, help="True if you want extract rule from DT")
    arg = arg.parse_args()
    return arg


arg = get_arg()
exp_dir = arg.save_dir + arg.name

if not os.path.exists(arg.save_dir):
    os.makedirs(arg.save_dir, exist_ok=True)

if not os.path.exists(exp_dir):
    os.makedirs(exp_dir, exist_ok=True)

df = pd.read_csv(exp_dir + '/' + arg.name + '_result_test.csv')
feature_name = ['f_0', 'f_1', 'f_2', 'f_3', 'f_4', 'f_5', 'f_6', 'f_7', 'f_8', 'f_9', 'f_10', 'f_11']
target_name = ['real_label', 'OOD']


# reomve from df the zero-days attack
# I can choose some zerodays attack to use for DT training

classes = ['BENIGN',                        # train
           'Bot',                           # zero
           'DDoS',                          # train
           'DoS GoldenEye',                 # train
           'DoS Hulk',                      # train
           'DoS Slowhttptest',              # train
           'DoS slowloris',                 # train
           'FTP-Patator',                   # train
           'Heartbleed',                    # DT train
           'Infiltration',                  # train
           'PortScan',                      # zero
           'SSH-Patator',                   # train
           'Web Attack – Brute Force',      # zero
           'Web Attack – Sql Injection',    # zero
           'Web Attack – XSS']              # zero

# remove = [14, 13, 12, 8]
remove = [14, 13, 12, 10, 8, 1]
df_c = df.loc[df['real_label'].isin(remove)]
df = df.loc[~df['real_label'].isin(remove)]

# from multiclass to binary
df['real_label'] = [0 if l == 0 else 1 for l in df['real_label']]
df_c['real_label'] = [0 if l == 0 else 1 for l in df_c['real_label']]
X = df[feature_name]
y = df[target_name]

# split df in train and test and add zero days to test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8, random_state=42)
X_test = pd.concat([X_test, df_c[feature_name]])
y_test = pd.concat([y_test, df_c[target_name]])

# define multi output DT classifier
tree_classifier = DecisionTreeClassifier()
multioutput_tree_model = MultiOutputClassifier(tree_classifier)
multioutput_tree_model.fit(X_train, y_train)

# print results

accuracy_before = []
f1_score_before = []

# Data after retraining
accuracy_after = []
f1_score_after = []


print("*" * 50)
print("Results CICIDS2017:")
print("*" * 50)
acc, f1 = show_DT_result(multioutput_tree_model, X_test, y_test, name=exp_dir + "/CICIDS")
accuracy_before.append(acc)
f1_score_before.append(f1)
print("*" * 50)
print("Only zero days:")
acc, f1 = show_DT_result(multioutput_tree_model, df_c[feature_name], df_c[target_name], name=exp_dir + "/CICIDS_comp")
accuracy_before.append(acc)
f1_score_before.append(f1)
print("*" * 50)
print("Results UNSW2015:")
print("*" * 50)
df_UNSW = pd.read_csv(exp_dir + '/UNSW_result_test.csv')
acc, f1 = show_DT_result(multioutput_tree_model, df_UNSW[feature_name], df_UNSW[target_name], name=exp_dir + "/UNSW")
accuracy_before.append(acc)
f1_score_before.append(f1)
print("*" * 50)
# print("ACI2023 test set")
# print("*" * 50)
# df_ACI = pd.read_csv(exp_dir + '/ACI_result_test.csv')
# show_DT_result(multioutput_tree_model, df_ACI[feature_name], df_ACI[target_name], name=exp_dir + '/ACI')
# print("*" * 50)

print("*" * 50)
print("Retrain with UNSW15 (add 80% of UNSW):")
print("*" * 50)

# Retrain use UNSW15 dataset
X_u = df_UNSW[feature_name]
y_u = df_UNSW[target_name]
df_total = pd.concat([df, df_UNSW])
X_train_u, X_test_u, y_train_u, y_test_u = train_test_split(X_u, y_u, test_size=0.8, random_state=42)
X_train = pd.concat([X_train, X_train_u])
X_test_tot = pd.concat([X_test, X_test_u])
y_train = pd.concat([y_train, y_train_u])
y_test_tot = pd.concat([y_test, y_test_u])
multioutput_tree_model.fit(X_train, y_train)

print("*" * 50)
print("only CICIDS2017 test set")
print("*" * 50)
acc, f1 = show_DT_result(multioutput_tree_model, X_test, y_test, name=exp_dir + '/CICIDS_retrain')
accuracy_after.append(acc)
f1_score_after.append(f1)
print("*" * 50)
print("Only zero days:")
acc, f1 = show_DT_result(multioutput_tree_model, df_c[feature_name], df_c[target_name], name=exp_dir + "/CICIDS_comp_retrain")
accuracy_after.append(acc)
f1_score_after.append(f1)
print("*" * 50)
print("only UNSW testset")
print("*" * 50)
acc, f1 = show_DT_result(multioutput_tree_model, X_test_u, y_test_u, name=exp_dir + '/UNSW_retrain')
accuracy_after.append(acc)
f1_score_after.append(f1)
print("*" * 50)
# print("ACI2023 test set")
# print("*" * 50)
# show_DT_result(multioutput_tree_model, df_ACI[feature_name], df_ACI[target_name], name=exp_dir + '/ACI_retrain')
# print("*" * 50)


joblib.dump(multioutput_tree_model, exp_dir + '/multioutput_tree_model.joblib')

plt.rcdefaults()
# Bar width
bar_width = 0.15
# print(accuracy_before, accuracy_after, f1_score_before, f1_score_after)
# X-axis positions
indices = np.arange(len(accuracy_before))

# Plotting Accuracy
plt.bar(indices, accuracy_before, bar_width, label='Before Retraining (Accuracy)', color='b')
plt.bar(indices + bar_width, accuracy_after, bar_width, label='After Retraining (Accuracy)', color='g')

# Plotting F1-score
plt.bar(indices + 2*bar_width, f1_score_before, bar_width, label='Before Retraining (F1-score)', color='c')
plt.bar(indices + 3*bar_width, f1_score_after, bar_width, label='After Retraining (F1-score)', color='m')

# Adding labels and title
plt.xlabel('Datasets')
plt.ylabel('Metrics')
plt.title('Accuracy and F1-score Before and After Retraining')
plt.xticks(indices + 2*bar_width, ['CICIDS2017', 'Only Zero Days', 'UNSW15'])

for i, v in enumerate(accuracy_before):
    plt.text(i, v + 0.01, str(round(v, 2)), color='b', ha='center', va='bottom')

for i, v in enumerate(accuracy_after):
    plt.text(i + bar_width, v + 0.01, str(round(v, 2)), color='g', ha='center', va='bottom')

for i, v in enumerate(f1_score_before):
    plt.text(i + 2*bar_width, v + 0.01, str(round(v, 2)), color='c', ha='center', va='bottom')

for i, v in enumerate(f1_score_after):
    plt.text(i + 3*bar_width, v + 0.01, str(round(v, 2)), color='m', ha='center', va='bottom')


# Adding legend
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2))
plt.tight_layout()

# Display the plot
plt.savefig(exp_dir + '/class_acc.png')