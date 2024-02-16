import pandas as pd
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
import joblib
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from matplotlib import pyplot as plt

from eval import show_DT_result, get_rule

import argparse

def get_arg():
    arg = argparse.ArgumentParser()
    arg.add_argument('--name', required=True, type=str, help='Name of experiments, must be the same of experiments sub dir')
    arg.add_argument('--save_dir', default='results/', help='location where model and assets will be saved')
    arg.add_argument('--rules', type=bool, default=False, help="True if you want extract rule from DT")
    arg.add_argument('--ds', type=str, default='/result_DEC.csv', help='test dataseet')
    arg = arg.parse_args()
    return arg


arg = get_arg()
exp_dir = arg.save_dir + arg.name

if not os.path.exists(arg.save_dir):
    os.makedirs(arg.save_dir, exist_ok=True)

if not os.path.exists(exp_dir):
    os.makedirs(exp_dir, exist_ok=True)

df = pd.read_csv(exp_dir + arg.ds)
feature_name = ['f_0', 'f_1', 'f_2', 'f_3', 'f_4', 'f_5', 'f_6', 'f_7', 'f_8', 'f_9']#, 'f_10', 'f_11']
target_name = ['real_label']#, 'OOD']
X = df[feature_name]
y = df[target_name]
y_pred = df['pred']
cm = confusion_matrix(y_pred, y)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.savefig(f"{exp_dir}cm.png")
exit()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
tree_classifier = DecisionTreeClassifier()
multioutput_tree_model = MultiOutputClassifier(tree_classifier)
multioutput_tree_model.fit(X_train, y_train)

if arg.rules:
    model = multioutput_tree_model.estimators_[0].tree_
    get_rule(model, feature_name, ['Benign', 'attack'], n_sample=10000)

    model = multioutput_tree_model.estimators_[1].tree_
    get_rule(model, feature_name, ['ID', 'OOD'], n_sample=1000)

search_list = ['MNIST', 'faschion', 'cifar10', 'roman', 'ACI', 'UNSW', 'CICIDS2023']
std = any(substring in arg.name for substring in search_list)

if std:
    print("*" * 50)
    print(f"Results {arg.name}:")
    print("*" * 50)
    show_DT_result(multioutput_tree_model, X_test, y_test, name=exp_dir + '/' + arg.name)
    print("*" * 50)
else:
    print("*" * 50)
    print("Results CICIDS2017:")
    print("*" * 50)
    show_DT_result(multioutput_tree_model, X_test, y_test, name=exp_dir + "/CICIDS")
    print("*" * 50)
    print("Results UNSW2015:")
    print("*" * 50)
    df_UNSW = pd.read_csv(exp_dir + '/USNW_result_test.csv')
    show_DT_result(multioutput_tree_model, df_UNSW[feature_name], df_UNSW[target_name], name=exp_dir + "/UNSW")
    print("*" * 50)
    print("ACI2023 test set")
    print("*" * 50)
    df_ACI = pd.read_csv(exp_dir + '/ACI_result_test.csv')
    show_DT_result(multioutput_tree_model, df_ACI[feature_name], df_ACI[target_name], name=exp_dir + '/ACI')
    print("*" * 50)
    print("*" * 50)
    print("Retrain with UNSW15 (add only 20% of UNSW):")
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
    print("only UNSW testset")
    print("*" * 50)
    show_DT_result(multioutput_tree_model, X_test_u, y_test_u, name=exp_dir + '/UNSW_retrain')
    print("*" * 50)
    print("only CICIDS2017 test set")
    print("*" * 50)
    show_DT_result(multioutput_tree_model, X_test, y_test, name=exp_dir + '/CICIDS_retrain')
    print("*" * 50)
    print("ACI2023 test set")
    print("*" * 50)
    show_DT_result(multioutput_tree_model, df_ACI[feature_name], df_ACI[target_name], name=exp_dir + '/ACI_retrain')
    print("*" * 50)

joblib.dump(multioutput_tree_model, exp_dir + '/multioutput_tree_model.joblib')
