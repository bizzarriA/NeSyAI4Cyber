import pandas as pd
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
import joblib
from matplotlib import pyplot as plt
import numpy as np

from eval import show_DT_result, get_rule
from XGBoost import evalXG
from xgboost import XGBClassifier
import argparse


def get_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, type=str,
                        help='Name of experiments, must be the same as experiments sub dir')
    parser.add_argument('--save_dir', default='results/', help='Location where model and assets will be saved')
    parser.add_argument('--rules', type=bool, default=False, help="True if you want to extract rules from DT")
    args = parser.parse_args()
    return args


def preprocess_data(df, remove, UNSW=None):
    if UNSW is not None:
        df_c = UNSW
        df_train = df
    else:
        df_c = df.loc[df['real_label'].isin(remove)]
        df_train = df.loc[~df['real_label'].isin(remove)]
    # Convert labels to binary in df_train and df_c
    # Convert labels to binary in df_train and df_c using loc
    df_train.loc[:, 'real_label'] = df_train['real_label'].apply(lambda label: 0 if label == 0 else 1)
    df_c.loc[:, 'real_label'] = df_c['real_label'].apply(lambda label: 0 if label == 0 else 1)

    X = df_train[feature_name]
    y = df_train[target_name]

    # Split data into train and test and add zero days to the test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8, random_state=42)

    X_test = pd.concat([X_test, df_c[feature_name]])
    y_test = pd.concat([y_test, df_c[target_name]])

    X_c = pd.concat([df_c[feature_name], X_test[y_test['OOD'] == 0].sample(n=len(df_c))])
    y_c = pd.concat([df_c[target_name], y_test[y_test['OOD'] == 0].sample(n=len(df_c))])

    return X_train, y_train, X_c, y_c


def train_decision_tree(X_train, y_train, X_c, y_c):
    # Define multi-output DT classifier
    tree_classifier = DecisionTreeClassifier()
    tree_classifier.fit(X_train, y_train)

    # Print results
    # print('*' * 50)
    # print('OOD all cicids2017 test set:')
    # evalXG(tree_classifier, X_test, y_test, name=exp_dir + "/DT_zero_days_")
    print('*' * 50)
    print('OOD zero days test set:')
    evalXG(tree_classifier, X_c, y_c, name=exp_dir + "/DT_test_set_")


def train_xgboost(X_train, y_train, X_c, y_c):
    bst_ood = XGBClassifier(n_estimators=2, max_depth=2, learning_rate=1, objective='binary:logistic')
    bst_ood.fit(X_train, y_train['OOD'])

    # print('*' * 50)
    # print('OOD all cicids2017 test set:')
    # evalXG(bst_ood, X_test, y_test, threshold=0.5, name=exp_dir + "/XG_test_set_")
    print('*' * 50)
    print('OOD zero days test set:')
    evalXG(bst_ood, X_c, y_c, threshold=0.5, name=exp_dir + "/XG_zero_days_")


if __name__ == "__main__":
    arg = get_arg()
    exp_dir = os.path.join(arg.save_dir, arg.name)

    DT = True
    xg = True

    df = pd.read_csv(os.path.join(exp_dir, f'{arg.name}_result_test.csv'))

    feature_name = ['f_0', 'f_1', 'f_2', 'f_3', 'f_4', 'f_5', 'f_6', 'f_7', 'f_8', 'f_9', 'f_10', 'f_11', 'pred']
    target_name = ['OOD']

    classes = ['BENIGN', 'Bot', 'DDoS', 'DoS GoldenEye', 'DoS Hulk', 'DoS Slowhttptest', 'DoS slowloris',
               'FTP-Patator', 'Heartbleed', 'Infiltration', 'PortScan', 'SSH-Patator', 'Web Attack – Brute Force',
               'Web Attack – Sql Injection', 'Web Attack – XSS']

    # Classes to remove
    remove = [11, 9, 7]

    for attack in remove:
        print('*' * 50)
        print(f'Prediction attack {classes[attack]}:')

        X_train, y_train, X_c, y_c = preprocess_data(df, remove)

        if DT:
            print('*' * 50)
            print('Decision Tree:')
            train_decision_tree(X_train, y_train, X_c, y_c)

        if xg:
            print('*' * 50)
            print('XGboost:')
            train_xgboost(X_train, y_train, X_c, y_c)

    df_UNSW = pd.read_csv(os.path.join(exp_dir, 'UNSW_result_test.csv'))

    X_train, y_train, X_c, y_c = preprocess_data(df, remove, df_UNSW)
    if DT:
        print('*' * 50)
        print('Decision Tree:')
        train_decision_tree(X_train, y_train, X_c, y_c)

    if xg:
        print('*' * 50)
        print('XGboost:')
        train_xgboost(X_train, y_train, X_c, y_c)