import pandas as pd
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from eval_ML import evalXG, eval_LoOP
from xgboost import XGBClassifier
import argparse
from sklearn.preprocessing import LabelEncoder
import numpy as np
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

def get_arg():
    # Function to parse command-line arguments using argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, type=str,
                        help='Name of experiments, must be the same as experiments sub dir')
    parser.add_argument('--save_dir', default='results/', help='Location where model and assets will be saved')
    args = parser.parse_args()
    return args


def preprocess_data(df, remove):
    # Function to preprocess the data, including label conversion, splitting, and combining datasets
    df_c = df.loc[df['real_label'].isin(remove)]
    df_train = df.loc[~df['real_label'].isin(remove)]
    print(np.unique(df_c.real_label, return_counts=True), np.unique(df_train.real_label, return_counts=True))
    print(np.unique(df_c.OOD, return_counts=True), np.unique(df_train.OOD, return_counts=True))
    # Convert labels to binary in df_train and df_c
    # Convert labels to binary in df_train and df_c using loc
    X = df_train[feature_name]
    y = df_train[target_name]

    # Split data into train and test and add zero days to the test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.8, random_state=42)

    # X_test = pd.concat([X_test, df_c[feature_name]])
    # y_test = pd.concat([y_test, df_c[target_name]])

    X_c = pd.concat([df_c[feature_name], X_test[y_test['OOD'] == 0].sample(n=len(df_c), replace=True)])
    y_c = pd.concat([df_c[target_name], y_test[y_test['OOD'] == 0].sample(n=len(df_c), replace=True)])

    return X_train, y_train, X_c, y_c, X_test, y_test


def train_decision_tree(X_train, y_train, X_c, y_c, X_test, y_test):
    # Function to train a Decision Tree classifier and evaluate on test sets

    # Define multi-output DT classifier
    tree_classifier = DecisionTreeClassifier()
    tree_classifier.fit(X_train, y_train)

    # Print results
    print('*' * 50)
    print('OOD all test set:')
    evalXG(tree_classifier, X_test, y_test, name=exp_dir + "/DT_zero_days_")
    print('*' * 50)
    print('OOD zero days test set:')
    evalXG(tree_classifier, X_c, y_c, name=exp_dir + "/DT_test_set_")

def grid_search_xgboost(X_train, y_train, X_c, y_c, y_c_real, attack=0):
    # Definisci la griglia dei parametri da cercare
    param_grid = {
        'n_estimators': range(2, 100, 1),#[2, 3, 4, 5, 6, 7, 8, 9],
        'max_depth': range(2, 50, 1)#[2, 3, 4, 5, 6, 7, 8]
    }

    # Inizializza il classificatore XGBoost
    xgb = XGBClassifier(objective='binary:logistic')

    # Inizializza GridSearchCV
    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=3, n_jobs=-1, scoring='roc_auc')

    # Esegui la grid search sui dati di addestramento
    grid_search.fit(X_train, y_train)

    # Stampa i migliori parametri trovati
    print("Migliori parametri trovati dalla grid search:")
    print(grid_search.best_params_)

    # Utilizza il classificatore con i migliori parametri per fare previsioni
    best_xgb = grid_search.best_estimator_

    print('*' * 50)
    print('OOD zero days test set utilizzando i migliori parametri:')
    return evalXG(best_xgb, X_c, y_c, y_c_real, name=f"results/mnist/{attack}_{grid_search.best_params_['n_estimators']}_{grid_search.best_params_['max_depth']}")


def train_xgboost(X_train, y_train, X_c, y_c, X_test, y_test):
    # Function to train an XGBoost classifier and evaluate on test sets

    bst_ood = XGBClassifier(n_estimators=4, max_depth=4, learning_rate=1, objective='binary:logistic')
    bst_ood.fit(X_train, y_train)

    print('*' * 50)
    print('OOD zero days test set:')
    evalXG(bst_ood, X_c, y_c, name=exp_dir + "/XG_zero_days_")




if __name__ == "__main__":
    # Main section of the script
    arg = get_arg()
    exp_dir = os.path.join(arg.save_dir, arg.name)

    # Read data and define feature and target names
    df = pd.read_csv(os.path.join(exp_dir, f'{arg.name}_result_test.csv'))
    feature_name = [f"f_{i}" for i in range(0, 10)]
    target_name = ['real_label', 'OOD']
    if arg.name == 'mnist':
        normal_classes = [0, 1, 2, 3, 4, 6, 5]
        remove = [9, 8, 7]
    else:
        print('invalid --name')
        exit()
    df['OOD'] = [0 if l in normal_classes else 1 for l in df['real_label']]
    # print(normal_classes, [r for r in remove])
    auroc = []
    for r in remove:
        # Loop over attacks to evaluate DT, XGBoost and LoOP
        print('*' * 50)
        print(f'Prediction attack {r}:')

        X_train, y_train, X_c, y_c, X_test, y_test = preprocess_data(df, [r])

        auroc.append(grid_search_xgboost(X_train, y_train['OOD'], X_c, y_c['OOD'], y_c['real_label'], attack=r))

    print(auroc)
