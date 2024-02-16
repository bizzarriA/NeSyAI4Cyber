import pandas as pd
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.multioutput import MultiOutputClassifier

# Import necessary libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


from eval import show_KNN_result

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
feature_name = ['f_0', 'f_1', 'f_2', 'f_3', 'f_4', 'f_5', 'f_6', 'f_7', 'f_8', 'f_9', 'f_10', 'f_11']
target_name = ['OOD']
X = df[feature_name]
y = df[target_name]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the feature values (important for distance-based algorithms like KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create KNN classifier
knn_classifier = KNeighborsClassifier(n_neighbors=5)

# Train the classifier
knn_classifier.fit(X_train_scaled, y_train)

# Make predictions on the test set

search_list = ['MNIST', 'faschion', 'cifar10', 'roman', 'ACI', 'UNSW', 'CICIDS2023']
std = any(substring in arg.name for substring in search_list)

if std:
    print("*" * 50)
    print(f"Results {arg.name}:")
    print("*" * 50)
    show_KNN_result(knn_classifier, X_test_scaled, y_test, name=exp_dir + '/' + arg.name)
    print("*" * 50)
else:
    print("NAME not available")