import os

import numpy as np
import tensorflow as tf
import pandas as pd

from sklearn.model_selection import train_test_split

def calc_var(model, x, activation=False):
    if activation:
        probs = tf.keras.activations.softmax((model(x, training=False)))
    else:
        probs = model(x, training=False)
    return np.var(probs)

base_dir = '../model/'
df = pd.read_csv("../dataset/resampled_dataset.csv")
df_c = pd.read_csv("../dataset/zero_day_dataset.csv")
classes = df['label'].unique()

X = df.iloc[:, 1:1501].values.astype('float32')
Y = df.iloc[:, 1501].values.astype('float32')

# split dataset in test and train
fc_x_train, fc_x_test, fc_y_train, fc_y_test = train_test_split(X, Y, test_size=0.33, random_state=42)

del X, Y, df
tf.keras.backend.clear_session()

df_c = pd.read_csv("../dataset/zero_day_dataset.csv")
X_c = df_c.iloc[:, 1:1501].values.astype('float32')
Y_c = df_c.iloc[:, 1501].values.astype('float32')
x_test = np.concatenate((fc_x_test, X_c), axis=0)
y_test = np.concatenate((fc_y_test, Y_c), axis=0)

fc_x_test = np.expand_dims(fc_x_test, axis=1)
fc_x_train = np.expand_dims(fc_x_train, axis=1)
X_c = np.expand_dims(X_c, axis=1)
x_test = np.expand_dims(x_test, axis=1)
# models = os.listdir(base_dir)
models = ['50_epoche_NN_exp3', '50_epoche_LTN_exp2']
for name in models:
    model = tf.keras.models.load_model(base_dir+name, compile=False)
    activation = 'LTN' in name
    var_pred_training = calc_var(model, fc_x_train, activation=activation)
    var_all_test = calc_var(model, x_test, activation=activation)
    var_test = calc_var(model, fc_x_test, activation=activation)
    var_OOD = calc_var(model, X_c, activation=activation)
    print(f"{name}:\n"
          f"\tTraining:\t{var_pred_training}\n"
          f"\tTest all:\t{var_all_test}\n"
          f"\tTest In Dist:\t{var_test}\n"
          f"\tTest only OOD:\t{var_OOD}\n")
