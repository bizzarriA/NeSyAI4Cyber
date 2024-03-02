import numpy as np
import pandas as pd

def get_data(input_dir, conv=True, binary=False):
    df_train = pd.read_csv(f"{input_dir}payload_train_resampled.csv").sample(frac=0.01)
    df_val = pd.read_csv(f"{input_dir}payload_val_resampled.csv").sample(frac=0.01)
    df_test = pd.read_csv(f"{input_dir}payload_test_resampled.csv").sample(frac=0.01)
    df_c = pd.read_csv(f"{input_dir}zero_day_dataset.csv").sample(frac=0.01)
    classes = df_train['label'].unique()
    fc_x_train = df_train.iloc[:, :-1].values.astype('float32')
    fc_y_train = df_train.iloc[:, -1].values.astype('float32')
    fc_x_test = df_test.iloc[:, :-1].values.astype('float32')
    fc_y_test = df_test.iloc[:, -1].values.astype('float32')
    fc_x_val = df_val.iloc[:, :-1].values.astype('float32')
    fc_y_val = df_val.iloc[:, -1].values.astype('float32')

    X_c = df_c.iloc[:, 1:-1].values.astype('float32')
    Y_c = df_c.iloc[:, -1].values.astype('float32')
    x_test = np.concatenate((fc_x_test, X_c), axis=0)
    y_test = np.concatenate((fc_y_test, Y_c), axis=0)

    if conv:
        fc_x_train = np.expand_dims(fc_x_train, axis=1)
        fc_x_val = np.expand_dims(fc_x_val, axis=1)
        fc_x_test = np.expand_dims(fc_x_test, axis=1)
        x_test = np.expand_dims(x_test, axis=1)
        X_c = np.expand_dims(X_c, axis=1)

    if binary:
        fc_y_train = np.where(fc_y_train == 0, 0, 1)
        fc_y_test = np.where(fc_y_test == 0, 0, 1)
        fc_y_val = np.where(fc_y_val == 0, 0, 1)
        y_test = np.where(y_test == 0, 0, 1)
        Y_c = np.where(Y_c == 0, 0, 1)

    return fc_x_train, fc_y_train, fc_x_val, fc_y_val, fc_x_test, fc_y_test, X_c, Y_c, x_test, y_test