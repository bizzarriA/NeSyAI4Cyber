import numpy as np
from datetime import datetime
import os

from tensorflow.keras.callbacks import ModelCheckpoint
import tensorflow as tf

from utils import get_model, get_data, train_LTN, plot_metrics, test_net


## Use GPU if it's avaible
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
print(tf.config.list_physical_devices('GPU'), flush=True)
tf.config.list_physical_devices('GPU')

### Set parameters
name_class = ['BENIGN', 'Bot', 'DDoS', 'DoS GoldenEye', 'DoS Hulk', 'DoS Slowhttptest',
              'DoS slowloris', 'FTP-Patator', 'Heartbleed', 'Infiltration', 'PortScan',
              'SSH-Patator', 'Web Attack – Brute Force', 'Web Attack – Sql Injection',
              'Web Attack – XSS']
batch_size = 128  # The number of samples provided to the fit function at each step
dims = 1500  # The number of dimensions to which we want the payload expanded
epochs = 2  # The number of epochs for training
ckpt_path = 'models/fcnn_example/'  # Where we want to save the model checkpoints
layer_prefix = 'cicids_payload'  # This will be appended to each layer of the model
num_class = 15  # len(name_class)
eps = 1
optimizer = tf.keras.optimizers.legacy.Adamax()
layer_size = 768  # Size of the first layer
p = 4
num_exp = "30-Basic-bin-LTN"
# Boolean option
test = True
benchmark = True
save_model = False
not_LTN = False
img_dir = 'img/'
input_dir = "../../dataset/"
model_dir = "../model/"

os.makedirs(img_dir, exist_ok=True)
os.makedirs(input_dir, exist_ok=True)

start = datetime.now()

fc_x_train, fc_y_train, fc_x_val, fc_y_val, fc_x_test, fc_y_test, X_c, Y_c, x_test, y_test = get_data(input_dir)

print(f"Y_c: {len(np.unique(Y_c))}\n"
      f"y_test: {len(np.unique(y_test))}\n"
      f"fc_y_test: {len(np.unique(fc_y_test))}\n"
      f"fc_y_val: {len(np.unique(fc_y_val))}\n"
      f"fc_y_train: {len(np.unique(fc_y_train))}\n"
      )

# trasform dataset in tensor DS
train_ds = tf.data.Dataset.from_tensor_slices((fc_x_train, fc_y_train)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
val_ds = tf.data.Dataset.from_tensor_slices((fc_x_val, fc_y_val)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((fc_x_test, fc_y_test)).batch(batch_size).prefetch(tf.data.AUTOTUNE)

end = datetime.now()
load_time = end - start
print(f"######### TIME LOAD DATASET: {load_time.total_seconds()} #########", flush=True)

nameLTN = f'exp{num_exp}_LTN'
if not_LTN:
    raise Exception('Sorry but not today!')
## Model LTN with "custom" loss
LTN_Model = get_model(dims, num_class, architecture='1dCNN')
print(f"Info experiments:\n\tbatch size: {batch_size}\n\tEpochs: {epochs}\n\tinitial omega: {eps}\n\topt: {optimizer}\n\tModel summary:", flush=True)
LTN_Model.summary()

acc_val, acc_train, acc_val_bin, acc_train_bin, losses_val, losses = train_LTN(LTN_Model, train_ds, fc_x_val, fc_y_val, optimizer, epochs, nameLTN, num_class)

# plot metrics
plot_metrics(acc_val, acc_train, img_dir, 'multi-class acc', nameLTN)
plot_metrics(acc_val_bin, acc_train_bin, img_dir, 'binary acc', nameLTN)
plot_metrics(losses_val, losses, img_dir, 'loss', nameLTN)
end = datetime.now()
train_time = end - start
print("\n\nTraining time: {:.4f}".format(train_time.total_seconds()), flush=True)
if save_model:
    LTN_Model.save(f'{model_dir}FT' + nameLTN)

# CLASSIC DNN
if benchmark:
    nameNN = f'exp{num_exp}_NN_'
    NN_Model = get_model(dims, num_class, architecture='1dCNN', activation='softmax')

    NN_Model.compile(loss='sparse_categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])
    checkpoint = ModelCheckpoint(filepath=ckpt_path, monitor='loss', verbose=1, save_weights_only=False,
                                 save_best_only=True, mode='auto')
    start = datetime.now()
    history = NN_Model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[checkpoint])
    end = datetime.now()
    train_time = end - start
    print("\n\nTraining Time: {:.4f}".format(train_time.total_seconds()), flush=True)
    # plot hisroty
    plot_metrics(history.history['val_accuracy'], history.history['accuracy'], img_dir, 'acc', nameNN)
    plot_metrics(history.history['val_loss'], history.history['loss'], img_dir, 'loss', nameNN)
    if save_model:
        NN_Model.save(f'{model_dir}FT_' + nameNN)

### Test Phase
if test:
    ### test LTN
    try:
        test_net(LTN_Model, fc_x_test, fc_y_test, nameLTN, activacion=True)
        test_net(LTN_Model, x_test, y_test, nameLTN, activacion=True)
        test_net(LTN_Model, X_c, Y_c, nameLTN, activacion=True)
    except Exception as e:
        print(f"error test {nameLTN}: {e}", flush=True)
    ### test classical DNN
    if benchmark:
        try:
            test_net(NN_Model, fc_x_test, fc_y_test, nameNN)
            test_net(NN_Model, x_test, y_test, nameNN)
            test_net(NN_Model, X_c, Y_c, nameNN)
        except Exception as e:
            print(f"error test {nameNN}: {e}", flush=True)


