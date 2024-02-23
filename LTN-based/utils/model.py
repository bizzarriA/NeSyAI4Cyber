from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LeakyReLU, Conv1D, MaxPool1D, Flatten
import tensorflow as tf

def get_model(dims, num_class, architecture='DNN', activation=None, layer_size = 768, load_model = None, layer_prefix='layer'):
    if load_model == None:
        if architecture=='DNN':
            model = Sequential()
            model.add(Dense(units=layer_size, input_dim=dims, activation='relu', kernel_initializer="random_normal",
                            name=layer_prefix + '_1'))
            model.add(Dense(units=layer_size / 2, activation='relu', kernel_initializer="random_normal",
                            name=layer_prefix + '_2'))
            model.add(Dense(units=layer_size / 4, activation='relu', kernel_initializer="random_normal",
                            name=layer_prefix + '_3'))
            model.add(Dense(units=layer_size / 8, activation='relu', kernel_initializer="random_normal",
                            name=layer_prefix + '_4'))
            model.add(Dense(units=layer_size / 16, activation='relu', kernel_initializer="random_normal",
                            name=layer_prefix + '_5'))
            model.add(Dense(units=layer_size / 32, activation='relu', kernel_initializer="random_normal",
                            name=layer_prefix + '_6'))
        elif architecture=='DNN2':
            model = Sequential()
            model.add(Dense(units=layer_size, input_dim=dims, activation='relu', kernel_initializer="random_normal",
                                name=layer_prefix + '_1'))
            model.add(
                Dense(units=layer_size // 2, activation=tf.keras.layers.LeakyReLU(alpha=0.01), kernel_initializer="random_normal", name=layer_prefix + '_2'))
            model.add(
                Dense(units=layer_size // num_class, activation='relu', kernel_initializer="random_normal", name=layer_prefix + '_3'))
        elif architecture=='1dCNN':
            filter_size = 32
            kernal_size = 3
            strides = 1
            pool_size = 4
            model = Sequential()
            model.add(Conv1D(filters=filter_size, kernel_size=kernal_size, strides=strides, padding='same', activation='relu',
                       input_shape=(1, 1500)))
            model.add(MaxPool1D(pool_size=pool_size, strides=strides, padding='same'))
            model.add(Conv1D(filters=filter_size * 2, kernel_size=kernal_size, strides=strides, padding='same',
                                 activation='relu'))
            model.add(MaxPool1D(pool_size=pool_size * 2, strides=strides, padding='same'))
            model.add(Conv1D(filters=filter_size * 4, kernel_size=kernal_size, strides=strides, padding='same',
                                 activation='relu'))
            model.add(MaxPool1D(pool_size=pool_size * 4, strides=strides, padding='same'))
            model.add(Flatten())
            model.add(Dense(num_class * 5, activation='relu'))
        else:
            print("Architecture not supported!! Use only DNN or 1dCNN")
            exit()
        if activation:
            model.add(Dense(units=num_class, name=layer_prefix + '_output', activation=activation))
        else:
            model.add(Dense(units=num_class, name=layer_prefix + '_output'))
    else:
        model = tf.keras.models.load_model(load_model)
    return model
