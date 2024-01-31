import tensorflow as tf

from datetime import datetime

from . import get_A, axioms, test_net
def train_LTN(LTN_Model, train_ds, fc_x_val, fc_y_val, optimizer, epochs, nameLTN='LTN', num_class=15):
    A = get_A(LTN_Model)

    ## Metrics
    mean_metrics = tf.keras.metrics.Mean()
    mean_class = tf.keras.metrics.Mean()
    mean_sat = tf.keras.metrics.Mean()
    mean_acc = tf.keras.metrics.Mean()
    mean_acc_bin = tf.keras.metrics.Mean()
    losses = []
    losses_val = []
    acc_val = []
    acc_val_bin = []
    acc_train = []
    acc_train_bin = []

    trainable_variables = A.trainable_variables
    start = datetime.now()
    for epoch in range(epochs):
        epoch_start = datetime.now()
        ### training step
        for _data, _labels in train_ds:
            with tf.GradientTape() as tape:
                loss_logic = (1. - axioms(A, _data, _labels, num_class))
                probs = tf.nn.softmax(LTN_Model(_data, training=True))
                loss_class = tf.losses.sparse_categorical_crossentropy(_labels, probs)
                # loss_class = 0
                loss = loss_class + loss_logic
            grads = tape.gradient(loss, trainable_variables)
            optimizer.apply_gradients(zip(grads, trainable_variables))
            accuracy_train, accuracy_train_bin, _ = test_net(LTN_Model, _data, _labels, nameLTN, verbose=0,
                                                             activacion=True,
                                                             matrix=False)
            mean_metrics(loss)
            mean_sat(loss_logic)
            mean_class(loss_class)
            mean_acc(accuracy_train)
            mean_acc_bin(accuracy_train_bin)
        print("\nEpoch %d:\nLoss training %.3f (Sat: %.3f - Class: %.3f)" % (epoch, mean_metrics.result(),
                                                                             mean_sat.result(),
                                                                             mean_class.result()), flush=True)
        if epoch % 10 == 0:
            verbose = 1
            print("Validation:", flush=True)
        else:
            verbose = 0
        accuracy_val, accuracy_val_bin, loss_val = test_net(LTN_Model, fc_x_val, fc_y_val, nameLTN, verbose=verbose,
                                                            activacion=True, matrix=False)
        acc_val.append(accuracy_val)
        acc_val_bin.append(accuracy_val_bin)
        acc_train.append(mean_acc.result())
        acc_train_bin.append(mean_acc_bin.result())
        losses.append(mean_metrics.result())
        losses_val.append(loss_val)
        mean_metrics.reset_states()
        mean_class.reset_states()
        mean_sat.reset_states()
        epoch_time = datetime.now() - epoch_start
        print("Toral epoxh time:{:.4f}".format(epoch_time.total_seconds()), flush=True)
    return acc_val, acc_train, acc_val_bin, acc_train_bin, losses_val, losses