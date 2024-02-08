import warnings

warnings.filterwarnings("ignore")
import argparse

import sys
import platform

import os
import numpy as np
import random

import torch

from utils import load_cyber, load_MNIST

from train import train_DEC
from eval import eval_DEC


def get_arg():
    arg = argparse.ArgumentParser()
    arg.add_argument('--name', required=True, type=str, help='Name of experiments')
    arg.add_argument('--bs', default=256, type=int, help='batch size')
    arg.add_argument('--pre_epoch', default=0, type=int, help='epochs for train Autoencoder')
    arg.add_argument('--epoch', type=int, default=200, help='epochs for train DEC')
    arg.add_argument('--k', type=int, default=2, help='num of clusters')
    arg.add_argument('--save_dir', default='results/', help='location where model and assets will be saved')
    arg.add_argument('--worker', default=4, type=int, help='num of workers')
    arg.add_argument('--seed', type=int, default=42, help='torch random seed')
    arg.add_argument('--ds', type=str, default='../../dataset/CICIDS2017/', help='directory dataset')
    arg.add_argument('--low', type=bool, default=False, help='If you have low memory set True, DS will load in chunk')
    arg.add_argument('--input_dim', type=int, default=1500, help='input dim (default is 1500)')
    arg.add_argument('--label_name', type=str, default='Benign', help='If your benign class name is different from Benign')
    arg.add_argument('--no_train', action='store_true')
    arg = arg.parse_args()
    return arg


def main():
    def not_ios():
        # Only for my personal use, if I'm on server not on my pc
        system = platform.system()
        return system != 'Darwin'

    if not_ios():
        sys.stdout = open('stdout.txt', 'w')
        sys.stderr = sys.stdout

    arg = get_arg()

    output_dir = arg.save_dir + arg.name
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not os.path.exists(arg.save_dir):
        os.makedirs(arg.save_dir, exist_ok=True)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if arg.seed is not None:
        random.seed(10)
        np.random.seed(10)
        torch.manual_seed(arg.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

    if 'CICIDS2017' in arg.name:
        path_train = arg.ds + 'payload_train_resampled.csv'
        tr_ds = load_cyber(path_train, arg.bs,
                           num_worker=arg.worker,
                           low_mem=arg.low,
                           label_name=arg.label_name)
        print(f"{arg.name} test for pretrain: {arg.pre_epoch} epochs and train: {arg.epoch} epochs")
        path_val = arg.ds + 'payload_val_resampled.csv'
        val_ds = load_cyber(path_val, arg.bs,
                            num_worker=arg.worker,
                            low_mem=arg.low,
                            label_name=arg.label_name)
        if not arg.low:
            print('\ntrain num:', len(tr_ds.dataset))
            print('val num:', len(val_ds.dataset))

        csv_path = arg.ds + 'payload_test_resampled.csv'
        test_ds = load_cyber(csv_path, arg.bs,
                             num_worker=arg.worker,
                             num_class=arg.k,
                             low_mem=arg.low,
                             label_name=arg.label_name)

        csv_path = arg.ds + 'zero_day_dataset.csv'
        OOD_ds = load_cyber(csv_path, arg.bs,
                            num_worker=arg.worker,
                            num_class=arg.k,
                            low_mem=arg.low,
                            label_name=arg.label_name)
    elif 'ACI' in arg.name:
        print("only for test:")
        csv_path = arg.ds + 'zero_day_dataset.csv'
        OOD_ds = load_cyber(csv_path, arg.bs,
                            num_worker=arg.worker,
                            num_class=arg.k,
                            low_mem=arg.low,
                            label_name=arg.label_name)
        test_ds = None
    elif 'UNSW' in arg.name:
        print("only for test:")
        csv_path = arg.ds + 'Payload_data_UNSW.csv'
        OOD_ds = load_cyber(csv_path, arg.bs,
                            num_worker=arg.worker,
                            num_class=arg.k,
                            low_mem=arg.low,
                            label_name=arg.label_name)
        test_ds = None
    elif 'MNIST' in arg.name:
        tr_ds, test_ds = load_MNIST(arg.bs, arg.worker)
        val_ds = None
        OOD_ds = None
        print("Coming soon...")
        return
    else:
        print("[ERROR] - --name must contain MNIST or CICIDS2017 or ACI or UNSW.")
        return
    if not arg.no_train:
        train_DEC(arg, tr_ds, val_ds, device, output_dir)

    eval_DEC(arg, OOD_ds, output_dir, test_ds=test_ds)


if __name__ == '__main__':
    main()
