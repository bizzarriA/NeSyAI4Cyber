import warnings

warnings.filterwarnings("ignore")
import argparse

import sys
import platform

import os

from time import time

import torch
from torch.optim import SGD, AdamW

from utils import (set_data_plot, plot,
                   AutoEncoder, DEC,
                   pretrain, train, get_initial_center,
                   accuracy, load_cyber)


import wandb

from eval import eval_DEC


def get_arg():
    arg = argparse.ArgumentParser()
    arg.add_argument('--bs', default=256, type=int, help='batch size')
    arg.add_argument('-k', type=int, default=2, help='num of clusters')
    arg.add_argument('--save_dir', default='results/', help='location where model and assets will be saved')
    arg.add_argument('--worker', default=4, type=int, help='num of workers')
    arg.add_argument('--ds', type=str, default='../../dataset/CICIDS2017/', help='directory dataset')
    arg.add_argument('--no_train', action='store_true')
    arg = arg.parse_args()
    return arg


def main():
    def not_ios():
        # Only for my personal use, if I'm on server not on my pc
        system = platform.system()
        return system != 'Darwin'

    arg = get_arg()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not_ios():
        sys.stdout = open(f'stdout.txt', 'w')
        sys.stderr = sys.stdout

    csv_path = arg.ds + 'payload_test_resampled.csv'
    test_ds = load_cyber(csv_path, arg.bs,
                         num_worker=arg.worker,
                         num_class=arg.k,
                         label_name=0)

    csv_path = arg.ds + 'zero_day_dataset.csv'
    OOD_ds = load_cyber(csv_path, arg.bs,
                        num_worker=arg.worker,
                        num_class=arg.k,
                        label_name=0)

    if not arg.no_train:
        path_train = arg.ds + 'payload_train_resampled.csv'
        tr_ds = load_cyber(path_train, arg.bs,
                           num_worker=arg.worker,
                           label_name=0)
        print(f"{arg.name} test for pretrain: {arg.pre_epoch} epochs and train: {arg.epoch} epochs")
        path_val = arg.ds + 'payload_val_resampled.csv'
        val_ds = load_cyber(path_val, arg.bs,
                            num_worker=arg.worker,
                            label_name=0)
        alpha_values = [0, 1]
        beta_values = [0, 1]
        omega_values = [0, 1]
        paths = []
        for alpha in alpha_values:
            for beta in beta_values:
                for omega in omega_values:
                    # Escludi combinazioni specifiche
                    if (alpha, beta, omega) in [(0, 0, 0), (1, 1, 1), (1, 1, 0), (1, 0, 0)]:
                        continue
                    params = f"CICIDS2017_{alpha}_{beta}_{omega}"
                    print("*" * 50)
                    print(f"Configuration: {params}")
                    print("*" * 50)
                    paths += params
                    output_dir = arg.save_dir + params
                    if not os.path.exists(output_dir):
                        os.makedirs(output_dir, exist_ok=True)

                    wandb.init(
                        # Set the project where this run will be logged
                        project="DEC-DT",
                        name=params,
                    )

                    # for visualize
                    set_data_plot(tr_ds, val_ds, device)
                    ae = None
                    t0 = time()
                    try:
                        ae = torch.load(f'{output_dir}/fine_tune_AE.pt', device)
                    except Exception:
                        print("AE not found, training.")
                        ae = AutoEncoder(arg.input_dim).to(device)
                        print(f'\nAE param: {sum(p.numel() for p in ae.parameters()) / 1e6:.2f} M')
                        opt = AdamW(ae.parameters())
                        pretrain(ae, opt, tr_ds, device, arg.pre_epoch, 'results/')

                    t1 = time()

                    # initial center
                    t2 = time()
                    center = get_initial_center(ae, tr_ds, device, arg.k)
                    t3 = time()

                    # train dec
                    print('\nload the best encoder and build DEC ...')
                    dec = DEC(ae.encoder, center, alpha=1).to(device)
                    print(f'DEC param: {sum(p.numel() for p in dec.parameters()) / 1e6:.2f} M')
                    opt = SGD(dec.parameters(), 0.01, 0.9, nesterov=True)
                    t4 = time()
                    train(dec, opt, tr_ds, device, arg.epoch, output_dir, alpha, beta, omega)
                    t5 = time()

                    print()
                    print('*' * 50)
                    print('load the best DEC ...')
                    dec = torch.load(f'{output_dir}/DEC.pt', device)
                    print('Evaluate ...')
                    acc_cluster = accuracy(dec, val_ds, device)
                    print(f'test acc cluster: {acc_cluster:.4f}')
                    print('*' * 50)
                    plot(dec, output_dir, 'test')

                    print(f'\ntrain AE time: {t1 - t0:.2f} s')
                    print(f'get inititial time: {t3 - t2:.2f} s')
                    print(f'train DEC time: {t5 - t4:.2f} s')
                    wandb.finish()

        del tr_ds, val_ds
    else:
        paths = ['CICIDS2017_v0']#, 'CICIDS2017_v1', 'CICIDS2017_v2']

    print("*" * 50)
    print("CICIDS2017 - only for test:")
    print("*" * 50)
    for p in paths:
        print('\n' + "*" * 50)
        print(p)
        output_dir = arg.save_dir + p
        eval_DEC('CICIDS2017', OOD_ds, output_dir, test_ds=test_ds)
    del test_ds, OOD_ds
    print("*" * 50)
    print("UNSW - only for test:")
    print("*" * 50)
    csv_path = '../../dataset/Payload_data_UNSW.csv'
    UNSW_ds = load_cyber(csv_path, arg.bs,
                         num_worker=arg.worker,
                         num_class=arg.k,
                         label_name='normal')
    for p in paths:
        print('\n' + "*" * 50)
        print(p)
        output_dir = arg.save_dir + p
        eval_DEC('UNSW', UNSW_ds, output_dir)
    del UNSW_ds

    print("*" * 50)
    print("ACI - only for test:")
    print("*" * 50)
    csv_path = '../../dataset/ACI2023/payload_sub_data.csv'
    ACI_ds = load_cyber(csv_path, arg.bs,
                        num_worker=arg.worker,
                        num_class=arg.k,
                        frac=0.01,
                        label_name='Benign')
    for p in paths:
        print('\n' + "*" * 50)
        print(p)
        output_dir = arg.save_dir + p
        eval_DEC('ACI', ACI_ds, output_dir)


if __name__ == '__main__':
    main()
