import warnings

warnings.filterwarnings("ignore")
import argparse

import sys
import platform

import os

import torch

import wandb


from utils import load_cyber

from train import train_DEC
from eval import eval_DEC


def get_arg():
    arg = argparse.ArgumentParser()
    arg.add_argument('--name', required=True, type=str, help='Name of experiments')
    arg.add_argument('--bs', default=256, type=int, help='batch size')
    arg.add_argument('--pre_epoch', default=300, type=int, help='epochs for train Autoencoder')
    arg.add_argument('--epoch', type=int, default=200, help='epochs for train DEC')
    arg.add_argument('-k', type=int, default=2, help='num of clusters')
    arg.add_argument('--worker', default=4, type=int, help='num of workers')
    arg.add_argument('--dir', default='NeSyAI4Cyber/DEC-DT/', type=str)
    arg.add_argument('--no_train', action='store_true')
    arg = arg.parse_args()
    return arg


def main():
    def not_ios():

        # Only for my personal use, if I'm on server not on my pc
        system = platform.system()
        return system != 'Darwin'

    arg = get_arg()

    output_dir = arg.dir + 'results/' + arg.name
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not os.path.exists(arg.dir + 'results/'):
        os.makedirs(arg.dir + 'results/', exist_ok=True)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if not_ios():
        sys.stdout = open(f'stdout_{arg.name}.txt', 'w')
        sys.stderr = sys.stdout
    print(f"{arg.name} test for pretrain: {arg.pre_epoch} epochs and train: {arg.epoch} epochs")

    path_train = 'dataset/CICIDS2017/payload_train_sampled.csv'
    tr_ds = load_cyber(path_train, arg.bs,
                       num_worker=arg.worker,
                       # low_mem=False
                       )
    path_val = 'dataset/CICIDS2017/payload_val_sampled.csv'
    val_ds = load_cyber(path_val, arg.bs,
                        num_worker=arg.worker,
                        # low_mem=True
                        )

    csv_path = 'dataset/CICIDS2017/payload_test_sampled.csv'
    test_ds = load_cyber(csv_path, arg.bs,
                         num_worker=arg.worker,
                         # low_mem=True
                         )

    csv_path = 'dataset/CICIDS2017/zero_day.csv'
    ood_ds = load_cyber(csv_path, arg.bs,
                        num_worker=arg.worker,
                        # low_mem=True
                        )

    print(f"# sample:\n- train {len(tr_ds)} \n- val {len(val_ds)} \n- test {len(test_ds)} \n- ood {len(ood_ds)}")

    if not arg.no_train:
        try:
            wandb.init(
                # Set the project where this run will be logged
                project="DEC-DT",
                name=arg.name,
            )
            is_wand = True
        except Exception:
            print("WANDB not available!")
            is_wand = False
        train_DEC(arg, tr_ds, val_ds, device, output_dir, is_wand=is_wand)
        # # train_DEC_Conv(arg, tr_ds, val_ds, device, output_dir, input_dim)
        if is_wand:
            wandb.finish()
    eval_DEC(arg.name, ood_ds, output_dir, test_ds=test_ds)

    del test_ds, tr_ds, val_ds, ood_ds

    print("UNSW - only for test:")
    csv_path = 'dataset/Payload_data_UNSW.csv'
    UNSW_ds = load_cyber(csv_path, arg.bs,
                         num_worker=arg.worker,
                         # low_mem=True
                         )
    eval_DEC('UNSW', UNSW_ds, output_dir)
    del UNSW_ds

    # print("ACI - only for test:")
    # csv_path = 'dataset/ACI2023/payload_sub_data.csv'
    # ACI_ds = load_cyber(csv_path, arg.bs,
    #                     num_worker=arg.worker,
    #                     low_mem=True,
    #                     frac=0.01)
    # eval_DEC('ACI', ACI_ds, output_dir)


if __name__ == '__main__':
    main()
