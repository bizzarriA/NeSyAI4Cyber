import warnings

warnings.filterwarnings("ignore")
import argparse

import sys
import platform

import os
import numpy as np
import random

import torch
from torchvision import transforms as T
from torchvision import datasets
from torch.utils.data import DataLoader


import wandb


from utils import load_cyber, load_benchmark, print_cm

from train import train_DEC_Conv, train_DEC
from eval import eval_DEC


def get_arg():
    arg = argparse.ArgumentParser()
    arg.add_argument('--name', required=True, type=str, help='Name of experiments')
    arg.add_argument('--bs', default=256, type=int, help='batch size')
    arg.add_argument('--pre_epoch', default=300, type=int, help='epochs for train Autoencoder')
    arg.add_argument('--epoch', type=int, default=200, help='epochs for train DEC')
    arg.add_argument('-k', type=int, default=2, help='num of clusters')
    arg.add_argument('--save_dir', default='results/', help='location where model and assets will be saved')
    arg.add_argument('--worker', default=4, type=int, help='num of workers')
    arg.add_argument('--seed', type=int, default=42, help='torch random seed')
    arg.add_argument('--ds', type=str, default='../../dataset/CICIDS2017/', help='directory dataset')
    arg.add_argument('--low', type=bool, default=False, help='If you have low memory set True, DS will load in chunk')
    arg.add_argument('--input_dim', type=int, default=1500, help='input dim (default is 1500)')
    arg.add_argument('--no_train', action='store_true')
    arg = arg.parse_args()
    return arg


def main():
    def not_ios():
        # Only for my personal use, if I'm on server not on my pc
        system = platform.system()
        return system != 'Darwin'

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

    if not_ios():
        sys.stdout = open(f'stdout_{arg.name}.txt', 'w')
        sys.stderr = sys.stdout

    input_dim = int(arg.input_dim)


    t = T.Compose([
        T.Resize((input_dim, input_dim)),
        # T.Grayscale(),
        T.ToTensor(),
        # nn.Flatten(0),
    ])

    augmentation_transform = T.Compose([
        T.Resize((input_dim, input_dim)),
        # T.RandomHorizontalFlip(),
        # T.RandomRotation(degrees=30),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if 'CICIDS2017' in arg.name:
        path_train = arg.ds + 'payload_train_resampled.csv'
        tr_ds = load_cyber(path_train, arg.bs,
                           num_worker=arg.worker,
                           low_mem=arg.low,
                           label_name=0)
        print(f"{arg.name} test for pretrain: {arg.pre_epoch} epochs and train: {arg.epoch} epochs")
        path_val = arg.ds + 'payload_val_resampled.csv'
        val_ds = load_cyber(path_val, arg.bs,
                            num_worker=arg.worker,
                            low_mem=arg.low,
                            label_name=0)
        if not arg.low:
            print('\ntrain num:', len(tr_ds.dataset))
            print('val num:', len(val_ds.dataset))

        csv_path = arg.ds + 'payload_test_resampled.csv'
        test_ds = load_cyber(csv_path, arg.bs,
                             num_worker=arg.worker,
                             num_class=arg.k,
                             low_mem=arg.low,
                             label_name=0)

        csv_path = arg.ds + 'zero_day_dataset.csv'
        OOD_ds = load_cyber(csv_path, arg.bs,
                            num_worker=arg.worker,
                            num_class=arg.k,
                            low_mem=arg.low,
                            label_name=0)

    elif 'MNIST' in arg.name:
        ID_PATH = "../../dataset/data/mnist_png/"
        OOD_PATH = "../../dataset/data/cifar10png/"
        tr_ds, val_ds, test_ds, OOD_ds = load_benchmark(arg.bs,
                                                        arg.worker,
                                                        ID_PATH + 'train/',
                                                        ID_PATH + 'test/',
                                                        OOD_PATH + 'train/',
                                                        t=t)
    elif 'cifar10' in arg.name:
        ID_PATH = "../../dataset/data/cifar10png/"
        OOD_PATH = "../../dataset/data/cifar100png/"
        path_far_OOD = "../../dataset/data/mnist_png/train/"
        tr_ds, val_ds, test_ds, OOD_ds = load_benchmark(arg.bs,
                                                        arg.worker,
                                                        ID_PATH+'train/',
                                                        ID_PATH+'test/',
                                                        OOD_PATH+'test/',
                                                        t=t)
        far_OOD_ds = datasets.ImageFolder(root=path_far_OOD, transform=t)

        far_OOD_ds = DataLoader(far_OOD_ds,
                           arg.bs,
                           shuffle=True,
                           num_workers=arg.worker,
                           pin_memory=True)
    elif 'mvtech' in arg.name:
        OOD_PATH = "../../dataset/pill_mvtec/OOD_aug/"
        ID_PATH = "../../dataset/pill_mvtec/"
        tr_ds, val_ds, test_ds, OOD_ds = load_benchmark(
            arg.bs,
            arg.worker,
            ID_PATH + 'train_aug/',
            ID_PATH + 'test_aug/',
            OOD_PATH,
            t=augmentation_transform
        )
    else:
        print("[ERROR] - for valid --name see readme.")
        return
    if not arg.no_train:
        wandb.init(
            # Set the project where this run will be logged
            project="DEC-DT",
            name=arg.name,
        )
        train_DEC(arg, tr_ds, val_ds, device, output_dir)
        # train_DEC_Conv(arg, tr_ds, val_ds, device, output_dir, input_dim)
        wandb.finish()
    eval_DEC(arg.name, OOD_ds, output_dir, test_ds=test_ds) # , far_OOD=far_OOD_ds)

    if 'CICIDS2017' in arg.name:
        del test_ds, tr_ds, val_ds
        print("UNSW - only for test:")
        csv_path = '../../dataset/Payload_data_UNSW.csv'
        UNSW_ds = load_cyber(csv_path, arg.bs,
                             num_worker=arg.worker,
                             num_class=arg.k,
                             low_mem=arg.low,
                             label_name='normal')
        eval_DEC('UNSW', UNSW_ds, output_dir)
        del UNSW_ds

        print("ACI - only for test:")
        csv_path = '../../dataset/ACI2023/payload_sub_data.csv'
        ACI_ds = load_cyber(csv_path, arg.bs,
                            num_worker=arg.worker,
                            num_class=arg.k,
                            low_mem=arg.low,
                            frac=0.01,
                            label_name='Benign')
        eval_DEC('ACI', ACI_ds, output_dir)


if __name__ == '__main__':
    main()
