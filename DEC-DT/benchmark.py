import warnings

# Ignore warnings for cleaner output
warnings.filterwarnings("ignore")
import argparse

import os
import sys

import torch
from torch import nn
from torchvision import transforms

import wandb

from utils import load_benchmark
from train import train_DEC
from eval import eval_DEC


def get_arg():
    # Function to parse command-line arguments using argparse
    arg = argparse.ArgumentParser()
    arg.add_argument('--name', required=True, type=str, help='Name of experiments')
    arg.add_argument('--bs', default=32, type=int, help='batch size')
    arg.add_argument('--pre_epoch', default=100, type=int, help='epochs for train Autoencoder')
    arg.add_argument('--epoch', type=int, default=200, help='epochs for train DEC')
    arg.add_argument('-k', type=int, default=5, help='num of clusters')
    arg.add_argument('--worker', default=4, type=int, help='num of workers')
    arg.add_argument('--dir', default='./', type=str, help="project dir")
    arg.add_argument('--dataset', default='dataset/', type=str, help="Dataset Dir")
    arg.add_argument('--no_train', action='store_true')
    arg = arg.parse_args()
    return arg


def main():
    arg = get_arg()

    output_dir = arg.dir + 'results/' + arg.name
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not os.path.exists(arg.dir + 'results/'):
        os.makedirs(arg.dir + 'results/', exist_ok=True)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    print(f"{arg.name} test for pretrain: {arg.pre_epoch} epochs and train: {arg.epoch} epochs")
    transform = transforms.Compose([
        transforms.ToTensor(),
        nn.Flatten(0)
    ])
    tr_ds, val_ds, test_ds = load_benchmark(arg.name, arg.bs, root='../../dataset/data/', transform=transform, num_worker=arg.worker, target_classes=[0,1,2,3,4,5,6])
    print("N sample of training dataset:", len(tr_ds.dataset))
    print("N sample of validation dataset:", len(val_ds.dataset))
    #sys.path.append('../anomaly-detection-mvtec')
    if not arg.no_train:
        try:
            wandb.init(
                project="benchmark",  # Set the project where this run will be logged
                name=arg.name,
            )
            is_wand = True
        except Exception:
            print("WANDB not available!", flush=True)
            is_wand = False
        # is_wand = False

        train_DEC(arg, tr_ds, val_ds, device, output_dir, is_wandb=is_wand, n_input=784)

        if is_wand:
            wandb.finish()

        del tr_ds  # Free up memory

    # evaluate test set and zero days. it produces the input file for next step (ML step)
    eval_DEC(arg.name, test_ds, output_dir, test_ds=val_ds)

    del test_ds, val_ds  # Free up memory


if __name__ == '__main__':
    main()
