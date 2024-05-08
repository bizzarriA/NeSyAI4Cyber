import warnings

import pandas as pd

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



def get_arg():
    # Function to parse command-line arguments using argparse
    arg = argparse.ArgumentParser()
    arg.add_argument('--name', required=True, type=str, help='Name of experiments')
    arg.add_argument('--input', required=True, type=str, help='Name of file.csv for input')
    arg.add_argument('--bs', default=32, type=int, help='batch size')
    arg.add_argument('--epoch', type=int, default=200, help='epochs for train DEC')
    arg.add_argument('--worker', default=4, type=int, help='num of workers')
    arg.add_argument('--dir', default='./', type=str, help="project dir")
    arg = arg.parse_args()
    return arg



arg = get_arg()

output_dir = arg.dir + 'results/' + arg.name
device = 'cuda' if torch.cuda.is_available() else 'cpu'

if not os.path.exists(arg.dir + 'results/'):
    os.makedirs(arg.dir + 'results/', exist_ok=True)

if not os.path.exists(output_dir):
    os.makedirs(output_dir, exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    nn.Flatten(0)
])

X = pd.read_csv(f"{output_dir}/{arg.input}")
