import torch
from torch.utils.data import Dataset, DataLoader, random_split
from .benchmark_data import ADCIFAR10, ADMNIST

import numpy as np
import pandas as pd

class PayloadDataset(Dataset):
    def __init__(self,  csv_path, batch_size=64, transform=None):
        self.csv = filter_columns(pd.read_csv(csv_path))
        self.batch_size = batch_size
        self.transform = transform
        self.name = csv_path.split('/')[-1]

    def __getitem__(self, index):
        row = self.csv.iloc[index]
        try:
            features = torch.tensor(row.drop(['label', 'unique_id']), dtype=torch.float32) / 255.
            unique_id = torch.tensor(row['unique_id'])
        except Exception:
            features = torch.tensor(row.drop('label'), dtype=torch.float32) / 255.
            unique_id = 0
        try:
            labels = torch.tensor(row['label'], dtype=torch.int)
        except TypeError:
            labels = torch.tensor(0 if row['label'] == 'normal' else 1)

        if self.transform:
            features = self.transform(features)

        return features, labels, unique_id

    def __len__(self):
        return len(self.csv)

class DataFromDF(Dataset):
    def __init__(self,  csv_path, train=True, transform=None):
        self.csv = pd.read_csv(csv_path)
        self.transform = transform
        self.data = []
        self.labels = []
        for _, row in self.csv.iterrows():
            if row['OOD'] == 0:
                self.data.append(torch.tensor(row[[f"f_{i}" for i in range(10)]], dtype=torch.float32))
                self.labels.append(torch.tensor(row['real_label'], dtype=torch.int))

    def __getitem__(self, idx):
        img = self.data[idx]
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]

        return img, label

    def __len__(self):
        return len(self.labels)

def filter_columns(df):
    selected_columns = [col for col in df.columns if col.startswith("payload_byte_") or col == "label" or col == 'unique_id']
    df = df[selected_columns]

    return df


def load_cyber(csv_path, batch_size, num_worker=4):

    ds = PayloadDataset(csv_path, batch_size=batch_size)
    ds = DataLoader(ds,
                    batch_size,
                    num_workers=num_worker,
                    pin_memory=True,
                    drop_last=True)
    return ds


### Benchmark

DS_CHOICES = {  # list of implemented datasets (most can also be used as OE)
    'cifar10': {
        'class': ADCIFAR10, 'default_size': 32, 'no_classes': 10,
        'str_labels': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
    },
    'mnist': {
        'class': ADMNIST, 'default_size': 28, 'no_classes': 10,
        'str_labels': [
          "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"
        ]
    },

}


def load_benchmark(name, batch_size, root='../dataset/data', num_worker=4, target_classes=[0, 1], transform=None):
    assert name in DS_CHOICES, f'{name} is not in {DS_CHOICES}'
    ds_train = DS_CHOICES[name]['class'](root, train=True, transform=transform,
                                         target_classes=target_classes)
    ds_test = DS_CHOICES[name]['class'](root, train=False, transform=transform,
                                        target_classes=target_classes)
    n_train = int(len(ds_train) * 0.9)
    n_val = len(ds_train) - n_train
    # ds_test = ConcatDataset([ds_test, ds_train])
    ds_train, ds_val = random_split(ds_train, [n_train, n_val])
    ds_train = DataLoader(ds_train,
                          batch_size,
                          shuffle=True,
                          num_workers=num_worker,
                          # drop_last=True
                          )
    ds_val = DataLoader(ds_val,
                        batch_size,
                        shuffle=True,
                        num_workers=num_worker,
                        # drop_last=True
                        )
    ds_test = DataLoader(ds_test,
                         batch_size,
                         num_workers=num_worker,
                         # drop_last=True
                         )
    return ds_train, ds_val, ds_test


def load_z(path, batch_size, num_worker=2, transform=None):
    ds = DataFromDF(path, transform)
    n_train = int(len(ds) * 0.7)
    n_val = int(len(ds) * 0.1)
    n_test = len(ds) - n_train - n_val
    ds_train, ds_val, ds_test = random_split(ds, [n_train, n_val, n_test])
    ds_train = DataLoader(ds_train,
                          batch_size,
                          num_workers=num_worker,
                          # drop_last=True
                          )
    ds_val = DataLoader(ds_val,
                        batch_size,
                        num_workers=num_worker,
                        # drop_last=True
                        )
    ds_test = DataLoader(ds_test,
                         batch_size,
                         num_workers=num_worker,
                         # drop_last=True
                         )
    return ds_train, ds_val, ds_test
