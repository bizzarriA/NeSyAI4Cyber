import torch
from torch import nn
from torchvision import transforms as T
from torchvision.datasets import MNIST
from torch.utils.data import Dataset, IterableDataset, DataLoader

import numpy as np
import pandas as pd


class PayloadDataset(Dataset):
    def __init__(self, csv_path, batch_size=64, num_class=2, label_name='Benign', transform=None, nrows=None):
        self.csv = filter_columns(pd.read_csv(csv_path, nrows=nrows))
        self.batch_size = batch_size
        self.num_class = num_class
        self.label_name = label_name
        self.transform = transform

    def __getitem__(self, index):
        # Convert the chunk to PyTorch tensors if needed
        row = self.csv.iloc[index]
        features = torch.tensor(row.drop('label'), dtype=torch.float32)
        if self.num_class == 2:
            labels = torch.tensor(0 if row['label'] == self.label_name else 1)
            # Convert binary label to one-hot encoding
            # label = torch.tensor([label, 1 - label], dtype=torch.float32)
        else:
            labels = torch.tensor(row['label'], dtype=torch.float32)

        if self.transform:
            features = self.transform(features)

        return features, labels

    def __len__(self):
        return len(self.csv)


class PayloadIterableDataset(IterableDataset):
    def __init__(self, csv_path, batch_size=64, num_class=2, label_name='Benign', transform=None):
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.num_class = num_class
        self.label_name = label_name
        self.transform = transform

    def __iter__(self):
        chunk_iter = pd.read_csv(self.csv_path, chunksize=self.batch_size)
        for chunk in chunk_iter:
            chunk = filter_columns(chunk)
            # Convert the chunk to PyTorch tensors if needed
            features = torch.tensor(chunk.drop('label', axis=1).values, dtype=torch.float32)
            if self.num_class == 2:
                labels = torch.tensor(np.where(chunk['label'].values == self.label_name, 0, 1))
                # Convert binary label to one-hot encoding
                # labels = torch.eye(self.num_class)[labels]
            else:
                labels = torch.tensor(chunk['label'].values, dtype=torch.float32)

            if self.transform:
                features = self.transform(features)

            yield features, labels


def filter_columns(df):
    selected_columns = [col for col in df.columns if col.startswith("payload_byte_") or col == "label"]
    return df[selected_columns]


def load_cyber(csv_path, batch_size, num_worker=4, num_class=2, low_mem=True, label_name='Benign'):
    if low_mem:
        ds = PayloadIterableDataset(csv_path, batch_size=batch_size, num_class=num_class, label_name=label_name)
    else:
        ds = PayloadDataset(csv_path, batch_size=batch_size, num_class=num_class, label_name=label_name)
    ds = DataLoader(ds,
                    batch_size,
                    num_workers=num_worker,
                    pin_memory=True,
                    drop_last=True)
    return ds


def load_MNIST(batch_size, num_worker):
    t = T.Compose([T.ToTensor(),
                   nn.Flatten(0)])

    tr_ds = MNIST('mnist', True, t, download=True)
    tr_ds = [(x, torch.tensor(y)) for x, y in tr_ds]
    test_ds = MNIST('mnist', False, t, download=True)
    test_ds = [(x, torch.tensor(y)) for x, y in test_ds]

    tr_ds = DataLoader(tr_ds,
                       batch_size,
                       shuffle=True,
                       num_workers=num_worker,
                       pin_memory=True)

    test_ds = DataLoader(test_ds,
                         batch_size,
                         shuffle=False,
                         num_workers=num_worker,
                         pin_memory=True)

    return tr_ds, test_ds