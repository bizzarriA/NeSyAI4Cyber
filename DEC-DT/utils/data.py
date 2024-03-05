import torch
from torchvision import datasets
from torch.utils.data import Dataset, IterableDataset, DataLoader, random_split, ConcatDataset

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

