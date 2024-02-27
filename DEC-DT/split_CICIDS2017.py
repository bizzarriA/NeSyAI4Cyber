import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
# Read the dataset in chunks
file_path = 'dataset/CICIDS2017/CICIDS2017_payload_matched.csv'
chunk_size = 100000
nchunk = 6647756//chunk_size + 1
chunks = pd.read_csv(file_path, chunksize=chunk_size)

# Initialize DataFrames for training, validation, test, and OOD
train_data = pd.DataFrame()
val_data = pd.DataFrame()
test_data = pd.DataFrame()
ood_data = pd.DataFrame()

# Specify classes to exclude from training and OOD test
classes = ['BENIGN',
           'Bot',
           'DDoS',                          # DT train
           'DoS GoldenEye',                 # DT train
           'DoS Hulk',
           'DoS Slowhttptest',
           'DoS slowloris',                 # DT train
           'FTP-Patator',                   # ood
           'Heartbleed',
           'Infiltration',                  # ood
           'PortScan',
           'SSH-Patator',                   # ood
           'Web Attack – Brute Force',
           'Web Attack – Sql Injection',
           'Web Attack – XSS']
ood_classes = [11, 9, 7, 6, 3, 2]
# Process chunks and split the data
for i, chunk in enumerate(chunks):
    print(f"{i}/{nchunk}", end='\r')
    # Exclude OOD from training and test
    chunk['label'] = chunk['label'].apply(lambda x: classes.index(x))
    ood_chunk = chunk[chunk['label'].isin(ood_classes)]
    id_chunk = chunk[~chunk['label'].isin(ood_classes)]
    if len(id_chunk) > 0:
        # Split into training, validation, test
        train_chunk, test_chunk = train_test_split(id_chunk, test_size=0.3, random_state=42, stratify=id_chunk.label)
        train_chunk, val_chunk = train_test_split(train_chunk, test_size=0.2, random_state=42, stratify=train_chunk.label)

        # Concatenate chunks to respective DataFrames
        train_data = pd.concat([train_data, train_chunk], ignore_index=True)
        val_data = pd.concat([val_data, val_chunk], ignore_index=True)
        test_data = pd.concat([test_data, test_chunk], ignore_index=True)
    ood_data = pd.concat([ood_data, ood_chunk], ignore_index=True)

train_data = train_data.sample(frac=1, random_state=42)
train_data.to_csv('dataset/CICIDS2017/payload_train.csv')
test_data.to_csv('dataset/CICIDS2017/payload_test.csv')
val_data.to_csv('dataset/CICIDS2017/payload_val.csv')
ood_data.to_csv('dataset/CICIDS2017/zero_day.csv')
