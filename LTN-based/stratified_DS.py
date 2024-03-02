import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split

resamplerDS = True
save_c = False
save_df = True

# Read payload CSV
df = pd.read_csv("../dataset/Payload_data_CICIDS2017.csv")
df.drop(['ttl', 'total_len', 'protocol', 't_delta'], axis=1, inplace=True)
# class map
classes = ['BENIGN', 'Bot', 'DDoS', 'DoS GoldenEye', 'DoS Hulk', 'DoS Slowhttptest',
           'DoS slowloris', 'FTP-Patator', 'Heartbleed', 'Infiltration', 'PortScan',
           'SSH-Patator', 'Web Attack – Brute Force', 'Web Attack – Sql Injection',
           'Web Attack – XSS']
# – ï¿½
# transform string class in int
print(df.describe())
print("Value counts before sampling")
print(df['label'].value_counts())
df['label'] = df['label'].apply(lambda x: classes.index(x))

# Remove class under 1% and save it in df_c
# remove1 = [14, 13, 12, 8, 9, 1]
remove1 = [13, 10, 1, 14, 12, 8, 0]
df_c = df.loc[df['label'].isin(remove1[:-1])]
df_benign = df.loc[df['label'].isin([0])][:200000]
df = df.loc[~df['label'].isin(remove1)]

if resamplerDS:
    # ramdom sampler

    rus = RandomUnderSampler(sampling_strategy='auto', random_state=42)
    X_resampled, y_resampled = rus.fit_resample(df.drop('label', axis=1), df['label'])
    df_resampled = pd.concat([pd.DataFrame(X_resampled), pd.Series(y_resampled, name='label')], axis=1)

    tot_b = len(df_benign)
    tot_resampled = len(df_resampled)

    df_b_train, df_b_temp = train_test_split(df_benign, train_size=0.3, random_state=42, stratify=df_benign['label'])
    df_b_test, df_b_val = train_test_split(df_b_temp, test_size=0.5, random_state=42, stratify=df_b_temp['label'])

    df_train, df_temp = train_test_split(df_resampled, train_size=0.3, random_state=42, stratify=df_resampled['label'])
    df_test, df_val = train_test_split(df_temp, test_size=0.5, random_state=42, stratify=df_temp['label'])

    # Concatena i DataFrame per ottenere i set di addestramento, test e validazione finali
    df_train = pd.concat([df_train, df_b_train], axis=0)
    df_test = pd.concat([df_test, df_b_test], axis=0)
    df_val = pd.concat([df_val, df_b_val], axis=0)

print("Value counts after sampling")
print(df['label'].value_counts())
print(df_c['label'].value_counts())

## save new dataset
if save_df:
    df_train.to_csv('../dataset/payload_train_resampled.csv', index=False)
    df_test.to_csv('../dataset/payload_test_resampled.csv', index=False)
    df_val.to_csv('../dataset/payload_val_resampled.csv', index=False)
if save_c:
    df_c.to_csv('../dataset/netflow_zero_day.csv', index=False)

