import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler

# Read the dataset in chunks
file_path = '../../dataset/CICIDS2017/CICIDS2017_payload_matched.csv'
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

df = pd.read_csv(file_path)
dict = {
    "BENIGN": 134165,
    "DoS Hulk": 41283,
    "DDoS": 618544,
    "SSH-Patator": 181147,
    "FTP-Patator": 110636,
    "Infiltration": 41725,
    "Heartbleed": 41283,
    "DoS GoldenEye": 34293,
    "Web Attack – Brute Force": 28920,
    "DoS slowloris": 20877,
    "DoS Slowhttptest": 9778,
    "Web Attack – XSS": 6767,
    "Bot": 5143,
    "PortScan": 946,
    "Web Attack – Sql Injection": 45,
}
ood_classes = [11, 9, 7, 6, 3, 2]
rus = RandomUnderSampler(random_state=42, sampling_strategy=dict)
X_res, y_res = rus.fit_resample(df.loc[:, df.columns != "label"], df.loc[:, "label"])
X_res["attack_cat"] = y_res
df_reduced = X_res
df_reduced['label'] = df_reduced['label'].apply(lambda x: classes.index(x))
ood_data = df_reduced[df_reduced['label'].isin(ood_classes)]
id_df = df_reduced[~df_reduced['label'].isin(ood_classes)]

# Split into training, validation, test
train_data, test_data = train_test_split(id_df, test_size=0.3, random_state=42, stratify=id_df.label)
train_data, val_data = train_test_split(train_data, test_size=0.2, random_state=42,
                                          stratify=train_data.label)


train_data = train_data.sample(frac=1, random_state=42)
train_data.to_csv('dataset/CICIDS2017/payload_train.csv')
test_data.to_csv('dataset/CICIDS2017/payload_test.csv')
val_data.to_csv('dataset/CICIDS2017/payload_val.csv')
ood_data.to_csv('dataset/CICIDS2017/zero_day.csv')
