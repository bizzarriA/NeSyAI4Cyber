from imblearn.under_sampling import RandomUnderSampler
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

from functions.pipeline import pipeline

out_dir = "dataset/ACI2023"
Dataset_name = "ACI2023"
processed_csv_file = "dataset/ACI2023/merged_data.csv"
in_dir = 'data/PCAP_ACI'

# df = pipeline(in_dir, out_dir, Dataset_name, processed_csv_file)
df = pd.read_csv('dataset/ACI2023/CICIDS_final_cleaned_pcap.csv')

# dict: = {
#     "Benign": 2130216,
#     "Port Scan": 576792,
#     "Dictionary Attack": 365645,
#     "ARP Spoofing": 292903,
#     "Ping Sweep": 265563,
#     "SYN Flood": 211068,
#     "DNS Flood": 167488,
#     "Slowloris": 87643,
#     "OS Scan": 62332,
#     "ICMP Flood": 42636,
#     "UDP Flood": 37866,
#     "Vulnerability Scan": 14571,
#     "Host Discovery": 5709,
# }

print(df.attack_cat.value_counts())


# rus = RandomUnderSampler(random_state=42, sampling_strategy=dict)
X_res, y_res = df.loc[:, df.columns != "attack_cat"], df.loc[:, "attack_cat"] # rus.fit_resample(df.loc[:, df.columns != "label"], df.loc[:, "label"]) # df.loc[:, df.columns != "attack_cat"], df.loc[:, "attack_cat"]
X_res["label"] = y_res
df = X_res
del X_res, y_res

print(df.attack_cat.value_counts())

X = [np.array(bytearray.fromhex(y)) for y in df["payload"].to_numpy()]

for x in X:
    x.resize(1500, refcheck=False)

X = np.row_stack(X)

le = LabelEncoder()
name = []
for x in range(1, 1501):
    name.append("payload_byte_" + str(x))
final = pd.DataFrame(X, columns=name)
final[["unique_id","sttl", "total_len", "t_delta"]] = df.loc[:, ["unique_id","sttl", "total_len", "t_delta"]]
final["protocol_m"] = le.fit_transform(df["protocol_m"])

# Re-order the columns to move payload to the end
cols = final.columns.tolist()
cols = cols[-5:] + cols[:-5]
final = final[cols]
final["label"] = df['attack_cat']

final.to_csv(out_dir + f"/{Dataset_name}_converted_data.csv", index=False)
