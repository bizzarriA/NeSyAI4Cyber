import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
import sys

sys.stdout = open('out.txt','w')
sys.stderr = open('error.txt', 'w')

output_file = "./dataset/CICIoT2023_preprocess.csv"

base_dir = './dataset/CICIoT2023_csv/'
csvs = os.listdir(base_dir)

df = pd.read_csv(base_dir + csvs[0])

for c in csvs[1:]:
    temp = pd.read_csv(base_dir + c)
    df = pd.concat([df, temp], ignore_index=True)

print(df.shape)
print(df.columns)

df.columns = df.columns.str.strip()
## Duplicate Column; Removal

print(df.shape)

# df = df.drop(df[pd.isnull(df["Flow ID"])].index)
# print(df.shape)


df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)
print(df.shape)

df.drop_duplicates(inplace=True)

print(df.label.unique())

plt.figure(figsize=(15, 10))

attack = (
'DDoS-SynonymousIP_Flood', 'DDoS-SYN_Flood', 'Mirai-greeth_flood',
 'DDoS-ICMP_Flood', 'DDoS-RSTFINFlood', 'DoS-UDP_Flood', 'DDoS-UDP_Flood',
 'DDoS-TCP_Flood', 'DoS-TCP_Flood', 'Mirai-udpplain',
 'DDoS-UDP_Fragmentation', 'DoS-SYN_Flood', 'DDoS-PSHACK_Flood',
 'MITM-ArpSpoofing', 'Mirai-greip_flood', 'DDoS-ICMP_Fragmentation',
 'DNS_Spoofing', 'DDoS-ACK_Fragmentation', 'Recon-HostDiscovery',
 'Recon-OSScan', 'BenignTraffic', 'Recon-PortScan', 'DictionaryBruteForce',
 'DoS-HTTP_Flood', 'DDoS-HTTP_Flood', 'VulnerabilityScan', 'DDoS-SlowLoris',
 'CommandInjection', 'SqlInjection', 'XSS', 'Uploading_Attack',
 'Backdoor_Malware', 'BrowserHijacking', 'Recon-PingSweep'
        )
y_pos = np.arange(len(attack))
amount = df["label"].value_counts()
plt.barh(y_pos, amount, align="center", color="#a3c1ad")
plt.yticks(y_pos, attack, fontsize=16)
plt.title("Distribution of different types of attacks in the dataset", fontsize=16)
plt.xlabel("Number of occurences", fontsize=18)
plt.ylabel("Attack types", fontsize=16)
for i, v in enumerate(amount):
    plt.text(v + 3, i - 0.1, str(v))

plt.savefig('attacks_dist.png')

Path(output_file).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

df_p = pd.read_csv(output_file)

print(df_p.label.value_counts())







