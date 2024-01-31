import logging
import os
from datetime import datetime, timedelta
import traceback

import pandas as pd
import scapy.all as sc
import scapy


CICIDS_csv = "./dataset/CICIoT2023_preprocess.csv"

base_dir = './dataset/CICIoT2023_csv/'
csvs = os.listdir(base_dir)

df_flow = pd.read_csv(base_dir + csvs[0])

for c in csvs[1:]:
    df = pd.read_csv(base_dir + c)
    df_flow = pd.concat(df_flow, df)

df_flow = df_flow[
    [
        "Timestamp",
        "Flow Duration",
        "Source IP",
        "Source Port",
        "Destination IP",
        "Destination Port",
        "Protocol",
        "Label",
    ]
]
df_flow.rename(
    columns={
        "Timestamp": "stime",
        "Flow Duration": "duration",
        "Source IP": "srcip",
        "Source Port": "sport",
        "Destination IP": "dstip",
        "Destination Port": "dsport",
        "Protocol": "protocol_m",
        "Label": "label",
    },
    inplace=True,
)

# Record the resolution for later matching
df_flow.loc[df_flow.stime.str.count(":") == 1, "offset"] = 60
df_flow.loc[df_flow.stime.str.count(":") == 2, "offset"] = 1

df_flow["stime"] = df_flow["stime"].apply(
    lambda x: (datetime.strptime(x + " -0300", "%d/%m/%Y %H:%M %z"))
    if x.count(":") == 1
    else (datetime.strptime(x + " -0300", "%d/%m/%Y %H:%M:%S %z"))
)

# Timestamps are listed 3/7/2017 2:55, without AM/PM indicators, so any time between 1 and 7 AM ADT (4 and 11 AM UTC) are actually PM
# Datetime was instantiated with timezone info, so .hour is already in the -0300 timezone
df_flow["stime"] = df_flow["stime"].apply(
    lambda x: int((x + timedelta(hours=12)).timestamp()) if (x.hour >= 1) & (x.hour <= 7) else int(x.timestamp())
)
df_flow = df_flow.sort_values(by="stime")

df_flow["protocol_m"] = df_flow["protocol_m"].astype(str)
df_flow["protocol_m"] = df_flow["protocol_m"].apply(lambda x: x.replace("6.0", "tcp"))
df_flow["protocol_m"] = df_flow["protocol_m"].apply(lambda x: x.replace("17.0", "udp"))
df_flow["protocol_m"] = df_flow["protocol_m"].apply(lambda x: x.replace("0.0", "other"))
df_flow.rename(columns={"stime": "stime_flow"}, inplace=True)
df_flow["unique_id"] = range(1, len(df_flow) + 1)
df_flow.to_csv("CICIDS2017_netflow_final.csv", index=False)
