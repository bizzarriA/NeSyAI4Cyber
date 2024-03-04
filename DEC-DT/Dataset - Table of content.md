# Dataset - Table of content



#### ACI2023:

- **merged_data.csv** The originale netflow csv file are splitted, this is merged of these csv

- **ACI2023_converted_data.csv** 

- **payload_sub_data.csv** this is a subsampled csv from **ACI2023_converted_data.csv** to simple test

- **lebelled_pcap_file** oìin this directory there are labelled pcap file before mearging and last preprocessing step of payload pipeline (maybe we can delate becouse we just have **ACI2023_converted_data**)

#### CICIDS2017

- **CICIDS2017_netflow_matched.csv**, this is netflow dataset with *unique_id* column after apply paylpad pipline 

- **CICIDS2017_payload_matched.csv**, this is payload dataset with *unique_id* column after apply paylpad pipline

- **CICIDS2017_preprocessed.csv**, this is old netflow dataset without *unique_id* column from Farrukh google drive

- **payload_[test-train-val].csv**, these are test-train-val split of **CICIDS2017_payload_matched.csv** for training 

- **zero_day.csv** this is the zero-day attack of **CICIDS2017_payload_matched.csv** here we have only **SSH-patator**, **FTP-patator**, **Infiltration**, **DoS GoldenEye**, **DoS slowloris** and **DDoS** according with ***Safeguarding Network Intrusion Detection Models from Zero-day Attacks and Concept Drift*** 

- **payload_[test-train-val]_resampled.csv**, these are test-train-val split of Farrukh payload file, with farrukh subsampled and without *unique-id*

- **zero_day_resampled.csv**, this is the zero-day attack of of Farrukh payload file, with farrukh subsampled and without *unique-id*, here we have only **Heartbleed Brute Force (Web Attack) XSS (Web Attack)  Bot  PortScan Sql Injection (Web Attack)**.

#### CICIoT2023

Contain the Pcap and csv file downloaded from official website without preprocessing.

#### Payload_data_UNSW.csv

This is the .csv file of pyaload UNSW-NB15 from farrukh google drive.




