# DEC-DT - Table of Contents

### Base file

- **utils/data.py**: This file is for loading and managing the dataset.
  
  - Here, I define the *PayloadDataset* class, which takes a CSV path as input and reads the dataset.
    
    - *__getitem__*: Returns the triplet x, y, unique_id.
  
  - *filter_columns(df)*: This function removes unnecessary columns from df.
  
  - *load_cyber*: Creates a *DataLoader* from *PayloadDataset*.
  
  - *load_benchamrk*: create *DataLoader* for benchmark dataset (mnist and cifar), here you can select the In-Distribution class (*target_classes*)

- **utils/for_eval.py**: This file defines some useful functions to evaluate DEC, such as accuracy and printing a confusion matrix.

- **utils/for_train.py**: This file defines some useful functions for training.
  
  - *pretrain*: Defines AE and pretrains it.
  
  - *train*: This function is for DEC training, defining three types of loss - KLDivergence, cluster loss (1/distance between centroids), and classification loss. Each loss has a weight (alpha, beta, and omega) for experimentation. For now, all are set to 1.
  
  - *History* class: A helpful class to print and save accuracy and loss during training.
  
  - *plot*: Performs the TSNE transformation on clustered validation samples and plots in 2D.
  
  - *get_initial_center*: Sets the initial centroids using KMeans.

- **utils/nn.py**: This file defines neural network components.
  
  - *AutoEncoder* class: Defines the AE for pretraining.
  
  - *Cluster* class: Defines a new nn.Module for the cluster layer.
  
  - *DEC* class: Defines the final DEC architecture, with Encoder from AE plus the Cluster layer.
  
  - *get_p*: This function defines the target distribution according to the [DEC](https://arxiv.org/pdf/1511.06335v2.pdf) original paper.

- **train.py**: This file defines the *train_DEC* function. This function sets the initial center, pretrains the AE, trains the DEC, and computes the final accuracy on the validation dataset. It saves all training metrics in the train.xlsl file and plots the cluster 2D representation on the validation dataset.

- **eval.py**: This file defines the *eval_DEC* function. This function infers DEC and saves the soft assignment of cluster $q$, the extracted features $z$, the label $y$, a flag for OOD or ID, and the *unique_id* for possible integration with NetFlow.

- **eval_ML.py**: This file contains useful functions to evaluate and print results from ML techniques used in *test_ML.py*.
  
  ### Cyber part

- **main.py**: This is the main file where you set the dataset path, WandB configurations, and initiate training and evaluation. Utilize `load_cyber` from `utils/data.py` to load the dataset. Use `train_DEC` from `train.py` to train and pretrain DEC. Employ `evaluate_DEC` from `eval.py` to evaluate DEC and produce a .csv file with predictions and extract features, which serve as input for `evaluate_ML.py`.

- **split_CICIDS2017.py**: This file takes the *CICIDS2017_payload_matched.csv* file, loads it in chunks (because it's very huge), defines the *zero days* class, subsamples the dataset, and splits it into train-val-test-zero_day. I subsampled the benign and DoS Hulk attacks because they are larger than others.

- **stats_dataset.py**: This file is only for reading the dataset and printing the number of samples for each class.

- **test_ML.py**: This file represents the second part of the project. It takes the output file of *eval_DEC* as input and applies various ML techniques, including *XGBoost*, *Decision Tree*, and [LoOP](https://www.dbs.ifi.lmu.de/Publikationen/Papers/LoOP1649.pdf). This phase is a crucial extension following the completion of the DEC phase, where the focus shifts to further analysis using traditional machine learning approaches. Please note that this function is still a work in progress, especially the last part.
  
  ### Benchmark part

- **benchmark.py**: This is the main file for benchmark test where you set the dataset path, WandB configurations, and initiate training and evaluation. Utilize `load_benchmark` from `utils/data.py` to load the dataset. Use `train_DEC` from `train.py` to train and pretrain DEC. Employ `evaluate_DEC` from `eval.py` to evaluate DEC and produce a .csv file with predictions and extract features, which serve as input for `evaluate_ML.py`.

- **ML_benchmark.py**: This file represents the second part of the project. It takes the output file of *eval_DEC* as input and applies *XGBoost*.

- **utils/benchmark_data/\*** in this directory we have all python file that define benchmark dataset, so far we hav only mnist and cifar

**INFO**: All results during training and testing are saved in the *results* directory. The argument *--name* is crucial because it is the name of the sub-directory in *results*. During the ML phase and test phase, the --name must be the same.
