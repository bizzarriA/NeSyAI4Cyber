# DEC-DT - table of contents

- **main.py** - This is the main file, here set the dataset path, wandb and start train and evaluation. Use *load_cyber* from *utils/data.py* to load dataset. Use *train_DEC* from *train.py* to train and pretrain DEC. Use *evaluate_DEC* from *evaluate.py* to evaluate DEC and produce .csv file with prediction and extract features, the input for *evaluate_ML.py*.

- **utils/data.py** This file is for loadine and manege dataset. 
  
  - Here I define *PayloadDataset* class. This class take csv path as input and read the dataset. 
    
    - *\_\_getitem\_\_*:   return the triplette x, y, unique_id. 
  
  - *filter_columns(df)* this function remove useless column from df.
  
  - *load_cyber*: create *DataLoader* from *PayloadDataset*

- **utils/for_eval.py** this file define some usefull function to evaluate DEC, such as accuracy and print confusion matrix.

- **utils/for_train.py** this file define some useful function for training.
  
  - *pretrain* this function define AE and pretrain it
  
  - *train* this function is for DEC train, define 3 typo of loss, KLDivergence, loss cluster (1/distance between centroids) and classification loss, each loss have a weight (alpha, beta and omega) to do some experiments about it. For now is always all set at 1.
  
  - class *History* is a helpfull class to print and save acc and loss during the training.
  
  - *plot* do the TSNE trasformation on clustered validation sample and plottin in 2D 
  
  - *get_initial_center* set the initial centroids using KMeans.

- **utils/nn.py** this file define nn
  
  - *AutoEncoder* class, define the AE for pretrain
  
  - *Cluster* class, define new nn.Module for cluster layer.
  
  - *DEC* class, define final DEC architecture, with Encoder from AE plus Cluster layer.
  
  - *get_p*, this function define the target distribution according with [DEC](https://arxiv.org/pdf/1511.06335v2.pdf) origianl paper.

- **train.py**, this file define the *train_DEC* function. This function set the initial center, pretrain the AE, train the DEC, and compute the final accuracy on val ds, save all training metrics in train.xlsl file and plot the cluster 2d rapresentation on val dataset.

- **eval.py** this file define *eval_DEC* function. this function infer DEC and save on csv the soft assignment of cluster $q$, the feature extracted $z$, the label $y$, a fleg for OOD or ID, and the *unique_id* for possible integration with NetFlow.

- **split_CICIDS2017.py** this filetake the *CICIDS2017_payload_matched.csv* file, load it in chunck (becouse very huge), define the *zero days* class, subsampled the dataset and split into train-val-test-zero_day. I subsampled the benign and Dos Hulk attack because is bigger than other.

- **stats_dataset.py** this file is only for read the dataset and print the number of sample for each class.

- **test_ML.py** this file is for *"second part"* of system, take the output file of *eval_DEC* as input and apply some ML techniques, such as *XGBoost*, *Decision Tree* and [LoOP](https://www.dbs.ifi.lmu.de/Publikationen/Papers/LoOP1649.pdf), this function is still *work in progress*, expecially the last.

- **eval_ML.py** this file contains usefull function to evaluate and print results from ML techniques used in *test_ML.py*

- 

    
