# NeSyAI4Cyber - all our projects in the same place

### LTN-Based
Here we can find code for LTN-based approach, paper is now submitted to [ACM-CODASPY](https://www.codaspy.org/2024/cfp.html)
draft paper [here](https://www.overleaf.com/read/tmtjjdqsrtjq#597a94)

### CyberDS
Here we have payload-byte tools code modify to adapt also to ACI2023 dataset and have a extra column "unique_id", 
the same for both in payload and netflow .csv

### DEC-DT
Code for Deep Embedded Cluster + Decision Tree system. 
run main.py to train DEC part. 

    python main.py --name CICIDS2017 --bs 256 --pre_epoch 100 --epoch 300 --ds ../../dataset/CICIDS2017/

if you want to create DEC output file (input for DT part) with new dataset. Basically you want to apply DEC on new 
dataset without training. Copy model in your experiments results directory (results/name/)
and Run main.py with --no_train

    python main.py --name test_UNSW --ds ../../dataset/UNSW15/ --no_train

run DT_cyber.py to train and test DT part.
            
    python DT_cyber.py --name CICIDS2017

