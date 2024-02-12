# Supervised Deep Embedding for Clustering with Decision Tree classifier (DEC-DT)

This project use [DEC](https://arxiv.org/abs/1511.06335) on input image (or payload-byte) and extract k cluster with 
n-dimension, and finally apply Decision Tree over this n-features to classify samples and detect OOD samples.

## Prerequisites

install dipendencies listed in require.txt file


## Usage

 - run main.py to train DEC part. (use --no_train flag for only test with new dataset) --name is the name of 
   experiments (see next section) and the output directory

          python main.py --name CICIDS2017 --bs 256 --pre_epoch 100 --epoch 300 --ds ../../dataset/CICIDS2017/

          python main.py --name UNSW --ds ../../dataset/UNSW15/ --no_train
 - run DT_cyber.py to train and test DT part.
    
          python DT.py --name CICIDS2017


## Benchmark Tests

1. Train a Neural Network model with ONLY the **in-distribution** training dataset.
2. Use these datasets as benchmarks: train DEC and DT on examples **in-distribution** and test the whole system on 
   examples **out-of-distribution**

| Experiment Name | In-Distribution        | Out-of-Distribution     |
|:----------------|:-----------------------|:------------------------|
| cifar10         | cifar-10               | cifar-100               |
| MNIST           | mnist                  | roman-numeral           |
| roman           | roman-numeral          | mnist                   |
| faschion        | fashion-mnist          | mnist                   |
| CICIDS2017      | CICIDS2017 (9 attacks) | CICIDS2017 (6 Zero-day) |
| ACI             | CICIDS2017 (9 attacks) | ACI2023                 |
| UNSW            | CICIDS2017 (9 attacks) | UNSW15                  |

### Note

1. For last 2 Experiment only test is avaible, so first it necessarily train with CICIDS2017.

         python main.py --name CICIDS2017 --bs 256 --pre_epoch 100 --epoch 300 --ds ../../dataset/CICIDS2017/
         python main.py --name UNSW --ds ../../dataset/UNSW15/ --no_train
         python DT.py --name UNSW 

2. To test all cyber with a little retraining of the DT part, start by running main.py with CICIDS2017, ACI2023, 
and UNSW15. Then, move the results to the same directory and use the directory name as --name.
3. For 'MNIST', 'faschion', 'cifar10', 'roman' we use only Decision Tree to OOD detection.  There is no point in trying 
to classify OOD examples because they have completely different classes.

## Next sreps

1. test on [MVTech dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
2. write paper

## Authors

* **Alice Bizzarri** - *AB* - [bizzarriA](https://github.com/bizzarriA)

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details

