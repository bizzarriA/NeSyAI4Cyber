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
    
          python temt_ML.py --name CICIDS2017


## Authors

* **Alice Bizzarri** - *AB* - [bizzarriA](https://github.com/bizzarriA)

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details

