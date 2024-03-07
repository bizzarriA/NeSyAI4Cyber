## CICIDS2017

### Tasks:

1. **PULL form github**

2. Execute *split_CICIDS2017.py* with the ***oversample_ratio_[dos, b]*** set to $1$ (or simply comment out the subsampled part) for whole dataset (No Subsampling).

3. Run the main code, ensuring to set the parameters $\alpha$, $\beta$, and $\omega$ for the KLDivergence loss, Contrastive Loss, and Classification loss, respectively. This step is crucial for conducting an ablation study, as it helps determine the necessity of each loss component. Run docker with following CMD

```bash
python main.py --name cicids2017_a_b_w --epoch 500 --pre_epoch 500
```

### Notes:

- You can perform the pre-training (using *pre_epoch*) once and use it for all experiments if the autoencoder (AE) architecture remains the same. In such cases, copy the `results/{arg.name}/fine_tune_AE.pt` to the new experiment's results directory.

- During the DEC training, accuracy is calculated for clusters, but this does not influence the training process. DEC creates K (arg.k) clusters, which may not necessarily align with the real classes of the dataset. Accuracy is computed using linear assignment (refer to the DEC paper for details). Therefore, accuracy alone may not be a reliable metric for evaluating DEC. The true accuracy in our system is determined after performing a *Machine Learning analysis of the latent space*.

### Experiments to do:

- Run DEC (main.py) with different $\alpha, \beta, \omega$ (e.g. [1, 1, 1], [1,1, 0], [1,0,0]) and pre_epoch 100 and epoch 500 (or 1000 ?). 

- after we can use saved output file for "ML part" and some test on "latent space"


