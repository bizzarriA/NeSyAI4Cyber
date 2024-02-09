import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix
import numpy as np

import torch

from matplotlib import pyplot as plt
from sklearn.manifold import TSNE

def accuracy(model, ds, device, OOD_ds=None):
    truth, pred_cluster = [], []
    model.eval()
    with torch.no_grad():
        for x, y in ds:
            x = x.to(device)
            truth.append(y)
            q = model(x)
            pred_cluster.append(q.max(1)[1].cpu())
        if OOD_ds:
            for x, y in OOD_ds:
                x = x.to(device)
                truth.append(torch.full(y.shape, 2))
                q = model(x)
                pred_cluster.append(q.max(1)[1].cpu())

    confusion_m = confusion_matrix(torch.cat(truth).numpy(), torch.cat(pred_cluster).numpy())
    acc_cluster = (confusion_m[0, 0] + confusion_m[1, 1]) / confusion_m.sum()

    return acc_cluster

