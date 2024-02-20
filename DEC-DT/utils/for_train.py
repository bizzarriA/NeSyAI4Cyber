from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from matplotlib import pyplot as plt
import pandas as pd

import torch
from torch import nn
from torch.nn import Parameter

from .nn import get_p
from .for_eval import accuracy
import numpy as np
from scipy.optimize import linear_sum_assignment


DATA_PLOT = None


def normalize(X):
    return torch.exp(1-X)

def set_data_plot(tr_ds, test_ds, device):
    global DATA_PLOT

    # select 100 sample per class
    tr_x, tr_y = [], []
    count = torch.zeros(10, dtype=torch.int)
    for batch in tr_ds:
        for data, label in zip(*batch):
            if count[label] < 100:
                tr_x.append(data[None])
                tr_y.append(label[None])
            count[label] += 1
    tr_x, tr_y = torch.cat(tr_x).to(device), torch.cat(tr_y).to(device)

    # select 100 sample per class
    test_x, test_y = [], []
    count = torch.zeros(10, dtype=torch.int)
    if test_ds:
        for batch in test_ds:
            for data, label in zip(*batch):
                if count[label] < 100:
                    test_x.append(data[None])
                    test_y.append(label[None])
                count[label] += 1
        test_x, test_y = torch.cat(test_x).to(device), torch.cat(test_y).to(device)

    DATA_PLOT = {'train': (tr_x, tr_y),
                 'test': (test_x, test_y)}


def get_initial_center(model, ds, device, n_cluster):
    # fit
    print('\nbegin fit kmeans++ to get initial cluster centroids ...')

    model.eval()
    with torch.no_grad():
        feature = []
        for x, _ in ds:
            x = x.to(device)
            feature.append(model.encoder(x).cpu())

    kmeans = KMeans(n_cluster).fit(torch.cat(feature).numpy())
    center = Parameter(torch.tensor(kmeans.cluster_centers_,
                                    device=device,
                                    dtype=torch.float))

    return center


def pretrain(model, opt, ds, device, epochs, save_dir):
    print('begin train AutoEncoder ...')

    loss_fn = nn.MSELoss()
    n_sample, n_batch = len(ds.dataset), len(ds)
    model.train()
    loss_h = History('min')

    # fine-tune
    for epoch in range(1, epochs + 1):
        print(f'\nEpoch {epoch}:')
        print('-' * 10)
        loss = 0.
        for i, (x, y) in enumerate(ds, 1):
            opt.zero_grad()
            x = x.to(device)
            _, gen = model(x)
            batch_loss = loss_fn(x, gen)
            batch_loss.backward()
            opt.step()
            loss += batch_loss * y.numel()
            print(f'{i}/{n_batch}', end='\r')

        loss /= n_sample
        loss_h.add(loss)
        if loss_h.better:
            torch.save(model, f'{save_dir}/fine_tune_AE.pt')
        if epoch % 5 == 0:
            plot_rec(model, x, save_dir, epoch)
        print(f'loss : {loss.item():.4f}  min loss : {loss_h.best.item():.4f}')
        print(f'lr: {opt.param_groups[0]["lr"]}')


def train(model, opt, ds, device, epochs, save_dir):
    print('begin train DEC ...')

    loss_fn_kld = nn.KLDivLoss(reduction='batchmean')
    n_sample, n_batch = len(ds.dataset), len(ds)
    loss_h, acc_cluster_h = History('min'), History('max')

    for epoch in range(1, epochs + 1):
        print(f'\nEpoch {epoch}:')
        print('-' * 10)
        model.train()
        closs = 0.
        kloss = 0.
        clusterloss = 0.
        for i, (x, y) in enumerate(ds, 1):
            opt.zero_grad()
            x = x.to(device)
            y = y.to(device)
            q = model(x)
            loss_kld = loss_fn_kld(q.log(), get_p(q))
            centroids = model.cluster.center
            num_clusters = len(centroids)
            centroid_distances = torch.sum(torch.cdist(centroids, centroids, p=num_clusters))/(num_clusters*(num_clusters - 1))
            loss_cluster = 1/centroid_distances
            y = nn.functional.one_hot(y, num_classes=num_clusters).float()
            predictions_classes = torch.argmax(q, dim=1)

            # Calcola la matrice di confusione
            conf_matrix = torch.zeros(num_clusters, num_clusters, dtype=torch.int64)
            # Aggiorna la matrice di confusione
            for i in range(len(y)):
                true_class = y[i]
                predicted_class = predictions_classes[i]
                conf_matrix[true_class, predicted_class] += 1
            _, col_idx = linear_sum_assignment(conf_matrix, maximize=True)
            acc = np.trace(conf_matrix[:, col_idx]) / conf_matrix.sum()
            loss_cls = 0.1 * torch.nn.functional.cross_entropy(y, q)
            batch_loss = loss_cls + loss_kld + loss_cluster
            batch_loss.backward()
            opt.step()
            closs += loss_cls
            kloss += loss_kld
            clusterloss += loss_cluster
            print(f'{i}/{n_batch}', end='\r')

        loss = closs + kloss + clusterloss
        loss /= n_batch
        loss_h.add(loss)
        if loss_h.better:
            torch.save(model, f'{save_dir}/DEC.pt')
        print(f'loss : {loss:.4f}  min loss : {loss_h.best:.4f} = ')
        print(f'class loss : {closs/n_batch:.4f} + \n'
              f'KL loss : {kloss/n_batch:.4f} + \n'
              f'cluster Loss: {clusterloss/n_batch:.4f}')

        acc_cluster = accuracy(model, ds, device)
        acc_cluster_h.add(acc_cluster)
        print(f'acc cluster : {acc_cluster:.4f}  max acc : {acc_cluster_h.best:.4f}')
        print(f'lr: {opt.param_groups[0]["lr"]}')

        if epoch % 5 == 0:
            plot(model, save_dir, 'train', epoch)

    df = pd.DataFrame(zip(range(1, epoch + 1), loss_h.history, acc_cluster_h.history), columns=['epoch', 'loss', 'acc_cluster'])
    df.to_excel(f'{save_dir}/train.xlsx', index=False)


class History:
    def __init__(self, target='min'):
        self.value = None
        self.best = float('inf') if target == 'min' else 0.
        self.n_no_better = 0
        self.better = False
        self.target = target
        self.history = []
        self._check(target)

    def add(self, value):
        if self.target == 'min' and value < self.best:
            self.best = value
            self.n_no_better = 0
            self.better = True
        elif self.target == 'max' and value > self.best:
            self.best = value
            self.n_no_better = 0
            self.better = True
        else:
            self.n_no_better += 1
            self.better = False

        self.value = value
        self.history.append(value)

    def _check(self, target):
        if target not in {'min', 'max'}:
            raise ValueError('target only allow "max" or "min" !')


def plot(model, save_dir, target='train', epoch=None):
    assert target in {'train', 'test'}
    assert len(DATA_PLOT[target]) > 0
    print('plotting ...')

    model.eval()
    with torch.no_grad():
        feature = model.encoder(DATA_PLOT[target][0])
        pred = model.cluster(feature).max(1)[1].cpu().numpy()

    feature_2D = TSNE(2).fit_transform(feature.cpu().numpy())
    plt.scatter(feature_2D[:, 0], feature_2D[:, 1], 4, pred, cmap='Paired')
    if epoch is None:
        plt.title(f'Test data')
        plt.savefig(f'{save_dir}/test.png')
    else:
        plt.title(f'Epoch: {epoch}')
        plt.savefig(f'{save_dir}/epoch_{epoch}.png')
    plt.close()
    if epoch is None:
        plt.scatter(feature_2D[:, 0], feature_2D[:, 1], 16, DATA_PLOT[target][1].cpu().numpy(), cmap='Paired')
        plt.title(f'Test data real label')
        plt.savefig(f'{save_dir}/test_real_label.png')
        plt.close()

def plot_rec(model, original, save_dir, epoch):
    with torch.no_grad():
        _, rec = model(original)

    for i in range(min(5, len(original))):
        original_img = original[i][0].cpu().numpy()
        reconstructed_img = rec[i][0].cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(original_img, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(reconstructed_img, cmap='gray')
        axes[1].set_title('Reconstructed Image')
        axes[1].axis('off')

        plt.savefig(f'{save_dir}/rec_epoch_{epoch}.png')
        plt.close()