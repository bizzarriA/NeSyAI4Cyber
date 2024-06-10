import torch
from utils import classifier, load_benchmark
from utils.for_train import History
from torch.optim import SGD
from torch import nn
import wandb
import pandas as pd
from sklearn.metrics import accuracy_score
from torchvision import transforms

from utils import AEConv

output_dir = 'results/mnist/'

device = 'cuda' if torch.cuda.is_available() else 'cpu'



if __name__ == '__main__':
    print('begin train Classifier ...')
    try:
        ae = torch.load(f'{output_dir}/fine_tune_AE.pt', device)
    except FileNotFoundError:
        ae = AEConv().to(device)
        print(f'{output_dir}/fine_tune_AE.pt not found!')
        # exit()

    transform = transforms.Compose([
        transforms.ToTensor(),
        nn.Flatten(0)
    ])

    ds_train, ds_val, ds_test = load_benchmark('mnist', 64, root='../../dataset/data/', transform=transform, target_classes=[0,1,2,3,4,5,6])
    #load_z(output_dir+'7_40_3_XGBoost_output.csv', batch_size=32)


    n_sample, n_batch = len(ds_train.dataset), len(ds_train)
    n_batch_val = len(ds_val)
    train_loss_h, train_acc_h, val_loss_h, val_acc_h = History('min'), History('max'), History('min'), History('max')
    epochs = 1000
    model = classifier(ae.encoder, n_class=7)
    print(model)
    opt = torch.optim.Adamax(model.parameters())
    #opt = SGD(model.parameters(), 0.01, 0.9, nesterov=True)

    try:
        wandb.init(
            project="benchmark",  # Set the project where this run will be logged
            name='mnist_classifier',
        )
        is_wand = True
    except Exception:
        print("WANDB not available!", flush=True)
        is_wand = False

    for epoch in range(1, epochs + 1):
        print(f'\nEpoch {epoch}:', flush=True)
        print('-' * 10)

        model.train()
        train_loss = 0.
        train_acc = 0.
        for i, (x, labels, _) in enumerate(ds_train, 1):
            opt.zero_grad()
            x = x.to(device)
            labels = labels.to(device)
            pred = model(x)

            labels = nn.functional.one_hot(labels.to(torch.int64), num_classes=7).float().to(device)
            loss = torch.nn.functional.cross_entropy(pred, labels)
            acc = accuracy_score(labels.argmax(dim=1), pred.argmax(dim=1))

            loss.backward()
            opt.step()

            train_loss += loss.item()
            train_acc += acc
            print(f'Training: {i}/{n_batch}', end='\r')

        train_loss /= n_batch
        train_acc /= n_batch
        train_loss_h.add(train_loss)
        train_acc_h.add(train_acc)
        print(f'Training loss: {train_loss:.4f}, Training accuracy: {train_acc:.4f}', flush=True)

        # Validation
        model.eval()
        val_loss = 0.
        val_acc = 0.
        with torch.no_grad():
            for i, (x_val, labels_val, _) in enumerate(ds_val, 1):
                x_val = x_val.to(device)
                labels_val = labels_val.to(device)
                pred_val = model(x_val)
                labels_val = nn.functional.one_hot(labels_val.to(torch.int64), num_classes=7).float().to(device)
                loss_val = torch.nn.functional.cross_entropy(pred_val, labels_val)
                acc_val =  accuracy_score(labels_val.argmax(dim=1), pred_val.argmax(dim=1))
                val_loss += loss_val.item()
                val_acc += acc_val
                print(f'Validation: {i}/{n_batch_val}', end='\r')

        val_loss /= n_batch_val
        val_acc /= n_batch_val
        val_loss_h.add(val_loss)
        val_acc_h.add(val_acc)
        print(f'Validation loss: {val_loss:.4f}, Validation accuracy: {val_acc:.4f}')

        if val_loss < val_loss_h.best:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'{output_dir}/DEC_best.pt')
            print('Modello migliorato, salvato.')

        if is_wand:
            wandb.log({"train_loss": train_loss, "val_loss": val_loss, "train_acc": train_acc, "val_acc": val_acc})

    torch.save(model, f'{output_dir}/classifier.pt')

    df = pd.DataFrame(zip(range(1, epoch + 1), train_loss_h.history, train_acc_h.history, val_loss_h.history, val_acc_h.history),
                      columns=['epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy'])
    df.to_excel(f'{output_dir}/train_classifier.xlsx', index=False)

