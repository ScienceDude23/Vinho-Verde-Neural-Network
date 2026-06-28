import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import csv
import math
import os

from collections import OrderedDict

wine_path = "winequality-white.csv"
wineq_numpy = np.loadtxt(wine_path, dtype=np.float32, delimiter=";", skiprows=1)
wineq = torch.from_numpy(wineq_numpy)

data = wineq[:, :-1]
target = wineq[:, -1].unsqueeze(1)

data_mean = data.mean(dim=0)
data_std = data.std(dim=0)
data = (data - data_mean) / data_std

n_samples = data.shape[0]
n_val = int(0.2 * n_samples)

shuffled_indices = torch.randperm(n_samples)

train_indices = shuffled_indices[:-n_val]
val_indices = shuffled_indices[-n_val:]

data_train = data[train_indices]
target_train = target[train_indices]

data_val = data[val_indices]
target_val = target[val_indices]

unique_scores, counts = torch.unique(target_train, return_counts=True)
score_to_weight = {score.item(): 1.0 / math.sqrt(count.item()) for score, count in zip(unique_scores, counts)}
weights_train = torch.tensor([score_to_weight[t.item()] for t in target_train.squeeze()]).unsqueeze(1)

class ScaledSigmoid(nn.Module):
    def forward(self, x):
        return 10 * torch.sigmoid(x)

def weighted_mse_loss(pred, target, weights):
    return (weights * (pred - target) ** 2).mean()

mse_loss = nn.MSELoss()

def training_loop(n_epochs, optimizer, model, data_train, data_val,
                target_train, target_val):
    
    train_losses = []
    val_losses = []

    best_val_loss = float('inf')
    best_state = None
    best_epoch = 0

    for epoch in range(1, n_epochs + 1):
        pred_train = model(data_train)
        loss_train = weighted_mse_loss(pred_train, target_train, weights_train)
        loss_train_unweighted = mse_loss(pred_train, target_train)

        with torch.no_grad():
            pred_val = model(data_val)
            loss_val = mse_loss(pred_val, target_val)

        if loss_val.item() < best_val_loss:
            best_val_loss = loss_val.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

        if epoch == 1 or epoch % 200 == 0:
            print(f"Epoch {epoch}, Training loss {loss_train.item():.4f},"
                f" Validation loss {loss_val.item():.4f}")
    
        train_losses.append(loss_train_unweighted.item())
        val_losses.append(loss_val.item())

    print(f"Best validation loss {best_val_loss:.4f} at epoch {best_epoch}")
    model.load_state_dict(best_state)


    return model.state_dict(), train_losses, val_losses

def predict_quality(model, chemical_values, data_mean, data_std):
    x = torch.tensor(chemical_values, dtype=torch.float32).unsqueeze(0)
    x = (x - data_mean)/data_std

    with torch.no_grad():
        pred = model(x)
    
    return pred.item()

def get_user_input():
    fields = [
        "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
        "chlorides", "free sulfur dioxide", "total sulfur dioxide",
        "density", "pH", "sulphates", "alcohol"
    ]
    values = []
    for field in fields:
        val = float(input(f"Enter {field}: "))
        values.append(val)
    return values

model = nn.Sequential(OrderedDict([
    ('hidden_linear_1', nn.Linear(11, 13)),
    ('hidden_activation_1', nn.Softplus()),
    ('hidden_linear_2', nn.Linear(13, 13)),
    ('hidden_activation_2', nn.Softplus()),
    ('output_linear', nn.Linear(13, 1)),
    ('output_activation', ScaledSigmoid())
    ]))

optimizer = optim.AdamW(
    model.parameters(), 
    lr=1e-3, 
    weight_decay=1e-4)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_FILE = os.path.join(BASE_DIR, "wine_params.pt")

if os.path.exists(WEIGHTS_FILE):
    # Load saved params, skip training
    trained_params = torch.load(WEIGHTS_FILE)
    model.load_state_dict(trained_params)
    print("Loaded saved parameters")

else:
    trained_params, train_losses, val_losses = training_loop(
        n_epochs = 2000,
        optimizer = optimizer,
        model = model,
        data_train = data_train,
        data_val = data_val,
        target_train = target_train,
        target_val = target_val)
    torch.save(trained_params, WEIGHTS_FILE)
    print("Training complete, parameters saved")

predict_quality = input("Predict wine quality? (y/n): ")
if predict_quality.lower() != 'y':
    exit()

else:
    model.eval()
    while True:
        new_wine = get_user_input()
        predicted_quality = predict_quality(model, new_wine, data_mean, data_std)
        print(f"Predicted quality: {predicted_quality:.2f}")

        again = input("Predict another wine? (y/n): ")
        if again.lower() != 'y':
            break