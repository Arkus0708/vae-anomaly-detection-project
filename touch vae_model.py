

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


data = load_breast_cancer()
X = data.data
y = data.target

anomaly_label = 0  

X_normal = X[y != anomaly_label]
X_anomaly = X[y == anomaly_label]


scaler = StandardScaler()
X_normal = scaler.fit_transform(X_normal)
X_anomaly = scaler.transform(X_anomaly)

X_train = torch.tensor(X_normal, dtype=torch.float32)

X_test = torch.tensor(
    np.vstack([X_normal, X_anomaly]),
    dtype=torch.float32
)

y_test = np.hstack([
    np.zeros(len(X_normal)),
    np.ones(len(X_anomaly))
])

input_dim = X.shape[1]

class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


class VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 16)
        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)
        self.fc2 = nn.Linear(latent_dim, 16)
        self.fc3 = nn.Linear(16, input_dim)

    def encode(self, x):
        h = torch.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = torch.relu(self.fc2(z))
        return self.fc3(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

def vae_loss(recon_x, x, mu, logvar, beta):
    recon_loss = nn.functional.mse_loss(recon_x, x)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl


latent_options = [2, 8, 16]
beta_options = [0.1, 1.0]

print("===== Hyperparameter Tuning Results =====")

best_auc = 0
best_config = None

for latent_dim in latent_options:
    for beta in beta_options:

        
        model = VAE(latent_dim)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(30):
            model.train()
            optimizer.zero_grad()
            recon, mu, logvar = model(X_train)
            loss = vae_loss(recon, X_train, mu, logvar, beta)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            recon, _, _ = model(X_test)
            errors = torch.mean((X_test - recon) ** 2, dim=1).numpy()

        threshold = np.percentile(errors[:len(X_normal)], 95)
        y_pred = (errors > threshold).astype(int)

        auc = roc_auc_score(y_test, errors)

        print(f"Latent={latent_dim}, Beta={beta}, AUC={auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_config = (latent_dim, beta)

print("\nBest VAE Config:", best_config, "AUC:", best_auc)


ae = Autoencoder(latent_dim=best_config[0])
optimizer = optim.Adam(ae.parameters(), lr=0.001)

for epoch in range(30):
    ae.train()
    optimizer.zero_grad()
    recon = ae(X_train)
    loss = nn.functional.mse_loss(recon, X_train)
    loss.backward()
    optimizer.step()

ae.eval()
with torch.no_grad():
    recon = ae(X_test)
    ae_errors = torch.mean((X_test - recon) ** 2, dim=1).numpy()

ae_auc = roc_auc_score(y_test, ae_errors)

print("\nBaseline Autoencoder AUC:", ae_auc)



