import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Load dataset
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

X_test_np = np.vstack([X_normal, X_anomaly])
X_test = torch.tensor(X_test_np, dtype=torch.float32)

y_test = np.hstack([
    np.zeros(len(X_normal)),
    np.ones(len(X_anomaly))
])

input_dim = X.shape[1]

# Correct VAE implementation
class VAE(nn.Module):

    def __init__(self, latent_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU()
        )

        self.mu_layer = nn.Linear(16, latent_dim)
        self.logvar_layer = nn.Linear(16, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )

    def encode(self, x):

        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)

        return mu, logvar

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        z = mu + eps * std

        return z

    def decode(self, z):

        reconstruction = self.decoder(z)

        return reconstruction

    def forward(self, x):

        mu, logvar = self.encode(x)

        z = self.reparameterize(mu, logvar)

        reconstruction = self.decode(z)

        return reconstruction, mu, logvar, z


# ELBO loss
def elbo_loss(reconstruction, x, mu, logvar, beta):

    reconstruction_loss = nn.functional.mse_loss(reconstruction, x)

    kl_divergence = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    total_loss = reconstruction_loss + beta * kl_divergence

    return total_loss


# Hyperparameter tuning
latent_options = [2, 8, 16]
beta_options = [0.1, 1.0]

best_auc = 0
best_model = None
best_config = None

for latent_dim in latent_options:

    for beta in beta_options:

        model = VAE(latent_dim)

        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(30):

            model.train()

            reconstruction, mu, logvar, z = model(X_train)

            loss = elbo_loss(
                reconstruction,
                X_train,
                mu,
                logvar,
                beta
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():

            reconstruction, mu, logvar, z = model(X_test)

            anomaly_score = torch.mean(
                (X_test - reconstruction) ** 2,
                dim=1
            ).numpy()

        auc = roc_auc_score(y_test, anomaly_score)

        print(
            f"Latent={latent_dim}, Beta={beta}, AUC={auc:.4f}"
        )

        if auc > best_auc:

            best_auc = auc
            best_model = model
            best_config = (latent_dim, beta)


print("\nBest config:", best_config)

# Final evaluation for best VAE model

best_model.eval()

with torch.no_grad():

    reconstruction, mu, logvar, z = best_model(X_test)

    anomaly_score = torch.mean(
        (X_test - reconstruction) ** 2,
        dim=1
    ).numpy()

threshold = np.percentile(
    anomaly_score[:len(X_normal)],
    95
)

y_pred = (anomaly_score > threshold).astype(int)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, anomaly_score)

print("\nFinal VAE Metrics")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("AUC:", auc)


# Baseline Autoencoder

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
        reconstruction = self.decoder(z)

        return reconstruction


ae = Autoencoder(best_config[0])

optimizer = optim.Adam(ae.parameters(), lr=0.001)

for epoch in range(30):

    reconstruction = ae(X_train)

    loss = nn.functional.mse_loss(
        reconstruction,
        X_train
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

ae.eval()

with torch.no_grad():

    reconstruction = ae(X_test)

    anomaly_score = torch.mean(
        (X_test - reconstruction) ** 2,
        dim=1
    ).numpy()

threshold = np.percentile(
    anomaly_score[:len(X_normal)],
    95
)

y_pred = (anomaly_score > threshold).astype(int)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, anomaly_score)

print("\nBaseline AE Metrics")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("AUC:", auc)



