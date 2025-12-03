"""
Modified VAE_viz.py that automatically saves figures

"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier
import numpy as np
import os

os.makedirs('results', exist_ok=True)

_device = 'cuda' if torch.cuda.is_available() else 'cpu'

# VAE model definition
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(28*28, 400)
        self.fc21 = nn.Linear(400, 20)
        self.fc22 = nn.Linear(400, 20)
        self.fc3 = nn.Linear(20, 400)
        self.fc4 = nn.Linear(400, 28*28)
    
    def encode(self, x):
        h1 = torch.relu(self.fc1(x))
        return self.fc21(h1), self.fc22(h1)
    
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h3 = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h3))
    
    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var

print("Loading VAE model...")
model = VAE()
model.load_state_dict(torch.load('vae_model.pth', map_location=_device))
model.to(_device)
model.eval()
print(f"Model loaded on device: {_device}")
print(f"VAE latent dimension: {model.fc3.in_features}")

# Load test data
print("\nLoading MNIST test dataset...")
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root='../_DATASETS', train=False, 
                              download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)



print("\n")
print("Generating t-SNE visualization...")


all_mu = []
all_labels = []
n_samples = 5000

with torch.no_grad():
    for i, (data, labels) in enumerate(test_loader):
        data = data.view(-1, 28*28).to(_device)
        mu, _ = model.encode(data)
        all_mu.append(mu.cpu())
        all_labels.append(labels)
        
        if len(all_mu) * data.size(0) >= n_samples:
            break

all_mu = torch.cat(all_mu)[:n_samples]
all_labels = torch.cat(all_labels)[:n_samples]

print(f"Running t-SNE on {n_samples} samples...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
mu_2d = tsne.fit_transform(all_mu.numpy())

plt.figure(figsize=(12, 10))
scatter = plt.scatter(mu_2d[:, 0], mu_2d[:, 1], 
                     c=all_labels.numpy(), cmap='tab10', s=10, alpha=0.6)
plt.colorbar(scatter, ticks=range(10), label='Digit Class')
plt.title('Part 1.B.2: t-SNE of VAE Latent Space (z_dim=20)', fontsize=14)
plt.xlabel('t-SNE Component 1', fontsize=12)
plt.ylabel('t-SNE Component 2', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1B_vae_tsne.png', dpi=150, bbox_inches='tight')
print("✓ Saved: results/1B_vae_tsne.png")
plt.close()


print("\nRunning K-Means clustering...")

kmeans = KMeans(n_clusters=10, random_state=42)
cluster_ids = kmeans.fit_predict(all_mu.numpy())

ari = adjusted_rand_score(all_labels.numpy(), cluster_ids)
nmi = normalized_mutual_info_score(all_labels.numpy(), cluster_ids)

print(f"Adjusted Rand Index (ARI): {ari:.4f}")
print(f"Normalized Mutual Info (NMI): {nmi:.4f}")

# t-SNE colored by K-means clusters
plt.figure(figsize=(12, 10))
scatter = plt.scatter(mu_2d[:, 0], mu_2d[:, 1], 
                     c=cluster_ids, cmap='tab10', s=10, alpha=0.6)
plt.colorbar(scatter, ticks=range(10), label='Cluster ID')
plt.title('Part 1.B.2: t-SNE colored by K-Means Clusters', fontsize=14)
plt.xlabel('t-SNE Component 1', fontsize=12)
plt.ylabel('t-SNE Component 2', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1B_vae_kmeans.png', dpi=150, bbox_inches='tight')
print("✓ Saved: results/1B_vae_kmeans.png")
plt.close()



print("\n")
print("Running KNN classification...")

# Collect more samples for classification
all_mu_full = []
all_labels_full = []
n_samples_full = 5000

with torch.no_grad():
    for data, labels in test_loader:
        data = data.view(-1, 28*28).to(_device)
        mu, _ = model.encode(data)
        all_mu_full.append(mu.cpu())
        all_labels_full.append(labels)
        
        if len(all_mu_full) * data.size(0) >= n_samples_full:
            break

X = torch.cat(all_mu_full)[:n_samples_full].numpy()
y = torch.cat(all_labels_full)[:n_samples_full].numpy()

# Binarize labels for ROC/PR
y_bin = label_binarize(y, classes=np.arange(10))
n_classes = y_bin.shape[1]

X_train, X_test, y_train, y_test = train_test_split(X, y_bin, test_size=0.2, random_state=42)

# Train KNN
print("Training K-NN classifier (k=5)...")
knn = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5))
knn.fit(X_train, y_train)
y_score = knn.predict_proba(X_test)



print("\nGenerating ROC curves...")
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(12, 8))
colors = plt.cm.tab10(np.linspace(0, 1, 10))

for i in range(n_classes):
    plt.plot(fpr[i], tpr[i], color=colors[i], linewidth=2,
             label=f'Digit {i} (AUC = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Part 1.B.2: ROC Curves (KNN Classifier on VAE Latent Space)', fontsize=14)
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1B_vae_roc_curves.png', dpi=150, bbox_inches='tight')
print("✓ Saved: results/1B_vae_roc_curves.png")
plt.close()

# Print average AUC
avg_auc = np.mean([roc_auc[i] for i in range(n_classes)])
print(f"Average ROC AUC: {avg_auc:.4f}")



print("\nGenerating Precision-Recall curves...")
precision = dict()
recall = dict()
pr_auc = dict()

for i in range(n_classes):
    precision[i], recall[i], _ = precision_recall_curve(y_test[:, i], y_score[:, i])
    pr_auc[i] = auc(recall[i], precision[i])

plt.figure(figsize=(12, 8))

for i in range(n_classes):
    plt.plot(recall[i], precision[i], color=colors[i], linewidth=2,
             label=f'Digit {i} (AUC = {pr_auc[i]:.2f})')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Part 1.B.2: Precision-Recall Curves (KNN Classifier on VAE Latent Space)', fontsize=14)
plt.legend(loc='lower left', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1B_vae_pr_curves.png', dpi=150, bbox_inches='tight')
print("✓ Saved: results/1B_vae_pr_curves.png")
plt.close()

# Print average PR AUC
avg_pr_auc = np.mean([pr_auc[i] for i in range(n_classes)])
print(f"Average PR AUC: {avg_pr_auc:.4f}")


print("\n")
print("ALL FIGURES GENERATED SUCCESSFULLY!")

print("\nGenerated files:")
print("  ✓ results/1B_vae_tsne.png")
print("  ✓ results/1B_vae_kmeans.png")
print("  ✓ results/1B_vae_roc_curves.png")
print("  ✓ results/1B_vae_pr_curves.png")
print("\nMetrics Summary:")
print(f"  - Average ROC AUC: {avg_auc:.4f}")
print(f"  - Average PR AUC: {avg_pr_auc:.4f}")
print(f"  - K-Means ARI: {ari:.4f}")
print(f"  - K-Means NMI: {nmi:.4f}")
