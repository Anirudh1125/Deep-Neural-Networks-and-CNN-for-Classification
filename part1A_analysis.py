"""
Part 1.A Analysis Script
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import os

# Create results directory
os.makedirs('results', exist_ok=True)

# Define the same Autoencoder architecture from autoencoder.py
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(True),
            nn.Linear(128, 64),
            nn.ReLU(True),
            nn.Linear(64, 12),
            nn.ReLU(True),
            nn.Linear(12, 3)  
        )
        self.decoder = nn.Sequential(
            nn.Linear(3, 12),
            nn.ReLU(True),
            nn.Linear(12, 64),
            nn.ReLU(True),
            nn.Linear(64, 128),
            nn.ReLU(True),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon
    
    def encode(self, x):
        return self.encoder(x)

print("="*70)
print("PART 1.A ANALYSIS: Vanilla Autoencoder Latent Space")
print("="*70)

# Load the trained model
print("\nLoading trained autoencoder from ae_model.pth...")
model = Autoencoder()
model.load_state_dict(torch.load('ae_model.pth'))
model.eval()
print("Model loaded successfully!")

# Load MNIST test dataset
transform = transforms.ToTensor()
test_dataset = datasets.MNIST(root='../_DATASETS', train=False, 
                              download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

print("\n1.A.2: Extracting latent representations from test set...")

# Extract all latent representations and labels
all_latents = []
all_labels = []

with torch.no_grad():
    for data, labels in test_loader:
        img = data.view(data.size(0), -1)
        latent = model.encode(img)
        all_latents.append(latent)
        all_labels.append(labels)

latents = torch.cat(all_latents).numpy()
labels = torch.cat(all_labels).numpy()

print(f"Extracted {latents.shape[0]} latent vectors of dimension {latents.shape[1]}")

# Visualize some reconstructions
print("\nGenerating reconstruction examples...")
test_imgs = next(iter(test_loader))[0][:8]
with torch.no_grad():
    test_imgs_flat = test_imgs.view(test_imgs.size(0), -1)
    reconstructed = model(test_imgs_flat).view(-1, 1, 28, 28)

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i in range(8):
    axes[0, i].imshow(test_imgs[i].squeeze(), cmap='gray')
    axes[0, i].set_title(f"Original\n(Label: {labels[i]})")
    axes[0, i].axis('off')
    
    axes[1, i].imshow(reconstructed[i].squeeze(), cmap='gray')
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis('off')

plt.suptitle('Part 1.A: Autoencoder Reconstructions', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('results/1A_reconstructions_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1A_reconstructions_analysis.png")

# t-SNE visualization
print("\nComputing t-SNE projection (this may take a minute)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
latents_tsne = tsne.fit_transform(latents)

plt.figure(figsize=(12, 10))
scatter = plt.scatter(latents_tsne[:, 0], latents_tsne[:, 1], 
                     c=labels, cmap='tab10', s=5, alpha=0.6)
plt.colorbar(scatter, ticks=range(10), label='Digit Class')
plt.title('Part 1.A.2: t-SNE Visualization of Autoencoder Latent Space (3D→2D)', 
          fontsize=14)
plt.xlabel('t-SNE Component 1', fontsize=12)
plt.ylabel('t-SNE Component 2', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1A_tsne_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1A_tsne_visualization.png")

# PCA visualization
print("\nComputing PCA projection...")
pca = PCA(n_components=2)
latents_pca = pca.fit_transform(latents)

plt.figure(figsize=(12, 10))
scatter = plt.scatter(latents_pca[:, 0], latents_pca[:, 1], 
                     c=labels, cmap='tab10', s=5, alpha=0.6)
plt.colorbar(scatter, ticks=range(10), label='Digit Class')
plt.title('Part 1.A.2: PCA Visualization of Autoencoder Latent Space (3D→2D)', 
          fontsize=14)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1A_pca_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1A_pca_visualization.png")

print(f"\nPCA Explained Variance:")
print(f"  PC1: {pca.explained_variance_ratio_[0]*100:.2f}%")
print(f"  PC2: {pca.explained_variance_ratio_[1]*100:.2f}%")
print(f"  Total (2 components): {sum(pca.explained_variance_ratio_)*100:.2f}%")

# 3D visualization of the actual latent space
print("\nCreating 3D visualization of actual latent space...")
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(latents[:, 0], latents[:, 1], latents[:, 2],
                    c=labels, cmap='tab10', s=5, alpha=0.6)
plt.colorbar(scatter, ticks=range(10), label='Digit Class')
ax.set_xlabel('Latent Dimension 1')
ax.set_ylabel('Latent Dimension 2')
ax.set_zlabel('Latent Dimension 3')
ax.set_title('Part 1.A.2: 3D Latent Space (Actual Representation)', fontsize=14)
plt.tight_layout()
plt.savefig('results/1A_latent_3d.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1A_latent_3d.png")

# Analyze clustering quality per digit
print("\n" + "="*70)
print("ANALYSIS FOR PART 1.A.3 QUESTIONS:")
print("="*70)

print("\nDigit-wise latent space statistics:")
for digit in range(10):
    digit_mask = labels == digit
    digit_latents = latents[digit_mask]
    
    # Compute intra-class variance
    centroid = digit_latents.mean(axis=0)
    distances = np.linalg.norm(digit_latents - centroid, axis=1)
    avg_distance = distances.mean()
    
    print(f"  Digit {digit}: {digit_mask.sum()} samples, "
          f"avg distance from centroid: {avg_distance:.3f}")

# Compute reconstruction error per digit
print("\nReconstruction quality per digit:")
reconstruction_errors = {}

with torch.no_grad():
    for digit in range(10):
        digit_mask = labels == digit
        digit_indices = np.where(digit_mask)[0][:100]  # Sample 100 per digit
        
        errors = []
        for idx in digit_indices:
            img = test_dataset[idx][0].view(1, -1)
            recon = model(img)
            error = torch.nn.functional.mse_loss(recon, img).item()
            errors.append(error)
        
        avg_error = np.mean(errors)
        reconstruction_errors[digit] = avg_error
        print(f"  Digit {digit}: MSE = {avg_error:.6f}")

# Plot reconstruction errors
plt.figure(figsize=(10, 6))
digits = list(reconstruction_errors.keys())
errors = list(reconstruction_errors.values())
plt.bar(digits, errors, color='steelblue', alpha=0.7)
plt.xlabel('Digit', fontsize=12)
plt.ylabel('Average MSE', fontsize=12)
plt.title('Part 1.A.3: Reconstruction Quality by Digit', fontsize=14)
plt.xticks(digits)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('results/1A_reconstruction_quality.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: results/1A_reconstruction_quality.png")

print("\n" + "="*70)
print("PART 1.A ANALYSIS COMPLETE")
print("="*70)
print("\nGenerated files:")
print("  - results/1A_reconstructions_analysis.png")
print("  - results/1A_tsne_visualization.png")
print("  - results/1A_pca_visualization.png")
print("  - results/1A_reconstruction_quality.png")
