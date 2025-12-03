"""
Part 1.B Analysis Script

"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('results', exist_ok=True)

# VAE architecture from VAE.py
class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(28*28, 400)
        self.fc21 = nn.Linear(400, 20)  # mu
        self.fc22 = nn.Linear(400, 20)  # log_var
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

def loss_function(recon_x, x, mu, log_var):
    BCE = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return BCE + KLD, BCE, KLD

device = 'cuda' if torch.cuda.is_available() else 'cpu'

print("\n")
print("PART 1.B: Training VAE with Loss Tracking")
print("\n")

# Load data
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root='../_DATASETS', train=True, 
                               download=True, transform=transform)
test_dataset = datasets.MNIST(root='../_DATASETS', train=False, 
                              download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Train VAE with detailed tracking
model = VAE().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 10
train_losses = []
bce_losses = []
kld_losses = []

print(f"\nTraining VAE for {epochs} epochs...")
print(f"Device: {device}")
print(f"Latent dimension: 20")

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    epoch_bce = 0
    epoch_kld = 0
    
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.view(-1, 28*28).to(device)
        optimizer.zero_grad()
        recon_batch, mu, log_var = model(data)
        loss, bce, kld = loss_function(recon_batch, data, mu, log_var)
        loss.backward()
        epoch_loss += loss.item()
        epoch_bce += bce.item()
        epoch_kld += kld.item()
        optimizer.step()
    
    avg_loss = epoch_loss / len(train_loader.dataset)
    avg_bce = epoch_bce / len(train_loader.dataset)
    avg_kld = epoch_kld / len(train_loader.dataset)
    
    train_losses.append(avg_loss)
    bce_losses.append(avg_bce)
    kld_losses.append(avg_kld)
    
    print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, '
          f'BCE: {avg_bce:.4f}, KLD: {avg_kld:.4f}')

# Save model
torch.save(model.state_dict(), 'vae_model.pth')
print('\nVAE model weights saved to vae_model.pth')

# Plot training curves
print("\nGenerating training loss plots...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Combined plot
ax1.plot(range(1, epochs+1), train_losses, 'b-', linewidth=2, label='Total Loss')
ax1.plot(range(1, epochs+1), bce_losses, 'r-', linewidth=2, label='BCE (Reconstruction)')
ax1.plot(range(1, epochs+1), kld_losses, 'g-', linewidth=2, label='KL Divergence')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Part 1.B.1: VAE Training Loss Components', fontsize=14)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Separate BCE and KLD with dual y-axis
ax2_twin = ax2.twinx()
line1 = ax2.plot(range(1, epochs+1), bce_losses, 'r-', linewidth=2, label='BCE')
line2 = ax2_twin.plot(range(1, epochs+1), kld_losses, 'g-', linewidth=2, label='KLD')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('BCE (Reconstruction Loss)', color='r', fontsize=12)
ax2_twin.set_ylabel('KL Divergence', color='g', fontsize=12)
ax2.set_title('Part 1.B.1: BCE vs KLD Over Training', fontsize=14)
ax2.tick_params(axis='y', labelcolor='r')
ax2_twin.tick_params(axis='y', labelcolor='g')
ax2.grid(True, alpha=0.3)

# Add combined legend
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax2.legend(lines, labels, loc='upper right')

plt.tight_layout()
plt.savefig('results/1B_training_losses.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1B_training_losses.png")

# Generate reconstructions
print("\nGenerating reconstruction examples")
test_imgs = next(iter(test_loader))[0][:8].to(device)

with torch.no_grad():
    test_imgs_flat = test_imgs.view(test_imgs.size(0), -1)
    reconstructed, _, _ = model(test_imgs_flat)
    reconstructed = reconstructed.view(-1, 1, 28, 28)

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i in range(8):
    axes[0, i].imshow(test_imgs[i].cpu().squeeze(), cmap='gray')
    axes[0, i].set_title("Original")
    axes[0, i].axis('off')
    
    axes[1, i].imshow(reconstructed[i].cpu().squeeze(), cmap='gray')
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis('off')

plt.suptitle('Part 1.B.1: VAE Reconstructions', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('results/1B_reconstructions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1B_reconstructions.png")

# Generate samples from prior
print("\nGenerating samples from standard normal prior...")
model.eval()
with torch.no_grad():
    z = torch.randn(64, 20).to(device)
    samples = model.decode(z).cpu()
    samples = samples.view(64, 1, 28, 28)

plt.figure(figsize=(10, 10))
for i in range(64):
    plt.subplot(8, 8, i + 1)
    plt.imshow(samples[i].squeeze(), cmap='gray')
    plt.axis('off')
plt.suptitle('Part 1.B.1: VAE Generated Samples (from N(0,I))', fontsize=14)
plt.tight_layout()
plt.savefig('results/1B_generated_samples.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1B_generated_samples.png")

print("\n" + "="*70)
print("PART 1.B TRAINING COMPLETE")
print("="*70)
print("\nNext steps:")
print("1. Run VAE_viz.py to generate:")
print("   - t-SNE visualization (Part 1.B.2)")
print("   - KNN classification with ROC/PR curves (Part 1.B.2)")
print("   - K-means clustering analysis")
print("\nGenerated files:")
print("  - results/1B_training_losses.png")
print("  - results/1B_reconstructions.png")
print("  - results/1B_generated_samples.png")
print("  - vae_model.pth (model weights)")