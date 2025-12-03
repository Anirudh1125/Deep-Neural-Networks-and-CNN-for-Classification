

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os

os.makedirs('results', exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# cVAE Model Definition
class CVAE(nn.Module):
    def __init__(self, input_dim=784, label_dim=10, latent_dim=20):
        super(CVAE, self).__init__()
        self.latent_dim = latent_dim
        self.label_dim = label_dim
        
        # Encoder
        self.fc1 = nn.Linear(input_dim + label_dim, 400)
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)
        
        # Decoder
        self.fc3 = nn.Linear(latent_dim + label_dim, 400)
        self.fc4 = nn.Linear(400, input_dim)
    
    def encode(self, x, y):
        inputs = torch.cat([x, y], dim=1)
        h1 = F.relu(self.fc1(inputs))
        mu = self.fc_mu(h1)
        logvar = self.fc_logvar(h1)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, y):
        inputs = torch.cat([z, y], dim=1)
        h3 = F.relu(self.fc3(inputs))
        return torch.sigmoid(self.fc4(h3))
    
    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, y), mu, logvar

def one_hot(labels, num_classes=10):
    return F.one_hot(labels, num_classes).float()



model_path = 'cvae_model.pth'

if not os.path.exists(model_path):
    print("No trained cVAE model found. Training a new one...")
    print("This will take about 5-10 minutes...")
    
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root='../_DATASETS', train=True, 
                                   transform=transform, download=True)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    
    model = CVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    def loss_function(recon_x, x, mu, logvar):
        BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return BCE + KLD
    
    for epoch in range(1, 11):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x = x.view(-1, 784).to(device)
            y_onehot = one_hot(y).to(device)
            
            optimizer.zero_grad()
            recon_x, mu, logvar = model(x, y_onehot)
            loss = loss_function(recon_x, x, mu, logvar)
            loss.backward()
            train_loss += loss.item()
            optimizer.step()
        
        print(f"Epoch {epoch}, Loss: {train_loss / len(train_loader.dataset):.4f}")
    
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
else:
    print(f"Loading existing cVAE model from {model_path}")
    model = CVAE().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("Model loaded successfully!")

model.eval()



print("\n" )
print("Generating samples for digit 3...")


def sample_digit(model, digit, num_samples=8):
    model.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim).to(device)
        y = torch.full((num_samples,), digit, dtype=torch.long)
        y_onehot = one_hot(y).to(device)
        samples = model.decode(z, y_onehot).cpu().view(-1, 28, 28)
    return samples

samples_3 = sample_digit(model, digit=3, num_samples=8)

fig, axes = plt.subplots(1, 8, figsize=(12, 2))
for i, ax in enumerate(axes):
    ax.imshow(samples_3[i], cmap='gray')
    ax.axis('off')

fig.suptitle('Part 1.C.2: Generated Samples for Digit 3', fontsize=14)
plt.tight_layout()
plt.savefig('results/1C_digit3_samples.png', dpi=150, bbox_inches='tight')
print(" Saved: results/1C_digit3_samples.png")
plt.close()



print("\n" )
print("Generating comprehensive grid for all digits...")


def sample_all_digits(model, num_samples=8):
    model.eval()
    with torch.no_grad():
        digits = torch.arange(10).repeat_interleave(num_samples)
        z = torch.randn(10 * num_samples, model.latent_dim).to(device)
        y_onehot = one_hot(digits).to(device)
        samples = model.decode(z, y_onehot).cpu().view(-1, 28, 28)
    return samples

all_samples = sample_all_digits(model, num_samples=8)

# Create grid with digit labels
fig, axes = plt.subplots(10, 9, figsize=(11, 13))

for i in range(10):
    for j in range(9):
        ax = axes[i, j]
        ax.axis('off')
        
        if j == 0:
            # First column: digit label
            ax.text(0.5, 0.5, f'Digit {i}', fontsize=14, fontweight='bold',
                   ha='center', va='center', transform=ax.transAxes)
        else:
            # Other columns: generated samples
            idx = i * 8 + (j - 1)
            ax.imshow(all_samples[idx], cmap='gray')

fig.suptitle('Part 1.C.2: Generated Samples from Conditional VAE', fontsize=16)
plt.tight_layout()
plt.savefig('results/1C_all_digits_grid.png', dpi=150, bbox_inches='tight')
print(" Saved: results/1C_all_digits_grid.png")
plt.close()


print("\n")
print("ALL cVAE SAMPLE FIGURES GENERATED SUCCESSFULLY!")

print("\nGenerated files:")
print("  results/1C_digit3_samples.png")
print("   results/1C_all_digits_grid.png")
print("\nThese figures show:")
print("  - Digit 3: Style variation within a single class")
print("  - All digits: Comprehensive controlled generation")
