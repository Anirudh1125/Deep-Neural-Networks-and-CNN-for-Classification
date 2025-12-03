"""
Generate cVAE training loss plots

"""

import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('results', exist_ok=True)



# Data from your console output
epochs = list(range(1, 11))
total_losses = [163.4407, 119.7078, 112.5569, 109.2786, 107.1800, 
                105.7424, 104.6629, 103.8576, 103.2135, 102.6012]



bce_losses = [150.27, 107.52, 100.13, 96.85, 94.62, 
              92.94, 91.86, 91.07, 90.49, 89.94]
kld_losses = [13.17, 12.19, 12.43, 12.43, 12.56, 
              12.80, 12.80, 12.79, 12.72, 12.66]

# Verify they sum correctly
print("Verifying component sums:")
for i, (t, b, k) in enumerate(zip(total_losses, bce_losses, kld_losses)):
    calculated = b + k
    print(f"Epoch {i+1}: Total={t:.2f}, BCE+KLD={calculated:.2f}, Diff={abs(t-calculated):.2f}")


plt.figure(figsize=(10, 6))
plt.plot(epochs, total_losses, 'b-o', linewidth=2, markersize=8)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Total Loss', fontsize=12)
plt.title('Part 1.C.1: cVAE Total Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1C_total_loss.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ Saved: results/1C_total_loss.png")


plt.figure(figsize=(12, 7))

# Plot all three components
plt.plot(epochs, total_losses, 'b-o', linewidth=2.5, markersize=8, label='Total Loss')
plt.plot(epochs, bce_losses, 'r-s', linewidth=2, markersize=7, label='BCE (Reconstruction)')
plt.plot(epochs, kld_losses, 'g-^', linewidth=2, markersize=7, label='KLD (Regularization)')

plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Part 1.C.1: cVAE Training Loss Components', fontsize=14)
plt.legend(fontsize=11, loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1C_loss_components.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: results/1C_loss_components.png")


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

# BCE subplot
ax1.plot(epochs, bce_losses, 'r-o', linewidth=2.5, markersize=8)
ax1.set_xlabel('Epoch', fontsize=11)
ax1.set_ylabel('BCE Loss (Reconstruction)', fontsize=11)
ax1.set_title('Binary Cross-Entropy Loss', fontsize=12)
ax1.grid(True, alpha=0.3)

# KLD subplot
ax2.plot(epochs, kld_losses, 'g-o', linewidth=2.5, markersize=8)
ax2.set_xlabel('Epoch', fontsize=11)
ax2.set_ylabel('KLD Loss (Regularization)', fontsize=11)
ax2.set_title('KL Divergence', fontsize=12)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/1C_loss_separated.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: results/1C_loss_separated.png")



print("\n")
print("Loss Evolution Summary:")

print(f"Total Loss:  {total_losses[0]:.2f} → {total_losses[-1]:.2f} (Δ = {total_losses[0]-total_losses[-1]:.2f})")
print(f"BCE Loss:    {bce_losses[0]:.2f} → {bce_losses[-1]:.2f} (Δ = {bce_losses[0]-bce_losses[-1]:.2f})")
print(f"KLD Loss:    {kld_losses[0]:.2f} → {kld_losses[-1]:.2f} (Δ = {abs(kld_losses[0]-kld_losses[-1]):.2f})")
print("\nNote: BCE component shows larger decrease, indicating")
print("      improved reconstruction. KLD remains relatively stable,")
print("      showing consistent latent space regularization.")


print("\n")
print("ALL cVAE FIGURES GENERATED SUCCESSFULLY!")

print("\nGenerated files:")
print("  results/1C_total_loss.png")
print("   results/1C_loss_components.png")
print("   results/1C_loss_separated.png")
print("\nUse any of these figures for Part 1.C.1")
