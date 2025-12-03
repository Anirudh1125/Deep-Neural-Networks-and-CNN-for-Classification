"""
Generate training loss plots from console output data

"""

import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('results', exist_ok=True)


ae_epochs = [1, 2, 3, 4, 5]
ae_losses = [0.0559, 0.0411, 0.0417, 0.0357, 0.0338]

plt.figure(figsize=(10, 6))
plt.plot(ae_epochs, ae_losses, 'b-o', linewidth=2, markersize=8)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Reconstruction Loss (MSE)', fontsize=12)
plt.title('Part 1.A.1: Autoencoder Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/1A_training_loss.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/1A_training_loss.png")



rnn_epochs = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
rnn_losses = [0.9486, 0.1946, 0.0854, 0.0490, 0.0320, 0.0226, 0.0169, 0.0130, 0.0103, 0.0084]

plt.figure(figsize=(10, 6))
plt.plot(rnn_epochs, rnn_losses, 'b-o', linewidth=2, markersize=6)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Part 2.A.1: Vanilla RNN Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/2A_rnn_training_loss.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/2A_rnn_training_loss.png")



lstm_epochs = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
lstm_losses = [1.3302, 0.2264, 0.0966, 0.0566, 0.0370, 0.0257, 0.0189, 0.0145, 0.0114, 0.0092]

plt.figure(figsize=(10, 6))
plt.plot(lstm_epochs, lstm_losses, 'g-o', linewidth=2, markersize=6)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Part 2.B.1: LSTM Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/2B_lstm_training_loss.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/2B_lstm_training_loss.png")



gru_epochs = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
gru_losses = [0.6068, 0.1302, 0.0608, 0.0357, 0.0237, 0.0170, 0.0128, 0.0100, 0.0080, 0.0066]

plt.figure(figsize=(10, 6))
plt.plot(gru_epochs, gru_losses, 'r-o', linewidth=2, markersize=6)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Part 2.C.1: GRU Training Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/2C_gru_training_loss.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/2C_gru_training_loss.png")


plt.figure(figsize=(12, 7))
plt.plot(rnn_epochs, rnn_losses, 'b-o', linewidth=2, markersize=6, label='Vanilla RNN')
plt.plot(lstm_epochs, lstm_losses, 'g-s', linewidth=2, markersize=6, label='LSTM')
plt.plot(gru_epochs, gru_losses, 'r-^', linewidth=2, markersize=6, label='GRU')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Part 2: Training Loss Comparison - RNN vs LSTM vs GRU', fontsize=14)
plt.legend(fontsize=11, loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/2_sequence_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: results/2_sequence_comparison.png")

print("\n" + "="*60)
print("All training loss plots generated successfully!")
print("="*60)
print("\nGenerated figures:")
print("  - results/1A_training_loss.png")
print("  - results/2A_rnn_training_loss.png")
print("  - results/2B_lstm_training_loss.png")
print("  - results/2C_gru_training_loss.png")
print("  - results/2_sequence_comparison.png")