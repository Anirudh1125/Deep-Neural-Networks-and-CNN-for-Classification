

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs('results', exist_ok=True)



target_sequence = "hello world hello world"  # What we want (truncated to 20 chars)
target_20 = target_sequence[:20]

rnn_generated = "hello world lorld lor"
lstm_generated = "hello worldworlddworld"  # Truncated to 20 chars
gru_generated = "hello worldo worldo w"



def compare_sequences(target, generated):
    """Compare two sequences character by character"""
    correct = 0
    colors = []
    for i in range(min(len(target), len(generated))):
        if target[i] == generated[i]:
            correct += 1
            colors.append('green')
        else:
            colors.append('red')
    
    # Pad if generated is shorter
    while len(colors) < len(target):
        colors.append('red')
    
    accuracy = (correct / len(target)) * 100
    return colors, accuracy



colors_rnn, acc_rnn = compare_sequences(target_20, rnn_generated)

fig, ax = plt.subplots(figsize=(14, 4))
ax.axis('off')

# Title
fig.suptitle('Part 2.A.1: Vanilla RNN Generated Sequence Comparison', 
             fontsize=14, fontweight='bold', y=0.98)

# Target sequence
y_pos = 0.7
ax.text(0.05, y_pos, 'Target:    ', fontsize=12, fontweight='bold', 
        verticalalignment='center')
for i, char in enumerate(target_20):
    x_pos = 0.15 + (i * 0.04)
    ax.text(x_pos, y_pos, char, fontsize=11, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', 
                     edgecolor='black', linewidth=1))

# Generated sequence
y_pos = 0.4
ax.text(0.05, y_pos, 'Generated:', fontsize=12, fontweight='bold', 
        verticalalignment='center')
for i, char in enumerate(rnn_generated):
    x_pos = 0.15 + (i * 0.04)
    color = colors_rnn[i] if i < len(colors_rnn) else 'red'
    facecolor = 'lightgreen' if color == 'green' else 'lightcoral'
    ax.text(x_pos, y_pos, char, fontsize=11, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=facecolor, 
                     edgecolor='black', linewidth=1))

# Legend and accuracy
y_pos = 0.15
ax.text(0.05, y_pos, f'Accuracy: {acc_rnn:.1f}% ({int(acc_rnn*20/100)}/20 characters correct)',
        fontsize=11, fontweight='bold')
ax.text(0.05, 0.05, 'Green = Correct  |  Red = Incorrect', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('results/2A_rnn_text_comparison.png', dpi=150, bbox_inches='tight')
print("Saved: results/2A_rnn_text_comparison.png")
plt.close()



colors_lstm, acc_lstm = compare_sequences(target_20, lstm_generated)

fig, ax = plt.subplots(figsize=(14, 4))
ax.axis('off')

fig.suptitle('Part 2.B.1: LSTM Generated Sequence Comparison', 
             fontsize=14, fontweight='bold', y=0.98)

# Target sequence
y_pos = 0.7
ax.text(0.05, y_pos, 'Target:    ', fontsize=12, fontweight='bold', 
        verticalalignment='center')
for i, char in enumerate(target_20):
    x_pos = 0.15 + (i * 0.04)
    ax.text(x_pos, y_pos, char, fontsize=11, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', 
                     edgecolor='black', linewidth=1))

# Generated sequence
y_pos = 0.4
ax.text(0.05, y_pos, 'Generated:', fontsize=12, fontweight='bold', 
        verticalalignment='center')
for i, char in enumerate(lstm_generated):
    x_pos = 0.15 + (i * 0.04)
    color = colors_lstm[i] if i < len(colors_lstm) else 'red'
    facecolor = 'lightgreen' if color == 'green' else 'lightcoral'
    ax.text(x_pos, y_pos, char, fontsize=11, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=facecolor, 
                     edgecolor='black', linewidth=1))

# Legend and accuracy
y_pos = 0.15
ax.text(0.05, y_pos, f'Accuracy: {acc_lstm:.1f}% ({int(acc_lstm*20/100)}/20 characters correct)',
        fontsize=11, fontweight='bold')
ax.text(0.05, 0.05, 'Green = Correct  |  Red = Incorrect', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('results/2B_lstm_text_comparison.png', dpi=150, bbox_inches='tight')
print(" Saved: results/2B_lstm_text_comparison.png")
plt.close()



colors_gru, acc_gru = compare_sequences(target_20, gru_generated)

fig, ax = plt.subplots(figsize=(14, 4))
ax.axis('off')

fig.suptitle('Part 2.C.1: GRU Generated Sequence Comparison', 
             fontsize=14, fontweight='bold', y=0.98)

# Target sequence
y_pos = 0.7
ax.text(0.05, y_pos, 'Target:    ', fontsize=12, fontweight='bold', 
        verticalalignment='center')
for i, char in enumerate(target_20):
    x_pos = 0.15 + (i * 0.04)
    ax.text(x_pos, y_pos, char, fontsize=11, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', 
                     edgecolor='black', linewidth=1))

# Generated sequence
y_pos = 0.4
ax.text(0.05, y_pos, 'Generated:', fontsize=12, fontweight='bold', 
        verticalalignment='center')
for i, char in enumerate(gru_generated):
    x_pos = 0.15 + (i * 0.04)
    color = colors_gru[i] if i < len(colors_gru) else 'red'
    facecolor = 'lightgreen' if color == 'green' else 'lightcoral'
    ax.text(x_pos, y_pos, char, fontsize=11, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=facecolor, 
                     edgecolor='black', linewidth=1))

# Legend and accuracy
y_pos = 0.15
ax.text(0.05, y_pos, f'Accuracy: {acc_gru:.1f}% ({int(acc_gru*20/100)}/20 characters correct)',
        fontsize=11, fontweight='bold')
ax.text(0.05, 0.05, 'Green = Correct  |  Red = Incorrect', fontsize=10, style='italic')

plt.tight_layout()
plt.savefig('results/2C_gru_text_comparison.png', dpi=150, bbox_inches='tight')
print(" Saved: results/2C_gru_text_comparison.png")
plt.close()



fig, axes = plt.subplots(3, 1, figsize=(14, 9))
fig.suptitle('Part 2: Sequence Generation Comparison - RNN vs LSTM vs GRU', 
             fontsize=16, fontweight='bold')

models = ['RNN', 'LSTM', 'GRU']
generated_seqs = [rnn_generated, lstm_generated, gru_generated]
colors_all = [colors_rnn, colors_lstm, colors_gru]
accuracies = [acc_rnn, acc_lstm, acc_gru]

for idx, (ax, model, generated, colors, acc) in enumerate(zip(axes, models, generated_seqs, colors_all, accuracies)):
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    # Model name
    ax.text(0.02, 0.85, f'{model}:', fontsize=13, fontweight='bold')
    
    # Target (only show on first subplot)
    if idx == 0:
        ax.text(0.02, 0.65, 'Target:', fontsize=11, fontweight='bold')
        for i, char in enumerate(target_20):
            x_pos = 0.12 + (i * 0.04)
            ax.text(x_pos, 0.65, char, fontsize=10, family='monospace',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='lightblue', 
                            edgecolor='gray', linewidth=0.5))
    
    # Generated
    ax.text(0.02, 0.35, 'Generated:', fontsize=11, fontweight='bold')
    for i, char in enumerate(generated):
        x_pos = 0.12 + (i * 0.04)
        color = colors[i] if i < len(colors) else 'red'
        facecolor = 'lightgreen' if color == 'green' else 'lightcoral'
        ax.text(x_pos, 0.35, char, fontsize=10, family='monospace',
               bbox=dict(boxstyle='round,pad=0.2', facecolor=facecolor, 
                        edgecolor='gray', linewidth=0.5))
    
    # Accuracy
    ax.text(0.02, 0.1, f'Accuracy: {acc:.1f}%', fontsize=11)

plt.tight_layout()
plt.savefig('results/2_all_models_comparison.png', dpi=150, bbox_inches='tight')
print(" Saved: results/2_all_models_comparison.png")
plt.close()


fig, ax = plt.subplots(figsize=(12, 6))
ax.axis('off')

# Title
fig.suptitle('Part 2: Generated Text Comparison Summary', 
             fontsize=16, fontweight='bold')

# Create table data
table_data = [
    ['Model', 'Generated Sequence (20 chars)', 'Accuracy'],
    ['Target', target_20, '100%'],
    ['RNN', rnn_generated, f'{acc_rnn:.1f}%'],
    ['LSTM', lstm_generated, f'{acc_lstm:.1f}%'],
    ['GRU', gru_generated, f'{acc_gru:.1f}%']
]

# Create table
table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                colWidths=[0.15, 0.65, 0.2])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 3)

# Style header row
for i in range(3):
    cell = table[(0, i)]
    cell.set_facecolor('#4472C4')
    cell.set_text_props(weight='bold', color='white')

# Style target row
for i in range(3):
    cell = table[(1, i)]
    cell.set_facecolor('#E7E6E6')
    cell.set_text_props(weight='bold')

# Color code accuracy cells
for i in range(2, 5):
    acc_val = float(table_data[i][2].rstrip('%'))
    if acc_val >= 85:
        color = '#C6EFCE'
    elif acc_val >= 70:
        color = '#FFEB9C'
    else:
        color = '#FFC7CE'
    table[(i, 2)].set_facecolor(color)

plt.tight_layout()
plt.savefig('results/2_text_summary_table.png', dpi=150, bbox_inches='tight')
print("✓= Saved: results/2_text_summary_table.png")
plt.close()



print("\n")
print("ALL TEXT COMPARISON FIGURES GENERATED!")

print("\nGenerated files:")
print("  results/2A_rnn_text_comparison.png")
print("   results/2B_lstm_text_comparison.png")
print("   results/2C_gru_text_comparison.png")
print("   results/2_all_models_comparison.png (side-by-side)")
print("   results/2_text_summary_table.png (table format)")
print("\nAccuracy Summary:")
print(f"  RNN:  {acc_rnn:.1f}% ({int(acc_rnn*20/100)}/20 correct)")
print(f"  LSTM: {acc_lstm:.1f}% ({int(acc_lstm*20/100)}/20 correct)")
print(f"  GRU:  {acc_gru:.1f}% ({int(acc_gru*20/100)}/20 correct)")
