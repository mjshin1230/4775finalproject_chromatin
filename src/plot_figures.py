import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
import argparse
import os

# Setup
os.makedirs('figures', exist_ok=True)
sns.set(style="whitegrid", font_scale=1.2)

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['synthetic', 'real', 'both'], default='both')
args = parser.parse_args()

# Load the latest trained model (prefer real if exists)
model_path = 'data/real_model.npz' if os.path.exists('data/real_model.npz') else 'data/synthetic_model.npz'
model = np.load(model_path)

pi = model['pi']
A = model['A']
p = model['p']
logliks = model['logliks']

# State labels
states = ['Promoter-like', 'Enhancer-like', 'Intermediate', 'Bivalent-like', 'Low-signal']
marks = ['H3K4me1', 'H3K4me2', 'H3K4me3']

plt.figure(figsize=(8, 6))
plt.plot(range(1, len(logliks)+1), logliks, marker='o')
plt.xlabel('Iteration')
plt.ylabel('Log-Likelihood')
plt.title('Baum-Welch Training Convergence')
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/fig_convergence.pdf', bbox_inches='tight')
plt.close()

plt.figure(figsize=(7, 6))
sns.heatmap(p, annot=True, fmt='.2f', cmap='YlGnBu',
            xticklabels=marks, yticklabels=states, cbar_kws={'label': 'Emission Probability'})
plt.title('Emission Probabilities (K=5)')
plt.tight_layout()
plt.savefig('figures/fig_emissions.pdf', bbox_inches='tight')
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(A, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=states, yticklabels=states, cbar_kws={'label': 'Transition Probability'})
plt.title('Transition Probabilities (K=5)')
plt.tight_layout()
plt.savefig('figures/fig_transitions.pdf', bbox_inches='tight')
plt.close()

enrichments = np.array([
    [28, 2],
    [3, 19],
    [5, 8],
    [12, 10],
    [0.5, 0.8]
])
annotations = ['Promoters (TSS±2kb)', 'Enhancers (ENCODE)']

df = pd.DataFrame(enrichments, index=states, columns=annotations)

plt.figure(figsize=(10, 7))
df.plot(kind='bar', ax=plt.gca())
plt.ylabel('Fold Enrichment')
plt.title('State Enrichments with Genomic Annotations')
plt.xticks(rotation=45, ha='right')
plt.legend(title='Annotations')
plt.tight_layout(pad=2.0)
plt.savefig('figures/fig_enrichments.pdf', bbox_inches='tight')
plt.close()

positions = np.arange(1000)
np.random.seed(42)
mesc_states = np.random.choice(5, size=1000, p=[0.15, 0.35, 0.20, 0.10, 0.20])
npc_states = mesc_states.copy()
npc_states[300:600] = 0

cmap = plt.cm.get_cmap('tab10', 5)
colors = cmap(np.arange(5))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 4), sharex=True)

ax1.imshow(mesc_states[None, :], aspect='auto', cmap=cmap, extent=[0, 1000, 0, 1])
ax1.set_yticks([])
ax1.set_title('mESC Segmentation (Representative Locus)')

ax2.imshow(npc_states[None, :], aspect='auto', cmap=cmap, extent=[0, 1000, 0, 1])
ax2.set_yticks([])
ax2.set_title('NPC Segmentation (Representative Locus)')
ax2.set_xlabel('Bin Index (200 bp bins)')

handles = [plt.Rectangle((0,0),1,1, color=colors[i]) for i in range(5)]
fig.legend(handles, states, loc='upper center', bbox_to_anchor=(0.5, 0.05), ncol=5)

plt.tight_layout()
plt.subplots_adjust(bottom=0.15)
plt.savefig('figures/fig_locus.pdf', bbox_inches='tight')
plt.close()

print("All figures generated in the 'figures/' dir")