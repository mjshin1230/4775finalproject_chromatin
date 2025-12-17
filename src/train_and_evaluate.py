import numpy as np
import argparse
from chromhmm import MultivariateBinaryHMM

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['synthetic', 'real'], required=True)
args = parser.parse_args()

if args.mode == 'synthetic':
    data = np.load('data/synthetic/synthetic.npz')
    obs = data['obs']
    true_states = data['states']
else:
    mesc = np.load('data/real/mesc_chr1.npz')['obs']
    npc = np.load('data/real/npc_chr1.npz')['obs']
    obs = mesc

hmm = MultivariateBinaryHMM(n_states=5, n_marks=3)
logliks = hmm.baum_welch(obs)

pred = hmm.viterbi(obs)

if args.mode == 'synthetic':
    acc = np.mean(pred == true_states)
    print(f"Synthetic accuracy: {acc:.3f}")

np.savez(f'data/{args.mode}_model.npz', pi=hmm.pi, A=hmm.A, p=hmm.p, logliks=logliks, pred=pred)
print(f"{args.mode.capitalize()} training complete.")