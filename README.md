# Chromatin State Segmentation via Hidden Markov Modeling of H3K4 Methylation Dynamics

CS 4775 Final Project 

**Authors**: Chandler Reyes (CR595), Minjae Shin (MS3624), Lance Entrekin (LEE53)


## Project Overview
This repository contains a from-scratch Python reimplementation of a ChromHMM-style multivariate binary Hidden Markov Model for discovering chromatin states from H3K4me1, H3K4me2, and H3K4me3 data in mouse embryonic stem cells (mESC) and neural progenitor cells (NPC). The pipeline includes synthetic data validation, real data processing (chromosome 1 only), model training, Viterbi decoding, and figure generation.

The core HMM algorithms (Forward-Backward, Baum-Welch, Viterbi) are implemented without external libraries. All results and figures in the report are reproducible using the scripts below.

## Setup
```bash
git clone https://github.com/mjshin1230/4775finalproject_chromatin.git
cd 4775finalproject_chromatin
pip install -r requirements.txt
```

## Reproducing Results
1. Synthetic Data 
   ```python src/generate_synthetic.py
   python src/train_and_evaluate.py --mode synthetic
   python src/plot_figures.py --mode synthetic```
   
2. Real Data 
   Real data requires manually downloaded bigWig files (see instructions below).
   ```python src/preprocess_real.py      
   python src/train_and_evaluate.py --mode real
   python src/plot_figures.py --mode real

## Obtaining Real BigWig Files
   For real H3K4 methylation data, manually download bigWig files and place them in data/real/ with these names:

mesc_H3K4me1.bigWig

mesc_H3K4me2.bigWig (optional)

mesc_H3K4me3.bigWig

npc_H3K4me1.bigWig

npc_H3K4me2.bigWig (optional)

npc_H3K4me3.bigWig

### Detailed instructions: data/bigwig_download.md

## Output
All figures matching the report will be saved in the figures/ directory.
