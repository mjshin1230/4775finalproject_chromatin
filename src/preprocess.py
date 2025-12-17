"""
Python reimplementation of ChromHMM's Preprocessing.java logic:
- bin genome
- load signal (bigWig or BED/BAM)
- compute read counts per bin
- estimate background via sliding window
- apply Poisson threshold
- output binary presence/absence files
"""

import numpy as np
import pyBigWig
from scipy.stats import poisson

# Bin is a fixed-length window of the genome (eg. 200bp) within which signal is counted. 
# It is a genomic interval like: chr1: 0-200 (first bin), chr1: 200-400 (second bin), and so on. 
# Bins all have the same size; cover the entire genome; do not overlap.
# They are needed because ChromHMM cannot operate on: read level data, peaks with variable widths, and continuous signals. 
# ChromHMM counts how many reads fall into each bin, then binarizes it into 0 or 1 (below or above threshold).
# This simiplifies the complexity of real signals and creates a clean binary matrix. 

class Preprocessor:
    # Initialization function is needed everytime we create a Preprocessor class object. 
    def __init__(self, chrom_sizes_file, bin_size=200, window=5000):
        """
        Args:
            chrom_sizes_file: path to file with "chr length"
            bin_size: window size (default 200bp)
            window: background estimation window (+/- this bp)
        """

        self.bin_size = bin_size
        self.window = window
        self.chrom_sizes = self._load_chrom_sizes(chrom_sizes_file)
        self.bins = self._make_bins()

    # Loading chromosome sizes
    # This function reads the chrmsm sizes (total length of each chrmsm by bp)
    # and converts into a Python dictionary. 
    def _load_chrom_sizes(self,file):
        chrom_sizes = {}
        with open(file) as f:
            for line in f:
                chrom, length = line.strip().split()
                chrom_sizes[chrom] = int(length)
        return chrom_sizes
    
    # Create genome bins (chrom, start, end)
    def _make_bins(self):
        bins = []
        for chrom, length in self.chrom_sizes.items():
            num_bins = length // self.bin_size # ie. num_bins exists for every chrom size file. 
            for i in range(num_bins):
                start = i * self.bin_size
                end = start + self.bin_size
                bins.append((chrom, start, end))
        return bins
    
    # Load bigWig signal and count reads per bin. Creates a vector with values that represent
    # read density per bin for your chromatin mark. 
    def load_bigwig_counts(self, bigwig_path):
        print(f"Loading signal from: {bigwig_path}")
        bw = pyBigWig.open(bigwig_path) # We can call methods that belong to the BigWigFile class. 
        counts = np.zeros(len(self.bins)) # Creates an array full of zeros, placeholders for raw signal. 

        for i, (chrom, start, end) in enumerate(self.bins): # Iterate each bin that has respective chrom, start, and end values. 
            try:
                vals = bw.values(chrom, start, end) # Returns a list of floats representing bigWig signal, per base values. 
                # pyBigWig returns list with NaN for missing bins.
                if vals is None: # Some bigWigs have gaps
                    counts[i] = 0
                else: # Should collapse 200 numbers into one value > Use total read counts per bin. 
                    counts[i] = np.nansum(vals) # Sum all values in the array, ignoring NaNs. 
            except:
                counts[i] = 0
        bw.close()
        return counts
    
    # Compute Poisson background (sliding window sum)
    def compute_background(self, counts):
        """
        For each bin, compute the sum of counts within +/- window bp. 
        Mirrors ChromHMM's window SumGrid logic. 
        """

        num_bins = len(counts) # Total number of bins in the entire genome
        bg = np.zeros(num_bins)

        # How many bins fit inside the background window
        bins_per_window = self.window // self.bin_size

        for i in range(num_bins):
            left = max(0, i-bins_per_window)
            right = min(num_bins, i+bins_per_window)
            bg[i] = np.sum(counts[left:right])
        
        # Convert background sum into expected lambda per bin
        # ChromHMM smooths counts; simplified version here:
        lambda_vals = bg/(2* bins_per_window+1)
        return lambda_vals
    
    # Apply Poisson threshold
    ## Use binary presence/absence of each mark per bin. Histone marks are either
    ## present or absent in a small region. 
    def poisson_threshold(self,counts, lambda_vals, p_cutoff=1e-4):
        """
        Threshold each bin as 1 (present) or 0 (absent):
        if P(X>= observed | lambda) < p_cutoff -> enriched.
        (Prob of getting at least the observed signal purely by chance.)
        Poisson distribution is appropriate when you count random independent rare events (reads)
        and events occur with some rate (lambda) - how much signal is typically found nearby.
        """
        binary = np.zeros(len(counts), dtype=int)
        for i in range(len(counts)):
            lam=max(lambda_vals[i], 1e-6)
            observed = counts[i]

            # Poisson survival function = P(X>=obs)
            p_val = poisson.sf(observed -1, lam) # follows the conceptual formula of Poisson distribution
            if p_val < p_cutoff:
                binary[i] = 1 # mark present
            else:
                binary[i] = 0 # mark absent
        return binary
    
    # Write output binary file
    def write_binary(self, binary, out_file):
        with open(out_file, "w") as f:
            for val in binary:
                f.write(f"{val}\n")
        print(f"Wrote binary file: {out_file}")


# ----------------------------------------------------------------------
# MAIN PIPELINE EXAMPLE
# ----------------------------------------------------------------------
if __name__ == "__main__":
    pp = Preprocessor("chrom.sizes.txt", bin_size=200, window=5000)

    print("Chrom sizes:", pp.chrom_sizes)
    print("First 10 bins:", pp.bins[:10])

"""
if __name__ == "__main__":
    # Example usage:
    pp = Preprocessor("chrom.sizes.txt", bin_size=200, window=5000)

    # Load a bigWig file for one histone mark
    counts = pp.load_bigwig_counts("H3K4me3.bigWig")

    # Compute background λ
    lambda_vals = pp.compute_background(counts)

    # Binary threshold
    binary = pp.poisson_threshold(counts, lambda_vals)

    # Save binary file
    pp.write_binary(binary, "H3K4me3_binary.txt")
"""