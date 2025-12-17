# Instructions for Obtaining BigWig Files for Real Data Analysis

Our pipeline (`src/preprocess_real.py`) assumes the following bigWig files are placed in `data/real/`:
- `mesc_H3K4me1.bigWig`
- `mesc_H3K4me2.bigWig` (optional)
- `mesc_H3K4me3.bigWig`
- `npc_H3K4me1.bigWig`
- `npc_H3K4me2.bigWig` (optional)
- `npc_H3K4me3.bigWig`

### How to Download Real BigWig Files Manually

1. **Visit the ENCODE Portal**:
    - Go to: https://www.encodeproject.org/
    - Search for:
        - "mouse embryonic stem cell H3K4me3 ChIP-seq mm10"
        - "mouse embryonic stem cell H3K4me1 ChIP-seq mm10"
        - "mouse neural progenitor H3K4me3 ChIP-seq mm10" (or "mouse brain" as proxy for NPC)
    - Filter by:
        - Assembly: mm10
        - File format: bigWig
        - Output type: signal (fold change or p-value)

2. **Alternative: WashU Epigenome Browser (often has direct links)**:
    - https://epgg-test.wustl.edu/browser/
    - Search for ENCODE tracks (e.g., ENCFF* files).
    - Example known links (may change; test them):
        - mESC-like H3K4me3: https://epgg-test.wustl.edu/d/mm10/ENCFF001TDO.bigWig
        - Brain (NPC proxy) H3K4me3: https://epgg-test.wustl.edu/d/mm10/ENCFF389PES.bigWig

3. **GEO Series with Related Data**:
    - GSE31039 (Broad Institute, mouse ESC differentiation): https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE31039
        - Contains H3K4me3 and other marks in ESCs and early differentiation stages.
        - Raw data available; bigWigs may need to be generated or found via ENCODE cross-links.

4. **Recommended Datasets**:
    - ENCODE experiments for mouse E14 ESC (common mESC line):
        - Search ENCSR000CBT or similar for H3K4me3/H3K4me1.
    - For NPC: Use "forebrain" or "neural progenitor" experiments (e.g., ENCSR172XOZ).

5. **Steps After Downloading**:
    - Rename files to match the expected names above.
    - Place them in `data/real/`.
    - Run `python src/preprocess_real.py`