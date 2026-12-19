# SweetBITS Feature Reference & Background

Metagenomic classification is often plagued by false positives due to contamination, database bias, or low-complexity sequences. SweetBITS addresses this by extracting high-dimensional features from Kraken 2 outputs that aim to quantify the **quality** and **consistency** of every taxonomic identification.

---

## 1. Aggregating Kraken K-mer Strings and Read Lengths

The foundation of k-mer features is the Kraken 2 read-by-read classification string. For every read, Kraken outputs a sequence of pairs representing the TaxID of each k-mer and the number of consecutive k-mers hitting that TaxID.

**Example K-mer String:** `562:10 1:5 0:20 561:5`
- `562:10`: 10 k-mers hit TaxID 562 (*Escherichia coli*).
- `1:5`: 5 k-mers hit the Root (TaxID 1).
- `0:20`: 20 k-mers were unclassified (TaxID 0).
- `561:5`: 5 k-mers hit TaxID 561 (*Escherichia* genus).

SweetBITS parses these strings and aggregates the k-mer hits for every species detected in the sample. This is done through the `collect kraken kmers` command, for example:

```bash
sweetbits collect kraken kmers sample_A.kraken.gz --output-dir parsed_kraken/ --taxonomy path/to/joltax/cache/
```

The command has two output files:

1.  **K-mer Aggregation File** (`SAMPLE_ID.kmers.parquet`): Maps each species to the TaxIDs of all k-mer hits observed in its assigned reads.
2.  **Read Length Distribution File** (`SAMPLE_ID.read_lengths.parquet`): A summary of the combined lengths (R1 + R2) of all reads assigned to each species.

The k-mer aggregation file has the following schema:

| Column | Type | Description |
| :--- | :--- | :--- |
| `t_id` | UInt32 | The assigned species-level TaxID for the read |
| `kmer_tax_id` | UInt32 | The TaxID of the k-mer hit |
| `kmer_count` | UInt64 | Total number of k-mers hitting `kmer_tax_id` across all reads for `t_id` |
| `sample_id` | Categorical | The unique sample identifier |
| `year` | UInt16 | ISO year (SWEBITS profile only) |
| `week` | UInt8 | ISO week (SWEBITS profile only) |

The read length file provides a histogram of physical fragments assigned to a taxon:

| Column | Type | Description |
| :--- | :--- | :--- |
| `t_id` | UInt32 | The assigned species-level TaxID for the read |
| `read_length` | UInt16 | Combined length of the read (R1 + R2) |
| `read_count` | UInt32 | Total number of reads with this specific length |
| `sample_id` | Categorical | The unique sample identifier |
| `year` | UInt16 | ISO year (SWEBITS profile only) |
| `week` | UInt8 | ISO week (SWEBITS profile only) |

NB: The read lengths produced this way are a proxy of the real read length since we can't account for read-through of paired-end reads just by looking at the read length reported by Kraken.

---

## 2. Taxonomic Categorization of K-mer Hits

We categorize every k-mer in a read classified to *species A* into categories based on its relationship to *species A* in the taxonomic tree:

### **A. Clade**
K-mers that hit *species A* itself or any of its descendants (e.g., subspecies). These represent **direct evidence** for the specific read classification.

### **B. Lineage**
K-mers that hit an ancestor of *species A* (e.g., Genus, Family, Phylum) but **not** *species A* or its descendants. These represent **broad evidence** that supports the general lineage but lacks species-level specificity.

### **C. Misclassified**
K-mers that hit a taxon outside *species A's* clade and outside its lineage. These hits represent **noise** or **competing evidence** from unrelated organisms.

### **D. Exclade K-mers**
The union of Lineage and Misclassified k-mers. Basically, any classified k-mer that is **not** in the specific species clade.

### **E. Root**
K-mers that hit the Root (TaxID 1). These can represent **generic evidence** common to almost all life or resulting from low-complexity sequences or can be signs of reference sequence contamination.

### **F. Unclassified**
K-mers that are unclassified (not assigned to any taxon).

---

## 3. Ratios of K-mer Categories

SweetBITS calculates proportions that normalize the counts from step 2 to provide scale-invariant signals. Ratios follow the `xVSy_ratio` format (X divided by Y), where X is one of the K-mer categories and Y is either the number of classified k-mers or the total number of k-mers:
1.  **VS Classified (`xVSclassified_ratio`)**: Category *X* normalized by the total number of k-mers that received *any* taxonomic assignment (`Classified = Clade + Lineage + Misclassified`).
2.  **VS Total (`xVStotal_ratio`)**: Category *X* normalized by the absolute total of k-mers (`Total = Clade + Lineage + Misclassified + Unclassified`).

### **Example Ratios**
| Ratio | Interpretation |
| :--- | :--- |
| `cladeVSclassified_ratio` | What proportion of our "known" evidence actually supports this species? |
| `misclassifiedVSclassified_ratio` | What proportion of our "known" evidence is pointing to unrelated taxa? |
| `cladeVStotal_ratio` | The global Kraken 2 Confidence Score for this taxon's reads. |
| `supportingVStotal_ratio` | (Clade + Lineage) / Total. Measures the total evidence supporting the general identification. |

---

## 4. Taxonomic Distance & Depth

Not all misclassifications are equal. Hitting a sister species is "less wrong" than hitting a different Kingdom.

- **Taxonomic Distance**: The number of nodes in the tree between the Target Taxon and the Misclassified Hit.
- **Relative LCA Depth**: The depth of the Lowest Common Ancestor (LCA) between the target and the hit, relative to the target's depth.
    - Values near **1.0** indicate the noise is taxonomically very close to the target.
    - Values near **0.0** indicate the noise is hitting a completely different part of the tree.

SweetBITS calculates **Weighted Statistics** (Mean, Median, CV, Percentiles) for these distances, ensuring that "loud" noise (hits with many k-mers) has more influence on the feature than "quiet" noise.

---

## 5. Aggregation Strategies

SweetBITS generates these features at three different resolutions:

### **1. Global Aggregation (`kmer-global`)**
All k-mer data from every sample in the project is pooled into a single "Project Profile" per taxon.
- **Goal:** Capture the total evidence profile of a species across the entire study. Useful for identifying taxa that are consistently problematic or consistently clean.
- **Prefix:** `kmers_global_`

### **2. Per-Sample Aggregation (`kmer-sample`)**
Features are calculated independently for every sample.
- **Goal:** Create a temporal timeline. Useful for seeing if classification quality drops in certain years or weeks (e.g., due to different lab protocols or seasonal contamination).
- **Prefix:** `kmers_sample_`

### **3. Inter-Sample Stability (`kmer-stability`)**
Consumes the per-sample data and calculates variance metrics (Standard Deviation, CV) across the project.
- **Goal:** Quantify **reliability**.
    - A **High CV** in `cladeVSclassified_ratio` indicates the evidence is erratic—sometimes it looks clean, sometimes it's full of noise. This is a major red flag for false positives.
    - A **Low CV** indicates a stable, consistent evidence profile.
- **Prefix:** `kmers_stability_`

---

## 6. Feature Dictionary

### **K-mer Evidence Counts**
- `kmers_..._total_count`: Total k-mers.
- `kmers_..._classified_count`: K-mers with TaxID > 0.
- `kmers_..._unclassified_count`: K-mers with TaxID 0.
- `kmers_..._clade_count`: K-mers in target clade.
- `kmers_..._lineage_count`: K-mers in ancestors (excl. clade).
- `kmers_..._root_count`: K-mers at TaxID 1.
- `kmers_..._misclassified_count`: K-mers outside clade and lineage.
- `kmers_..._exclade_count`: K-mers outside clade.

### **K-mer Evidence Ratios**
- `kmers_..._cladeVSclassified_ratio`: Clade / Classified.
- `kmers_..._lineageVSclassified_ratio`: Lineage / Classified.
- `kmers_..._misclassifiedVSclassified_ratio`: Misclassified / Classified.
- `kmers_..._rootVSclassified_ratio`: Root / Classified.
- `kmers_..._cladeVStotal_ratio`: Clade / Total.
- `kmers_..._classifiedVStotal_ratio`: Classified / Total.
- `kmers_..._lineageVStotal_ratio`: Lineage / Total.
- `kmers_..._rootVStotal_ratio`: Root / Total.
- `kmers_..._misclassifiedVStotal_ratio`: Misclassified / Total.
- `kmers_..._excladeVStotal_ratio`: Exclade / Total.
- `kmers_..._supportingVStotal_ratio`: (Clade + Lineage) / Total.

### **Taxonomic Distance & Depth (Global & Sample)**
*Calculated for Misclassified hits (`_misclassified_`) and Lineage hits (`_lineage_`).*
- `..._dist_mean / _median / _cv / _p05 / _p95`: Weighted taxonomic distance.
- `..._depth_mean / ...`: Absolute depth of k-mer hits.
- `..._relative_lca_depth_mean / ...`: Closeness of noise to target.
- `..._lineage_relative_depth_mean / ...`: Distribution of hits within the lineage.

### **Stability Metrics (`kmer-stability`)**
- `kmers_stability_occupancy_ratio`: Proportion of samples where taxon appeared.
- `kmers_stability_[RATIO]_mean / _median / _stdev / _cv / _p05 / _p95`: Distribution of ratios across samples.

### **Minimizer Correlations (`uniq-minimizer-corr`)**
- `mm_pearson_corr`: Correlation between observed and expected unique minimizer coverage.
- `mm_obs_cov_mean / _cv`: Average unique minimizer coverage and its stability.

### **Read Length Distributions (`read-lengths-...`)**
- `reads_..._total_count`: Total reads.
- `reads_..._readlen_mean / _median / _cv / _p05 / _p95`: Distribution of physical DNA fragment lengths.
