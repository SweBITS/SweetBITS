# SweetBITS*
*: Name TBD

## Overview
**SweetBITS** is a suite of sweet command-line tools for Kraken 2 derived data and the Swedish Biodiversity in Time and Space (SweBITS) project.

### The SweBITS Context
SweBITS pioneers metagenomic shotgun sequencing of archived air filters from two Swedish sites (Ljungbyhed and Kiruna). 
- **Core characteristic:** Each sample covers a unique week in a unique year. 
- **Read depth:** 150-250 million paired-end reads per sample.
- **Reference Publication:** https://www.nature.com/articles/s41467-025-67676-7

#### Datasets
- **Kiruna:** ~380 samples (1974-2014, mostly even-numbered years). Heterogeneous summer weeks. Sample ID format: `Ki-YYYY_WW_ZZZ` (where ZZZ is 1-3 digits).
- **Ljungbyhed:** ~520 samples (2013-2022). Weekly coverage. Sample ID format: `Lj-YYYY_WW_ZZZ` (where ZZZ is 1-3 digits).
- **Generalization:** Supports both `_` and `-` as separators between all components (e.g., `Ki-2022-01-001`).

#### Taxonomic Classification
Reads are classified using a custom fork of Kraken 2 against a 3TB custom database (mixed NCBI/GTDB taxonomy, where Bacteria/Archaea TaxIDs increment from 5,000,000). 
- **Kraken Reports:** We use an updated 8-column format (Percentage, Clade reads, Taxon reads, Total minimizers, Unique minimizers, Rank code, TaxID, Scientific name).
- **Kraken Read-by-Read:** Outputs 6 columns (Classified status, Seq ID, TaxID, Length in bp, Number of Minimizer Hit Groups (MHG), LCA k-mer mapping string).

---

## Data Schema Profiles

SweetBITS automatically detects and adapts to two distinct schema profiles based on the input data:

### 1. **SWEBITS Profile**
- **Trigger:** All input filenames match the SweBITS pattern (`Ki/Lj-YYYY_WW_ZZZ`).
- **Metadata:** `data_standard: SWEBITS`
- **Features:** 
    - Includes `year` and `week` columns in Parquet files.
    - `table` command defaults to grouping by `period` (`YYYY_WW`), enforcing the strict project constraint of one unique sample per week per site.
- **Sorting:** `[year, week, sample_id, t_id]`

### 2. **GENERIC Profile**
- **Trigger:** Any input filename does not match the SweBITS pattern.
- **Metadata:** `data_standard: GENERIC`
- **Features:**
    - Only includes `sample_id` (drops `year` and `week`).
    - `table` command defaults to raw `sample_id` as columns.
- **Sorting:** `[sample_id, t_id]`

---

## Report Format Profiles

SweetBITS supports two different input report formats and tracks them in the Parquet metadata:

### 1. **HYPERLOGLOG (8-column)**
- **Metadata:** `report_format: HYPERLOGLOG`
- **Features:** Includes minimizer metrics (`mm_tot`, `mm_uniq`).
- **Required By:** Future tools for assembly quality estimation and GBM features.

### 2. **LEGACY (6-column)**
- **Metadata:** `report_format: LEGACY`
- **Features:** Standard Kraken 2 report columns only. Minimizer columns are omitted from the resulting Parquet file to save space and maintain schema integrity.

*Note:* `collect kraken reports` will raise an error if a batch of reports contains mixed formats.

---

## Data Dictionary

> **AI DIRECTIVE:** Always refer to these schemas when writing data manipulation, Polars transformations, or validation code.

### 1. `<KRAKEN_PARQUET>`
A parquet file representing a single sample's read-by-read data, sorted by `t_id`.
**Metadata:** Must include:
- `sweetbits_version`
- `file_type: KRAKEN_PARQUET`
- `execution_command`
- `creation_time`
- `compression`: Compression algorithm used.
- `sorting`: Column(s) used for sorting.
- `source_path_abs`: Absolute path to the original source file.
- `has_fastq`: Boolean indicating if `r1_seq`, `r1_qual`, `r2_seq`, and `r2_qual` are present.

| Column | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | String | The sample ID |
| `year` | UInt16 | The ISO year of the sample |
| `week` | UInt8 | The ISO week of the sample |
| `read_id` | String | The read ID |
| `r1_qual` | String | The read 1 quality string (Optional, null if Skinny/missing) |
| `r2_qual` | String | The read 2 quality string (Optional, null if Skinny/missing) |
| `r1_seq` | String | The read 1 sequence (Optional, null if Skinny/missing) |
| `r2_seq` | String | The read 2 sequence (Optional, null if Skinny/missing) |
| `r1_len` | UInt8 | The read 1 length |
| `r2_len` | UInt8 | The read 2 length |
| `total_len` | UInt16 | The combined read length (R1 + R2) |
| `t_id` | UInt32 | The classified TaxID |
| `mhg` | UInt8 | The number of minimizer hit groups (MHG) |
| `kmer_string` | String | The Kraken 2 k-mer string |

### 1.5 `<KMER_PARQUET>` (Future)
A future schema designed for machine learning feature extraction. It will parse the `kmer_string` from a `<KRAKEN_PARQUET>` file and use the JolTax taxonomy to calculate exact k-mer metrics (e.g., `kmers_clade`, `kmers_lineage`, `misclassified_ratio`) per read.

### 2. `<REPORT_PARQUET>`
A single long-format parquet file containing merged, relevant counts from multiple report files.
Sorted by `year`, `week`, `sample_id`, and `t_id`. Compressed with `zstd`.
**Metadata:** Must include:
- `sweetbits_version`
- `file_type: REPORT_PARQUET`
- `execution_command`
- `creation_time`
- `compression`: Compression algorithm used.
- `sorting`: Column(s) used for sorting.
- `source_path_abs`: Absolute path to the input directory.

| Column | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | Categorical | The sample ID |
| `year` | UInt16 | The ISO year of the sample |
| `week` | UInt8 | The ISO week of the sample |
| `t_id` | UInt32 | The classified TaxID |
| `taxon_reads` | UInt32 | Reads assigned directly to this taxon |
| `mm_tot` | UInt64 | Total minimizer matches (includes duplicates) |
| `mm_uniq` | UInt32 | Estimated distinct minimizer matches |

### 3. `<KMER_AGG_PARQUET>`
A summarized parquet file representing a single sample's k-mer hit counts per species-level clade.
**Metadata:** Must include `file_type: KMER_AGG_PARQUET`.

| Column | Type | Description |
| :--- | :--- | :--- |
| `t_id` | UInt32 | The assigned TaxID for the read |
| `kmer_tax_id` | UInt32 | The TaxID of the k-mer hit |
| `kmer_count` | UInt64 | Number of times this hit appeared in reads for this t_id |

### 3.5 `<READ_LEN_FEATURE_LONG_PARQUET>`
A long-format parquet file containing per-sample read length statistics for every taxon.
**Metadata:** Must include `file_type: READ_LEN_FEATURE_LONG_PARQUET`.

| Column | Type | Description |
| :--- | :--- | :--- |
| `t_id` | UInt32 | The taxonomic identifier |
| `sample_id` | Categorical | The unique sample identifier |
| `year` | UInt16 | ISO year (Optional) |
| `week` | UInt8 | ISO week (Optional) |
| `reads_sample_total_count` | UInt64 | Total reads for this taxon in this sample |
| `reads_sample_readlen_mean` | Float64 | Weighted mean read length |
| `reads_sample_readlen_p05` | Float64 | 5th percentile |
| `reads_sample_readlen_median` | Float64 | 50th percentile |
| `reads_sample_readlen_p95` | Float64 | 95th percentile |
| `reads_sample_readlen_cv` | Float64 | Coefficient of Variation |

### 4. `<FEATURE_TABLE>`
A table (CSV, TSV, or Parquet) containing quality features calculated for every taxon.
**Metadata:** Must include `file_type: FEATURE_TABLE`.

| Column | Type | Description |
| :--- | :--- | :--- |
| `t_id` | UInt32 | The taxonomic identifier |
| `kmers_global_*` | various | Statistical evidence ratios and counts |
| `reads_global_*` | Float64 | Weighted distributional means and counts |
| `mm_*` | various | Minimizer correlation features |

---

## Toolkit Command Specifications

### Data Conversion Tools

#### `collect kraken classifications`
Converts Kraken output and FASTQ files into high-performance, sorted `<KRAKEN_PARQUET>` files. Uses a two-phase engine: a memory-safe, multi-process streaming ingestion phase, followed by an out-of-core Rust/Polars sort and compression phase.
- **Inputs:** `<KRAKEN_FILE>` (read-by-read output).
- **Arguments:**
  - `KRAKEN_FILE`: Path to the Kraken read-by-read output (can be `.gz`).
  - `--output FILE`: Path to the output Parquet file.
  - `--r1 FILE`: Path to R1 FASTQ file (can be `.gz`).
  - `--r2 FILE`: Path to R2 FASTQ file (can be `.gz`).
  - `--cores INT`: Number of CPU cores to dedicate to the process (Default: all available). Controls Polars thread pool and OS-level decompression pipes. Recommendation: At least 4 cores for optimal streaming.
  - `--overwrite`: Overwrite the output file if it exists.

#### `collect kraken reports`
Merges multiple 8-column Kraken reports into a single Parquet file.
- **Inputs:** A directory containing report files.
- **Outputs:** `<REPORT_PARQUET>`
- **Arguments:**
  - `DIRECTORY`: Input directory to search for reports.
  - `--output FILE`: Path to the output Parquet file.
  - `--recursive / --no-recursive`: Search subdirectories (Default: True).
  - `--include GLOB`: Pattern to match report files (Default: `*.report`).
  - `--overwrite`: Overwrite the output file if it exists.

#### `collect kraken kmers`
Aggregates k-mer hit counts and read length distributions for species-level clades from Kraken read-by-read data.
- **Inputs:** `<KRAKEN_FILE>` (read-by-read output).
- **Outputs:** `<KMER_AGG_PARQUET>` and `<READ_LEN_PARQUET>`.
- **Arguments:**
  - `KRAKEN_FILE`: Path to the Kraken read-by-read output (can be `.gz`).
  - `--output-dir DIR`: Directory to save the resulting Parquet files.
  - `--taxonomy DIR`: JolTax cache directory.
  - `--cores INT`: Number of CPU cores to use.
  - `--overwrite`: Overwrite existing output files.

#### `produce table`
Outputs abundance tables with `t_id` as the index and samples (YYYY_WW) as columns. Uses the `calc_clade_sum` algorithm for dynamic recursive filtering and clade calculation.
- **Inputs:** `<REPORT_PARQUET>`
- **Arguments:**
  - `--mode`: `[taxon, clade, canonical]` (Default: `clade`)
  - `--output FILE`: Path to the output file (Supported: `.csv`, `.tsv`, `.parquet`). Format inferred from suffix.
  - `--taxonomy DIR`: JolTax cache directory (Required for ALL modes).
  - `--overwrite`: Overwrite the output file if it exists.
  - `--dry-run`: If True, prints a comprehensive audit report of data retention (including Read Retention by Rank) and exits without saving.

#### `produce feature kmer-global`
Calculates globally aggregated k-mer classification quality features by pooling data across all samples.
- **Inputs:** Glob pattern for `<KMER_AGG_PARQUET>` files.
- **Arguments:**
  - `INPUT_PATTERN`: Glob pattern (e.g., `results/*.kmers.parquet`).
  - `--taxonomy DIR`: JolTax cache directory.
  - `--output FILE`: Path to summary output file (.csv, .tsv, .parquet).
  - `--cores INT`: Number of CPU cores to use.
  - `--overwrite`: Overwrite output file if it exists.

#### `produce feature kmer-sample`
Calculates detailed k-mer classification quality features on a per-sample basis.
- **Inputs:** Glob pattern for `<KMER_AGG_PARQUET>` files.
- **Arguments:**
  - `INPUT_PATTERN`: Glob pattern (e.g., `results/*.kmers.parquet`).
  - `--taxonomy DIR`: JolTax cache directory.
  - `--output FILE`: Path to output long-format Parquet file.
  - `--cores INT`: Number of CPU cores to use.
  - `--overwrite`: Overwrite output file if it exists.

#### `produce feature kmer-stability`
Consumes the long-format output of `kmer-sample` to calculate inter-sample variance metrics (e.g., StDev, percentiles) for each taxon.
- **Inputs:** The long-format `<READ_LEN_FEATURE_LONG_PARQUET>` (or k-mer equivalent) Parquet file.
- **Arguments:**
  - `INPUT_PARQUET`: Path to the long-format Parquet.
  - `--output FILE`: Path to summary output file (.csv, .tsv, .parquet).
  - `--cores INT`: Number of CPU cores to use.
  - `--overwrite`: Overwrite output file if it exists.

#### `produce feature uniq-minimizer-corr`
Validates taxonomic assignments by correlating observed unique minimizer coverage against a probabilistic model.
- **Inputs:** `<REPORT_PARQUET>` (must be HYPERLOGLOG format).
- **Arguments:**
  - `INPUT_PARQUET`: Path to the merged reports Parquet.
  - `--inspect FILE`: Kraken inspect CSV file providing database-level unique minimizer counts.
  - `--taxonomy DIR`: JolTax cache directory.
  - `--output FILE`: Path to summary output file (.csv, .tsv, .parquet).
  - `--output-long FILE`: (Optional) Path to save per-sample feature metrics (.parquet).
  - `--bad-samples FILE`: (Optional) List of sample IDs to exclude from correlation.
  - `--overwrite`: Overwrite output file if it exists.

#### `produce feature read-lengths-global`
Calculates globally aggregated read length features (mean, median, CV, p05, p95) by pooling data across all samples.
- **Inputs:** Glob pattern for `<READ_LEN_PARQUET>` files.
- **Arguments:**
  - `INPUT_PATTERN`: Glob pattern (e.g., `results/*.read_lengths.parquet`).
  - `--output FILE`: Path to global summary output file (.csv, .tsv, .parquet).
  - `--min-reads INT`: Minimum reads for global taxon stats (Default: 50).
  - `--cores INT`: Number of CPU cores to use.
  - `--overwrite`: Overwrite output file if it exists.

#### `produce feature read-lengths-sample`
Calculates per-sample read length features for every taxon detected in each sample.
- **Inputs:** Glob pattern for `<READ_LEN_PARQUET>` files.
- **Arguments:**
  - `INPUT_PATTERN`: Glob pattern (e.g., `results/*.read_lengths.parquet`).
  - `--output FILE`: Path to output long-format Parquet file.
  - `--cores INT`: Number of CPU cores to use.
  - `--overwrite`: Overwrite output file if it exists.

#### `produce feature abundance`
Calculates global abundance features (mean, median, stdev, p05, p95, CV) from a wide-format table.
- **Inputs:** Wide-format abundance table (Parquet, CSV, TSV).
- **Arguments:**
  - `INPUT_TABLE`: Path to the abundance table (e.g., CLR-transformed).
  - `--output FILE`: Path to output summary file.
  - `--inspect FILE`: (Optional) Kraken inspect CSV file for minimizer normalization.
  - `--cores INT`: Number of CPU cores to use.
  - `--overwrite`: Overwrite output file if it exists.

#### `produce reads`
Streams `<KRAKEN_PARQUET>` to extract reads into FASTQ format with high throughput and a constant memory profile.
- **Inputs:** `<KRAKEN_PARQUET>` file or directory.
- **Arguments:**
  - `--taxonomy DIR`: JolTax cache directory (Required).
  - `--tax_id LIST`: Comma-separated TaxIDs to extract.
  - `--output-dir DIR`: Directory to save FASTQ files.
  - `--mode [clade, taxon]`: Extraction mode (Default: clade).
  - `--combine-samples`: If True, merges all samples into one file per TaxID.
  - `--overwrite`: Overwrite existing files in the output directory.

#### `annotate`
Amends `<RAW_TABLE>` with JolTax lineage metadata and outputs `<ANNOTATED_TABLE>`.
- **Inputs:** `<RAW_TABLE>` (Parquet, CSV, TSV).
- **Arguments:**
  - `--taxonomy DIR`: JolTax cache directory (Required).
  - `--output FILE`: Path to save the annotated table.
  - `--metadata FILE`: (Multiple allowed) Path to external metadata files to join.
  - `--sort-order [alphabetical, dfs]`: Row sorting order (Default: alphabetical).
  - `--add-stats`: If True, calculates `sig_avg` and `sig_med` summary columns (Default: False).
  - `--overwrite`: Overwrite the output file if it exists.

#### `to_krona`

Generates Krona plots from abundance tables. Needs further discussion.

### Inspection Tools

#### `inspect`
Prints the global provenance metadata stored in a SweetBITS-generated JSON companion file.
- **Inputs:** `<TARGET_FILE>` (e.g., Parquet, CSV, TSV) or its `.json` companion file.
- **Outputs:** Formatted summary of provenance metadata.

---

## Data Integrity & Validation

### JSON Companion Metadata Contract
All SweetBITS tools that read `<KRAKEN_PARQUET>`, `<REPORT_PARQUET>`, or `<RAW_TABLE>` files must strictly validate the input using `validate_sweetbits_file()`.
Instead of embedding metadata in the Parquet header, SweetBITS uses a Strict Mode JSON companion file (e.g., `data.parquet.json`).
- **Requirements:**
    - The `[filename].extension.json` companion file must exist alongside the data file.
    - Must contain `sweetbits_version`.
    - Must pass **Minimum Compatible Version (MCV)** checking. The version in the file must be $\ge$ the `MINIMUM_COMPATIBLE_VERSION` hardcoded in `metadata.py` and $\le$ the currently running SweetBITS version.
    - Must match the expected `file_type`.
    - Must contain all required columns for the specific operation.
- **Failure:** Tools must raise a clear `FileNotFoundError` if the companion file is missing, or a `ValueError` explaining the mismatch to prevent processing of incompatible or non-toolkit data.

---

## Architectural & Development Rules

### Agent Workflow (TDD)
1. **Test-Driven Development:** Write `pytest` cases *before* implementing the logic.
2. **Documentation Sync:** After each tool implementation, evaluate if `README.md`, `USAGE.md`, `FEATURES.md`, `FEATURES_EXPLAINED.md`, and `GEMINI.md` require updates. Keep the AI and human context perfectly aligned.
3. **Clarification:** Whenever an ambiguity is resolved, update this `GEMINI.md` file immediately to solidify the decision.

### Generalization Requirement
- **Isolate SweBITS Logic:** Create a dedicated parsing utility module (e.g., `parse_sample_id()`) for the `YYYY_WW_ZZZ` format. Do not hardcode this logic across the tools. This ensures SweetBITS can be easily generalized for non-SweBITS datasets in the future.

### Code Constraints & Libraries
- **Polars Over Pandas:** Strict requirement. Use `LazyFrames` by default. Apply streaming. Downcast datatypes (especially for Parquet saves). Explicitly manage core counts. Use `Categorical` types where sensible.
- **CLI Framework:** Use `click`.
- **Taxonomy:** Use `JolTax` (>=v0.3.0).
- **Standard Libraries:** Use `pathlib` for paths, `logging` for output, `numpy` for vectorization.
- **Performance:** Stream reads, chunk large operations, and utilize multiprocessing (`--cores` exposed in CLI) where reasonable. Fit within standard workstation RAM limits.
  - *Note on Scaling:* Project-wide benchmarks identified a memory bottleneck (~1.5 TB) during global k-mer aggregation. A proposed optimization is to pre-calculate taxonomic labels (`is_in_clade`, etc.) during the ingestion phase and verify consistency via the JSON companion metadata.

### UX & Logging
- **Standard Output Header:** Every command must log: Start time, Toolkit Version, CWD, and the exact Invocation Command.
- **Parameter Logging:** Immediately after the header, log all parameter settings (including defaults) in a dimmed/subtle style (`bright_black`).
- **Standard Output Footer:** Print a summary statement (e.g., records processed, active samples, time elapsed).
- **Sanity Warnings:** Commands should issue warnings (in yellow) when parameter combinations are likely to produce unintended results (e.g., filtering out >50% of samples).
- **Progress:** Use `click.progressbar` or similar for long-running tasks.
- **Docs:** Google docstrings for code. Simple, explanatory README.md with usage examples. Avoid marketing superlatives.

### Input Data Strict Assumptions
- Paired-end data of max 2x150bp.
- K-mer size (k) must be at least 35 (ensures k-mer counts fit in UInt8).
- 8-column Kraken report files.
- 6-column Kraken read-by-read files (custom fork containing MHG).

### Roadmap
1. [x] Generate test data (Ljungbyhed sample, 100 reads, mock taxonomy).
2. [x] Implement `collect kraken reports` to merge Kraken reports.
3. [x] Implement `produce table` for abundance matrix generation.
4. [x] Implement `produce reads` for FASTQ streaming.
5. [x] Implement `inspect` for metadata viewing.
6. [x] Implement `annotate` for taxonomic annotation and sorting.
7. [x] Implement Parquet version compatibility checking.
8. [x] Implement `collect kraken classifications` (Ingestion from raw Kraken/FASTQ).
9. [x] Implement `collect kraken kmers` (Aggregation for ML features).
10. [x] Implement `produce feature kmer-global` (Global k-mer features).
11. [x] Implement `produce feature kmer-sample` (Per-sample k-mer features).
12. [x] Implement `produce feature kmer-stability` (Inter-sample variance features).
13. [x] Implement `produce feature read-lengths-global` (Global read length stats).
14. [x] Implement `produce feature read-lengths-sample` (Per-sample read length stats).
15. [x] Implement `produce feature abundance` (Global abundance stats).
16. [x] Implement `collect feature-chunks` (Scalable divide-and-conquer merging).
17. [x] Implement `produce feature uniq-minimizer-corr` (Minimizer correlations).
18. [ ] Implement peak memory reporting for Windows (currently Unix-only).
19. [ ] Future: `coda` command suite for Compositional Data Analysis.
20. [x] **Bugfix:** Update `calculate_canonical_remainders` in `canonical.py` to not hardcode `global_root_idx = 0` and safeguard `parent_indices = tree.parents[active_canonical_subset]` against `-1` to prevent silent indexing bugs if the tree root changes.
21. [ ] **Research:** Evaluate if k-mer feature set can be streamlined to a non-redundant core (`cladeVStotal`, `lineageVStotal`, `misclassifiedVStotal`) while maintaining GBM model performance.
