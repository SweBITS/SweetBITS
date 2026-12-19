# SweetBITS

**THIS IS A WORK IN PROGRESS** - README.md not in a final state.

Command-line tools developed for use in the SweBITS project.

See `USAGE.md` for practical examples, `FEATURES_EXPLAINED.md` for a deep dive into the taxonomic validation features, and `GEMINI.md` for detailed technical specifications and architecture.

## Installation

SweetBITS depends on [JolTax](https://github.com/SweBITS/JolTax). Make sure you have that installed.

```bash
# Clone the repository
git clone https://github.com/SweBITS/SweetBITS.git
cd SweetBITS

# Install SweetBITS
pip install .
```

## Command Structure

SweetBITS organizes its tools into a logical workflow centered around bringing data *into* the ecosystem (`collect`) and getting usable artifacts *out* (`produce`).

```text
sweetbits
├── collect
│   ├── kraken
│   │   ├── reports              <- Gathers kraken reports into a Parquet file (<REPORT_PARQUET>)
│   │   ├── classifications      <- Ingests kraken read-by-read output + FASTQ*
│   │   └── kmers                <- Aggregates k-mer hits from kraken outputs for feature engineering
│   └── feature-chunks           <- Concatenates feature chunks output from kmer-sample (a feature subcommand)
│
├── produce
│   ├── reads                    <- Extracts reads back to FASTQ*
│   ├── table                    <- Generates abundance matrices from a <REPORT_PARQUET>
│   └── feature
│       ├── abundance            <- Calculates global abundance stats from a <RAW_TABLE>
│       ├── uniq-minimizer-corr  <- Correlation between unique minimizer and read counts
│       ├── kmer-global          <- Classification quality metrics based on pooled k-mer hit data
│       ├── kmer-sample          <- Classification quality metrics based on per-sample k-mer hit data
│       ├── kmer-stability       <- Aggregate kmer-sample stability metrics from output of feature-chunks
│       ├── read-lengths-global  <- Calculate global read length features
│       └── read-lengths-sample  <- Calculate per-sample read length features
│
├── annotate                     <- Amends tables with taxonomy info and user-specified metadata
└── inspect                      <- Prints Parquet file provenance metadata
```

**\***: Not fully implemented.

## Commands Overview

SweetBITS provides several high-performance tools for processing Kraken 2 outputs.

- `collect kraken reports`: Merges multiple Kraken reports into a single, Polars-optimized Parquet file with full provenance metadata (saved to a JSON companion file). Supports flexible SweBITS sample IDs (e.g., `Ki-2022_20_001`, `Lj_2013_1_142`, `Ki-2022-01-1`).
    - *Automatic Detection:* Handles both modified 8-column (with minimizers) and legacy 6-column Kraken reports automatically.
    - *Automatic Data Standard:* Automatically detects and adapts to SweBITS or Generic datasets based on input filenames.
- `produce table`: Generates wide-format abundance matrices. An audit report is printed to the terminal summarizing data retention after filtering. Supports three modes:
    - `taxon`: Direct taxonomic assignments (reads classified to a specific taxon)
    - `clade`: Cumulative clade counts (reads classified to any taxon within the clade).
    - `canonical`: Essentially taxon mode but where reads between canonical ranks have been pushed up to the nearest canonical ancestor (NCA).
    - *Dry Run:* Use `--dry-run` with your `produce table`command to preview the audit report and taxon retention statistics without saving the output file.
- `collect kraken kmers`: Aggregates k-mer hit counts and read length distributions for species-level clades from raw Kraken read-by-read files.
    - *Purpose:* Transforms slow-to-parse text files into compact, sorted Parquet files optimized for machine learning feature extraction.
    - *Species Roll-up:* Automatically maps every read (including strains/subspecies) to its parent species-level clade.
- `collect feature-chunks`: Concatenates multiple intermediate feature Parquet files (chunks) into a single unified dataset.
    - *Scalability:* Enables a "Divide and Conquer" workflow where massive projects can be processed in parallel (divide), producing sample-wise chunks that are then concatenated (conquer).
- `produce feature abundance`: Calculates global abundance features (mean, median, stdev, p05, p95, CV) from wide-format abundance tables.
    - *Output prefix:* All output columns use the `abund_global_` prefix.
    - *Compatibility:* Works with any wide-format table (e.g., CLR-transformed or proportions) that contains a `t_id` column.
    - *Minimizer Normalization:* Optionally normalize abundance by the number of minimizers in the database using the `--inspect` flag (producing the `abund_global_{mean,median}VSmm_ratio` features).
- `produce feature kmer-global`: Calculates globally aggregated k-mer classification quality metrics by pooling data across all samples.
    - *Output prefix:* All output columns use the `kmers_global_` prefix.
- `produce feature kmer-sample`: Generates a temporal, long-format Parquet dataset of k-mer evidence profiles with sample-level resolution.
    - *Output prefix:* All output columns use the `kmers_sample_` prefix.
    - *Metrics:* Produces per-sample k-mer based classification quality metrics and top 5 misclassified and exclade k-mer hits for each taxon.
- `produce feature kmer-stability`: Consumes the long-format output of `kmer-sample` to calculate inter-sample variance metrics (e.g., StDev, percentiles) for core quality ratios.
    - *Output prefix:* All output columns use the `kmers_stability_` prefix.
- `produce feature uniq-minimizer-corr`: Calculates species-level and clade-level validation metrics based on unique minimizer coverage.
    - *Output prefix:* All output columns use the `mm_` (minimizer) prefix.
    - *Validation Strategy:* Correlates observed unique minimizer coverage against a probabilistic expectation model. Taxa that fail to correlate across samples are likely false positives.
    - *Safety Limits:* Automatically applies a floor of $n \ge 6$ samples to ensure statistical stability.
- `produce feature read-lengths-global`: Calculates globally aggregated read length features (mean, median, stdev, CV, p05, p95) by pooling data across all samples.
    - *Output prefix:* All output columns use the `reads_global_` prefix.
- `produce feature read-lengths-sample`: Calculates per-sample read length features for every taxon detected in each sample.
    - *Output prefix:* All output columns use the `reads_sample_` prefix.
- `annotate`: Automatically injects full taxonomic lineages from JolTax, optionally calculates summary statistics (sig_avg, sig_med), and supports two sorting modes:
    - `alphabetical`: Hierarchical rank-based sort (Domain -> Phylum -> ...).
    - `dfs`: Depth-First Search traversal where branches are be weighted by the mean signal (`sig_avg`).
    - *External Metadata:* Seamlessly join any number of external TSV/CSV/Parquet files. The files **must** contain a `t_id` column. All other columns are automatically appended. The final table is ordered: `Taxonomy` -> `Metadata` -> `Summary Stats` -> `Samples`.
- `collect kraken classifications`: **NB: not fully implemented**. Ingests massive Kraken and FASTQ files into heavily compressed, memory-mapped `<KRAKEN_PARQUET>` data lakes using an extremely fast, multiprocessed two-pointer streaming engine. If FASTQ files are omitted, it automatically creates a "Skinny Parquet" that drops sequence payloads to save significant disk space while retaining all taxonomic intelligence.
- `produce reads`: **NB: not fully implemented**. Efficiently streams reads from Parquet files back into FASTQ.gz format with high throughput and a constant memory profile (OOM-safe). Supports TaxID and temporal filters.
- `inspect`: View provenance metadata, compression settings, and sorting information stored in SweetBITS JSON companion files for any generated output.

## Shell Autocompletion

SweetBITS supports shell autocompletion. To enable it for Bash, add this to your `~/.bashrc`:

```bash
eval "$(_SWEETBITS_COMPLETE=bash_source sweetbits)"
```

### For Conda Users
If you use Conda, ensure autocompletion only loads when the environment is active by using an activation script:

```bash
conda activate your_env_name
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'eval "$(_SWEETBITS_COMPLETE=bash_source sweetbits)"' > $CONDA_PREFIX/etc/conda/activate.d/sweetbits_completion.sh
```
