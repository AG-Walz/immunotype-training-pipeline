# immunotype-training-pipeline

Training pipeline for [immunotype](https://github.com/AG-Walz/immunotype), a deep learning
ensemble model for HLA class I typing from immunopeptidomics data.

A sample's peptides are one node type of a heterogeneous graph, the candidate HLA alleles are the
other, every peptide connects to every candidate allele, and the task is a binary call on each
allele node. Training runs in five stages, each initialising the next.

## Pipeline

| Stage | Notebook | Trains |
|---|---|---|
| 01 | `01_pretrain_mhc_autoencoder` | MHC sequence encoder, masked reconstruction. Shared by every fold. |
| 02 | `02_pretrain_ba` | Binding affinity, one (peptide, allele) graph per row. |
| 03 | `03_pretrain_el` | Eluted ligands, conv layers only, on cached encoder output. |
| 04 | `04_in_silico_db_train` | The typing task, on synthetic donors. |
| 05 | `05_pci_db_train` | Typing on real immunopeptidomes, with cross-validation. |

`00_data_processing` builds the tables these read. Run the notebooks in order. `FOLD` is set in the
first cell of notebooks 02-05 and must be the same in all four, since each reads the previous one's
weights from that fold's directory. Notebook 01 is run once and reused by every fold.

Each notebook is self-contained and runs top to bottom. The only shared code is `constants.py`
(token vocabulary, thresholds) and `model_gnn.py` (the network).

## Cross-validation

Built in `00_data_processing`. Six folds, donor-disjoint, balanced on sample count with
per-locus typed-donor counts as the tie-break. For fold *k*:

| | |
|---|---|
| `E_k` | evaluation donors — the fold itself |
| `V_k` | 50 tuning donors drawn from outside `E_k` |
| `T_k` | the remaining donors — training |
| `X_k` | every peptide contributed by `E_k ∪ V_k` |

Every training table for fold *k* drops rows whose peptide is in `X_k` — binding affinity, eluted
ligands, immunopeptidomes and in-silico donors. `E_k` and `V_k` are scored on complete peptide
bags, unfiltered. Notebook 01 contains no peptides and is shared across folds.

`00_data_processing` writes `split_cv<k>.parquet` (which donors are train, tune and eval) and
`excluded_cv<k>.parquet` (`X_k`), and ends with a cell that asserts the fold properties. The
training notebooks read those two files and apply the filter directly.

The donor typing matrix holds `1` (present), `0` (absent at a locus that was typed) and `-1`
(locus never typed). Notebook 05 masks `-1` out of the loss, and the metric skips those loci.

## Data

```
data/mhc_db.parquet        allele, sequence                        shipped
data/ba_db.parquet         peptide, ba, allele                     shipped
data/el_db.parquet         peptide, el, source, allele             shipped (Git LFS)
data/lookup_db.parquet     peptide, allele, locus                  notebook 00
data/pci_db.parquet        peptide, donor_code, sample_code, ...   supply locally
data/pci_db_donors.parquet donor_code x allele typing matrix       supply locally
data/in_silico_*.parquet   synthetic donors                        notebook 00
data/folds.parquet         donor_code -> fold                      notebook 00
data/split_cv<k>.parquet   donor_code -> train | tune | eval        notebook 00
data/excluded_cv<k>.parquet  X_k, the fold's excluded peptides      notebook 00
```

PCI-DB is patient-derived and not redistributable, so notebooks 04 and 05 cannot run from a clean
clone; notebooks 01-03 can. `00_data_processing` documents what is done to each raw input.

Git LFS is required for `el_db.parquet`:

```bash
git lfs install && git lfs pull
```

## Setup

```bash
pip install -r requirements.txt
```

Two GPUs are used when available, falling back to one device and to CPU automatically.

## Settings

Each notebook's first cell holds its settings:

| | |
|---|---|
| `FOLD` | `0`–`5`; the same value in notebooks 02-05 |
| `ARM` | notebook 05 only: which pretrained state the fine-tune starts from |
| `HOLDOUT` | notebooks 02-03: peptide-disjoint monitoring slice. `0` trains on everything |

```
weights/pretrain_mhc.pt      notebook 01, shared by every fold
runs/cv<k>/weights/          notebooks 02-05
runs/cv<k>/predictions/
runs/cv<k>/validation/
```

## License

Copyright (C) Department of Peptide-based Immunotherapy

The code uses the [GNU Affero General Public License v3.0 or later](LICENSE) (`AGPL-3.0-or-later`).
