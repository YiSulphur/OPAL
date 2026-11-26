# OPAL: Anonymous Code Release

This repository contains the implementation of OPAL for cross-platform conversion-rate prediction. It includes the model components, overlap-aware data protocol builders, continual-training entry points, backbone portability utilities, analysis tools, and unit tests used by the method.

## Scope

The release intentionally contains code only. It does not include datasets, cached arrays, protocol instances, checkpoints, logs, experimental outputs, reports, or paper sources.

## Repository layout

```text
.
├── src/            # models, training, protocol preparation, and analysis
├── scripts/        # launch and diagnostic utilities
├── tests/          # synthetic unit tests for OPAL routing and memory
├── requirements.txt
└── README.md
```

## Environment

Python 3.9 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Main entry points

Inspect the data-preparation and protocol options:

```bash
python -m src.prepare_public_data --help
python -m src.prepare_overlap_entities --help
python -m src.prepare_overlap_protocol --help
```

Run one paired continual-learning configuration after preparing a cache and protocol:

```bash
python -m src.run_overlap_baseline \
  --cache-dir <cache_dir> \
  --protocol-dir <protocol_dir> \
  --output-dir <output_dir> \
  --method opal_cvr \
  --device cuda:0 \
  --epochs 3
```

The backbone-portability and paired-suite interfaces are available through:

```bash
python -m src.run_opal_backbone_portability --help
python -m src.run_private_opal_suite --help
python -m src.run_private_overlap_suite --help
```

## Tests

The tests use synthetic inputs and do not require the released datasets.

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

## Data

No data are distributed in this archive. Users must obtain the public datasets from their original providers or place the separately released industrial dataset in a location of their choice, then pass paths explicitly through the command-line interfaces.
