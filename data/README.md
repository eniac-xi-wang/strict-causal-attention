# Training data

Place the prepared 33B-token document pool and its two parent releases under a common directory. Copy the files or use symbolic links to existing data. Training opens the files read-only. Each release's manifest must match its binary files.

```text
data/
├── full/
│   ├── manifest.json
│   ├── train.bin
│   ├── dev.bin
│   └── dev.lengths.bin
├── document-v2/full/
│   ├── manifest.json
│   ├── train.ends.bin
│   ├── dev.bin
│   ├── dev.lengths.bin
│   └── dev.warmup.bin
└── document-v2-33b/full/
    ├── manifest.json
    ├── train.ends.bin
    └── train.suffix.bin
```

The base pool stores token rows in `full/train.bin`. The `document-v2` release supplies document boundaries and the frozen validation set. The `document-v2-33b` release reuses the base rows and appends tokens to extend the pool to 33B, with document boundaries for the combined data. The loader verifies the chain of parent manifests. Training isolates documents during attention, and validation scores only the designated target positions.

To use prepared data outside the repository, set `DF_DATA_ROOT` to the common parent directory.

```bash
DF_DATA_ROOT=/path/to/prepared-data bash train.sh 800m
```

## Binary format

All binary files are little-endian arrays without headers. The recipes use the 50,257-token GPT-2 vocabulary and token ID 50256 as the document-start marker.

| File | Layout |
| --- | --- |
| `full/train.bin` | Each row contains 2,049 unsigned 16-bit integers. The first column holds the start marker, followed by 2,048 payload tokens. |
| `train.suffix.bin` | Each row contains 2,048 unsigned 16-bit payload tokens. The rows follow the complete payload rows in the base pool. |
| `train.ends.bin` | A one-dimensional array of unsigned 64-bit integers. Each entry is the cumulative payload token count at the end of a document. In the extended pool these offsets cover both the base and appended tokens. |
| `dev.bin` and `dev.lengths.bin` | Each validation window occupies 2,049 unsigned 16-bit integers in `dev.bin`. The corresponding unsigned 16-bit entry in `dev.lengths.bin` gives its valid target count. |
| `dev.warmup.bin` | One unsigned 16-bit integer per validation window, giving the number of targets to skip before scoring begins. The warmup and valid target counts sum to at most 2,048 per row. |

## Manifests

All three JSON manifests use `scope: "full"` and `status: "complete"`. The loader checks these fields against the data and token budget.

- The base manifest specifies `row_length: 2049`. Its `splits.train.rows` and `splits.train.targets` fields give the physical row count and total target token count.
- The document manifest specifies `version: "document-v2"`, `history_inputs: 256` and `splits.train.targets`. Its `parent_manifest` is the SHA-256 digest of the raw bytes of the base `manifest.json`.
- The extended manifest specifies `version: "document-v2-33b"`. Its `parent_manifest` is the SHA-256 digest of the document manifest. `frozen_prefix_rows` counts complete base payload rows, and `suffix_seed` is `2026112103`. The extended row and target counts are stored in `splits.train.rows` and `splits.train.targets`. The value of `splits.dev.targets` equals the sum of valid targets across the document validation set.
