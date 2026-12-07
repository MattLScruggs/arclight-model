# Arclight Model

Arclight Model is an early-stage Python project for building the core pieces of
a language model from scratch. The current codebase focuses on:

- training, saving, loading, encoding, and decoding a byte-pair encoding (BPE)
  tokenizer;
- turning tokenized text into next-token prediction datasets;
- implementing a causal multi-head self-attention layer with PyTorch; and
- preparing text datasets from EPUB and Hugging Face sources.

This repository does not yet contain an end-to-end transformer, training loop,
inference API, or checkpointing workflow.

## Repository layout

```text
arclight-model/
|-- LICENSE
|-- pyproject.toml
|-- requirements.txt
|-- README.md
`-- src/
    |-- data/
    |   `-- README.md
    |-- model/
    |   |-- Attention.py
    |   |-- DataLoader.py
    |   |-- Tokenizer.py
    |   `-- __init__.py
    |-- scripts/
    |   `-- build_tokenizer.py
    |-- tests/
    |   `-- test_tokenizer.py
    `-- utils/
        |-- preprocessor/
        |   `-- preprocess_text.py
        `-- tokenizer/
            |-- bpe_merges.json
            `-- vocab.json
```

The `model` and `utils` packages are included by the setuptools configuration
in `pyproject.toml`. Source files under `src` become importable after an editable
installation.

## Installation

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install -r requirements.txt
```

The checked-in tokenizer JSON artifacts are already available under
`src\utils\tokenizer`. The preprocessing utilities have additional dependencies
such as Beautiful Soup and Hugging Face Datasets, which are not currently
declared completely in `requirements.txt`.

## Current components

### BPE tokenizer

`src\model\Tokenizer.py` defines `Create_Tokenizer`, a standalone
byte-pair-encoding implementation.

Its main operations are:

| Function | Purpose |
| --- | --- |
| `train(text, vocab_size, allowed_special)` | Pretokenizes text, initializes a character vocabulary, learns the most frequent adjacent token pairs, and populates the vocabulary and merge table. |
| `encode(text, allowed_special=None)` | Converts text into token IDs. Special tokens are rejected unless explicitly allowed. |
| `tokenize_with_bpe(token)` | Applies learned BPE merges to one pretokenized string. |
| `decode(token_ids)` | Converts token IDs back into text, translating the leading-space marker `Ġ` back to a normal space. |
| `save_vocab_and_merges(...)` | Writes the ID-to-token vocabulary and ordered merge data as JSON. |
| `load_vocab_and_merges(...)` | Loads saved JSON artifacts into the tokenizer. |
| `get_special_token_id(token)` | Returns the ID for a known special token, or `None` if it is absent. |
| `pretokenize_text(text)` | Preserves line endings and represents spaces with a `Ġ` marker, including repeated and trailing spaces. |
| `find_freq_pair(...)` | Counts adjacent token-ID pairs and returns the most or least frequent pair. |
| `replace_pair(...)` | Replaces all non-overlapping instances of a selected pair and optionally recalculates pair frequencies. |

`train` seeds the vocabulary with the 256 byte-value characters, adds any
additional Unicode characters present in the corpus, and may add special tokens
such as `<|endoftext|>`. The checked-in tokenizer contains 32,768 vocabulary
entries and 32,473 BPE merge entries.

The package exports the class from `model`:

```python
from model import Create_Tokenizer
```

To load and use the checked-in tokenizer:

```python
from pathlib import Path
from model import Create_Tokenizer

tokenizer_dir = Path("src") / "utils" / "tokenizer"
tokenizer = Create_Tokenizer()
tokenizer.load_vocab_and_merges(
    tokenizer_dir / "vocab.json",
    tokenizer_dir / "bpe_merges.json",
)

text = "Arclight is an experimental language model."
token_ids = tokenizer.encode(text)
assert tokenizer.decode(token_ids) == text
```

Special-token strings are deliberately not recognized implicitly during
encoding:

```python
ids = tokenizer.encode(
    "Finished.<|endoftext|>",
    allowed_special={"<|endoftext|>"},
)
```

### Next-token datasets and data loader

`src\model\DataLoader.py` provides:

- `Create_Dataset`: a PyTorch `Dataset` that tokenizes a complete input string
  and divides it into overlapping or adjacent windows.
- `Create_Dataloader`: a convenience function that constructs a tokenizer,
  dataset, and PyTorch `DataLoader`.

For every input window, the target window is shifted by one token. For example,
an input sequence `[10, 11, 12, 13]` is paired with target
`[11, 12, 13, 14]`.

The loader defaults to a batch size of 512, sequence length of 256, stride of
256, shuffling, and dropping incomplete final batches. In the current
implementation, use `Create_Dataset` with a tokenizer that has already loaded
or trained its vocabulary:

```python
from pathlib import Path
from model import Create_Dataset, Create_Tokenizer

tokenizer_dir = Path("src") / "utils" / "tokenizer"
tokenizer = Create_Tokenizer()
tokenizer.load_vocab_and_merges(
    tokenizer_dir / "vocab.json",
    tokenizer_dir / "bpe_merges.json",
)

dataset = Create_Dataset(
    "A corpus to tokenize...",
    tokenizer=tokenizer,
    max_length=256,
    stride=128,
)

inputs, targets = dataset[0]
```

`Create_Dataloader` currently creates a new, untrained, unloaded
`Create_Tokenizer`. Callers should pass a preconfigured tokenizer to the
dataset directly or update the loader before using it for real model data.

### Causal multi-head self-attention

`src\model\Attention.py` defines `MHAttention`, a `torch.nn.Module` that accepts
tensors shaped as `(batch_size, token_count, d_in)`.

The forward pass:

1. projects the input into query, key, and value tensors;
2. splits those tensors into multiple attention heads;
3. computes scaled dot-product attention;
4. applies a registered upper-triangular causal mask;
5. applies attention dropout;
6. recombines the heads; and
7. applies a final linear output projection.

```python
import torch
from model import MHAttention

attention = MHAttention(
    d_in=128,
    d_out=128,
    context_length=256,
    dropout=0.1,
    num_heads=8,
    qkv_bias=False,
)

x = torch.randn(4, 64, 128)
output = attention(x)  # (4, 64, 128)
```

`d_out` must be divisible by `num_heads`. The context length passed to the
module is the maximum sequence length covered by its causal mask.

### Data preprocessing utilities

`src\utils\preprocessor\preprocess_text.py` contains three experimental
dataset-preparation functions:

| Function | Purpose |
| --- | --- |
| `clean_epub_boilerplate(epub_path)` | Opens an EPUB ZIP archive, follows the OPF spine, removes common boilerplate files and HTML containers, strips selected legal lines, and returns the remaining text. |
| `build_jsonl_dataset(epub_file_list, output_jsonl_path)` | Runs EPUB cleaning for a list of files and writes JSONL records containing `source`, `text`, and `word_count`. |
| `load_hf_dataset_to_disk(dataset_name, output_dir)` | Loads a Hugging Face dataset and saves its native dataset representation with `Dataset.save_to_disk`. Despite its docstring, it does not currently write JSONL. |

This module is a work in progress: several required imports are missing, and
the full preprocessing dependency set is not represented in the project
metadata.

### Tokenizer training script

`src\scripts\build_tokenizer.py` demonstrates the intended tokenizer-training
workflow:

1. read selected JSONL records;
2. extract non-empty `text` and source names;
3. join records with blank lines;
4. train a tokenizer with a target vocabulary size of 32,768;
5. write `vocab.json` and `bpe_merges.json`; and
6. report corpus and timing statistics.

The script currently resolves its `data` and `utils` paths relative to
`src\scripts`, while the checked-in directories live under `src\data` and
`src\utils`. Those path constants need to be corrected before the script can be
run directly from the current layout.

### Tokenizer evaluation script

`src\tests\test_tokenizer.py` is an executable evaluation script rather than an
automated pytest suite. It loads the checked-in artifacts, encodes a sample
passage, prints tokenization-efficiency metrics, decodes the IDs, and verifies
that the decoded text exactly matches the original.

It reports:

- character count;
- token count;
- characters per token;
- tokens per character;
- UTF-8 byte count;
- bytes per token; and
- round-trip success.

Like the training script, its tokenizer-artifact path is currently resolved
relative to `src\tests` instead of `src`, so it requires a path correction
before direct execution.

## Package exports

`model\__init__.py` publicly exports:

```python
from model import Create_Tokenizer, MHAttention, Create_Dataset
```

`Create_Dataloader` is not re-exported from the package and is imported from
`model.DataLoader`.

## Data and generated artifacts

Training datasets belong under `src\data`; this directory is intentionally
ignored except for its README so large corpora are not committed. JSONL records
used by the tokenizer scripts contain at least a `text` field and may include a
`source` field.

Tokenizer artifacts are intentionally tracked:

- `src\utils\tokenizer\vocab.json`: token ID to token string;
- `src\utils\tokenizer\bpe_merges.json`: pair-to-new-ID merge records.

The `.gitignore` also excludes virtual environments, PyTorch model checkpoints,
and output files under `src\outputs`.

## Development status

Implemented so far:

- BPE vocabulary training;
- round-trip BPE encoding and decoding;
- explicit handling of special tokens;
- tokenizer artifact persistence;
- shifted next-token PyTorch datasets;
- causal multi-head self-attention; and
- initial EPUB and Hugging Face preprocessing helpers.

Still to implement or finish:

- a complete transformer block and language-model class;
- training, evaluation, generation, and checkpointing loops;
- a loader that accepts a trained tokenizer;
- automated unit and integration tests;
- corrected script paths;
- complete dependency declarations for preprocessing; and
- end-to-end model packaging and inference documentation.

## License

This project is licensed under the GNU General Public License v3. See
`LICENSE` for the complete terms.
