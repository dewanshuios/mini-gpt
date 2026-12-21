# Mini GPT

A workspace for building and training a small GPT-style language model.
It currently includes a byte-level BPE tokenizer, token and positional
embeddings, and causal self-attention for a single target position.

## Local setup

From the repository root, create and activate a Python virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

The current code and tests use only the Python standard library.

## Running tests

From the repository root, run the full suite with

```sh
python -m unittest discover -v
```

The tests cover `byte_bpe.py`, `token_embeddings.py`, and `self_attention.py`.
The earlier character-level BPE exercise is outside the model test suite.

## Local files

Git ignores the following directories at the repository root.

| Directory | Contents |
| --- | --- |
| `data/` | Downloaded datasets and processed tokens |
| `checkpoints/` | Saved model weights and optimizer state |
| `runs/` | Training logs and experiment outputs |

Keep credentials in a local `.env` file. Use `.env.example` for placeholder
values that other contributors can safely copy.
