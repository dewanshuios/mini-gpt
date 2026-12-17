# Mini GPT

A workspace for building and training a small GPT-style language model.
The repository currently contains only the project setup. Training and text
generation code have yet to be added.

## Local setup

From the repository root, create and activate a Python virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

No project dependencies are required yet.

## Local files

Git ignores the following directories at the repository root.

| Directory | Contents |
| --- | --- |
| `data/` | Downloaded datasets and processed tokens |
| `checkpoints/` | Saved model weights and optimizer state |
| `runs/` | Training logs and experiment outputs |

Keep credentials in a local `.env` file. Use `.env.example` for placeholder
values that other contributors can safely copy.
