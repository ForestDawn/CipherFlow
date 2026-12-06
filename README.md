CipherFlow
# Encryption and Flowchart Image Generation

This document describes the complete pipeline implemented in:

```text
visual_pipeline/cipher_image_pipeline.py
```

The pipeline:

1. Reads structured text records.
2. Encrypts uppercase and lowercase English letters independently.
3. Wraps the encrypted text to fit the diagram.
4. Renders a flowchart-style PNG image.
5. Writes an encrypted-text manifest in JSONL format.

## Encryption Rules

Default rules:

```text
Uppercase letters: shift forward by 18 positions.
Lowercase letters: shift forward by 24 positions.
Other characters: unchanged.
```

Example:

```text
Develop -> Vctcjmn
Vctcjmn -> Develop
```

The same Python module also provides the inverse transformation:

```python
from visual_pipeline.cipher_image_pipeline import shift_text

cipher = shift_text("Develop")
plain = shift_text(cipher, decrypt=True)
```

## Image Layout

Each generated image contains:

- A left-hand elliptical instruction area.
- A blue directional arrow.
- A right-hand rectangle containing numbered steps.
- Automatic text wrapping.
- Automatic canvas-height adjustment for additional steps.

The output format is PNG.

## Requirements

Install the image dependency:

```bash
python -m pip install "Pillow>=10.0.0"
```

The pipeline requires Python 3.10 or later.

