# BPE Tokenizer

Minimal implementation of Byte Pair Encoding (BPE) for tokenization.

## Overview

BPE starts with 256 byte-level tokens and iteratively merges the most
frequent adjacent pair into a new token until the target vocabulary size is reached.

## Usage

```python
from tokenizer import BasicTokenizer

tok = BasicTokenizer()
tok.train("aaabdaaabac", 259)       # 256 bytes + 3 merges
print(tok.encode("aaabdaaabac"))    # [258, 100, 258, 97, 99]
print(tok.decode([258, 100, 258, 97, 99]))  # "aaabdaaabac"

tok.save("model")   # writes model.model + model.vocab
tok.load("model.model")   