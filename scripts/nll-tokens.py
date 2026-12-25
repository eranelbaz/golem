#!/usr/bin/env python3
"""Tokenize documents for `golem run --nll-tokens`.

usage: nll-tokens.py TOKENIZER_JSON DOCS_DIR OUT

Reads DOCS_DIR/<domain>/*.txt and writes the first 4096 tokens of each, one
document per domain in turn, so any prefix of OUT is balanced.
"""

import itertools
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

N_TOKENS = 4096

if len(sys.argv) != 4:
    sys.exit(__doc__)
tokenizer = Tokenizer.from_file(sys.argv[1])
domains = [sorted(d.glob("*.txt")) for d in sorted(Path(sys.argv[2]).iterdir()) if d.is_dir()]
with open(sys.argv[3], "w") as out:
    for path in filter(None, itertools.chain(*itertools.zip_longest(*domains))):
        ids = tokenizer.encode(path.read_text(), add_special_tokens=False).ids
        if len(ids) < N_TOKENS:
            sys.exit(f"{path}: {len(ids)} tokens, need {N_TOKENS}")
        domain = path.parent.name
        row = {"id": f"{domain}/{path.stem}", "domain": domain, "tokens": ids[:N_TOKENS]}
        out.write(json.dumps(row) + "\n")
