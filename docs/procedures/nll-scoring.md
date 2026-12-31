# Comparing two quants by per-token NLL

GGUF only.

1. Write the documents as JSONL, one per line: `{"id": "...", "domain": "...", "tokens": [ids]}`. Token ids are the model's own, without a chat template; no end-of-generation token; at most `--ctx` tokens. Use the same file for both models. `scripts/nll-tokens.py TOKENIZER_JSON DOCS_DIR OUT` builds it (first 4,096 tokens of each text file).
2. Score each model:

   ```bash
   golem run A.gguf --ctx 8192 --nll-tokens docs.jsonl --nll-out a.jsonl
   golem run B.gguf --ctx 8192 --nll-tokens docs.jsonl --nll-out b.jsonl
   ```

3. An interrupted run continues with the same command. A row written for another model file, text or cache type is refused.
4. Compare: `cargo run -p xtask -- nll a.jsonl b.jsonl` prints the mean difference per token (A minus B) with a 95% interval.
