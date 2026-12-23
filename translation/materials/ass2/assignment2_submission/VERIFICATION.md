# Submission verification

The reorganized submission copy was checked independently from the original
workspace. No complete GPU training was repeated during packaging.

- All 10 unit tests passed from this directory.
- The RNN and scratch Transformer CPU integration checks passed, including
  bitwise-identical resumed weights, test decoding, attention and comparison.
- The SFT integration check passed with the actual pretrained checkpoint,
  including strict loading, bitwise-identical CPU resumption, evaluation
  progress reuse and export of all eight attention layers.
- All Python source and notebook code cells parse successfully.
- Both notebooks have English instructions and cleared execution outputs.
- Documentation, comments and runtime guidance contain no Chinese text.
  Chinese is retained in translation records, vocabulary and attention labels.
- The saved raw corpus, prepared partitions, tokenizers and three original run
  directories were copied without changing their contents. The redundant SFT
  evaluation progress file was omitted because final predictions are present.
- All three evaluations contain the same 3,203 ordered test records. BLEU and
  chrF were recomputed and matched the saved values.

The existing results were obtained on a Colab Tesla T4. Live Colab execution
of the reorganized notebooks has not been repeated; their paths and code-cell
syntax were checked, and the corresponding local code pipelines passed.

Run `python tools/audit_submission.py` for the language/data/result checks.
The report and the original working files are outside this submission copy.
