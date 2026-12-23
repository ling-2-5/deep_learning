# Assignment 2: English-to-Chinese Translation

This submission contains three completed experiments on the same 32,028
English–Chinese sentence pairs:

| Model | Initialization | Parameters | Epochs | BLEU | chrF |
|---|---|---:|---:|---:|---:|
| GRU with Bahdanau attention | Random | 3,169,953 | 30 | 21.66 | 19.46 |
| Small decoder-only Transformer | Random | 4,237,568 | 30 | 30.20 | 26.67 |
| MiniMind2 | Pretrained; full-parameter SFT | 25,829,888 | 5 | 22.19 | 19.82 |

The attention RNN and pretrained SFT are the required experiments. The small
Transformer trained from scratch is retained as a supplementary comparison.
Its results must not be described as pretrained-weight fine-tuning.

All instructional text, comments and notebook guidance are in English. Chinese
is retained in the translation corpus, tokenizer vocabularies, references,
model predictions and attention labels because it is the target language.
Test fixtures represent their Chinese text using Unicode escapes.

## Directory structure

```text
README.md
requirements.txt
notebooks/                  Two English Colab workflows
nmt/                        Data, models, training, evaluation and comparison
tests/                      Behavioral unit tests
tools/                      Integration checks, comparison, audit and packaging
third_party/                Reference model, matching tokenizer and licenses
data/raw/                   cmn.txt and its attribution/license information
data/prepared/bpe/          Original split and training-only BPE 4000
data/prepared/minimind2/    Same rows encoded for the pretrained tokenizer
results/rnn/                Original completed RNN evidence
results/transformer_scratch/ Original completed scratch Transformer evidence
results/minimind2_sft/      Completed 5-epoch SFT evidence
results/comparison/        Three-way scores and paired predictions
```

The report is submitted separately. Virtual environments, pilot runs,
checkpoints, pretrained weights and duplicate ZIP archives are excluded.
Files under `results/` are saved experiment evidence. Their original
configuration files retain the paths used in Colab; those paths are historical
records and do not need to exist to inspect the results.

## Run in Colab

1. Upload either notebook from `notebooks/` to Colab and select a GPU runtime.
2. When prompted, upload `assignment2_submission.zip`. Its contents are extracted
   directly into the project directory.
3. Run cells in order. Both notebooks use a separate Drive directory under
   `MyDrive/DL_Assignment2/submission_reproduction/`.

`colab_assignment2.ipynb` reproduces both randomly initialized models.
`colab_minimind_sft.ipynb` reproduces pretrained MiniMind2 SFT and reuses the
submitted split and RNN results; it does not require RNN retraining.
Use `tools/compare_all.py` to compare the three submitted runs without training.

Training resumes from `last.pt`; a completed `final.pt` skips retraining. Keep
the configuration unchanged when resuming. After a runtime reset, rerun setup
before the training or evaluation cell. SFT evaluation saves progress every
10 examples. The original scratch-model evaluation restarts if interrupted.

## Local setup and commands

Run commands from this directory using a Python environment with compatible
PyTorch support. A CUDA GPU is recommended for complete training.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/compare_all.py
python tools/audit_submission.py
```

The experiments used a Tesla T4 and PyTorch 2.14.1+cu130. Exact environment
records are included under `results/`. Chinese font support is useful for
attention plots; the notebooks install Noto CJK fonts.

The supplied BPE records and tokenizer are the exact files used in training.
To check preprocessing from raw text, write to a new directory:

```bash
python -m nmt.data --data data/raw/cmn.txt --output runs/rebuilt_data
```

Reproduce the RNN and supplementary Transformer:

```bash
python -m nmt.train --model rnn --data-dir data/prepared/bpe --run-dir runs/rnn --epochs 30 --batch-size 64 --hidden 256 --lr 0.001 --device cuda --amp
python -m nmt.train --model transformer --data-dir data/prepared/bpe --run-dir runs/transformer_scratch --epochs 30 --batch-size 64 --hidden 256 --layers 4 --heads 4 --lr 0.0005 --device cuda --amp
python -m nmt.evaluate --checkpoint runs/rnn/final.pt --data-dir data/prepared/bpe --output runs/rnn/evaluation --device cuda
python -m nmt.evaluate --checkpoint runs/transformer_scratch/final.pt --data-dir data/prepared/bpe --output runs/transformer_scratch/evaluation --device cuda
```

For SFT, download the author's `pretrain_512.pth` into
`pretrained/pretrain_512.pth`, or upload it through the notebook. The exact
download URL and SHA256 are in `nmt/sft_data.py`; source revisions and licenses
are in `third_party/minimind2/NOTICE.md`. The code checks the weight and tokenizer
hashes and strictly loads every pretrained parameter. Do not substitute the
newer MiniMind tokenizer or the author's `full_sft` weights.

```bash
python -m nmt.sft_data --baseline-data data/prepared/bpe --output runs/sft_data
python -m nmt.sft_train --weights pretrained/pretrain_512.pth --data-dir runs/sft_data --run-dir runs/minimind2_sft --epochs 5 --batch-size 32 --lr 0.00005 --device cuda
python -m nmt.sft_evaluate --checkpoint runs/minimind2_sft/final.pt --data-dir runs/sft_data --output runs/minimind2_sft/evaluation --device cuda
python tools/compare_all.py --rnn-run runs/rnn --scratch-run runs/transformer_scratch --sft-run runs/minimind2_sft --output runs/comparison
```

Use `--resume` with the same training command after interruption. Training
scripts refuse to overwrite a nonempty run directory without explicit resume.

## Data and evaluation

The corpus comes from ManyThings/Tatoeba; attribution and terms are preserved
in `data/raw/`. The fixed seed-42 random row split contains 28,825 training and
3,203 test pairs, with no independent validation set. BPE 4000 was fitted on
training text only. MiniMind2 keeps its existing BPE 6400 vocabulary. No rows
are discarded or truncated.

Evaluation uses greedy decoding, Chinese-tokenized SacreBLEU and chrF, plus
exact match. The first ten test rows are shown without selecting successes.
There are 323 test sources also present in training with other translations;
unseen-source metrics cover the remaining 2,880 rows. Mixed traditional and
simplified scripts and alternative translations can affect scores.

BLEU and chrF can be compared across the runs. Per-token NLL uses different
tokenizers for the scratch models and SFT, so it should not rank all three.
Model sizes, initialization and training schedules differ; this is not an
architecture-only or pretraining-only controlled comparison.

## Verification and packaging

```bash
python tools/verify_pipeline.py
python tools/verify_sft.py --weights pretrained/pretrain_512.pth
python tools/package_submission.py
```

Integration checks use temporary small subsets, not assignment results. They
check interrupted/resumed training, decoding, attention and saved evaluation
progress. CPU resumed weights were bitwise identical in these checks; this is
not a promise of identical results across different GPU/software environments.

Packaging writes `assignment2_submission.zip` next to this directory and
excludes runtime outputs, model weights and caches.

## References

- Sean Robertson, PyTorch seq2seq translation tutorial:
  https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html
- MiniMind source, Apache 2.0: https://github.com/jingyaogong/minimind
- Pretrained weights: https://huggingface.co/jingyaogong/MiniMind2-Pytorch
- Corpus: https://www.manythings.org/anki/cmn-eng.zip

The RNN adapts the tutorial approach with Unicode-safe tokenization, batches,
packed inputs and padding masks. MiniMind2 adaptations and translated reference
comments are documented in its NOTICE file. This submission copy reorganizes
paths and English guidance; the original experiment files remain unchanged.

