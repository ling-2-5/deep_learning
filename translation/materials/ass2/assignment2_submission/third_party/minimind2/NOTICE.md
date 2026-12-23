# MiniMind2 attribution and pinned assets

Upstream: https://github.com/jingyaogong/minimind

`model_minimind.py` and `tokenizer.json` were extracted from commit
`0323815729f9a17abd8c6d6ba600e173e3a43eee`. See `LICENSE` (Apache 2.0).
The reference model file is retained for attribution and numerical parity tests;
the project does not import its Transformers dependency at runtime.

`nmt/minimind2.py` adapts the dense, non-MoE architecture: preserves its parameter
names, tied embeddings, RMSNorm, split-half RoPE, grouped-query attention and
SwiGLU; removes HF wrappers and unused MoE paths; exposes head-mean attention;
uses an offset-aware causal mask for cached generation. Dropout remains zero.

Pretrained weights (not included in the source ZIP):
https://huggingface.co/jingyaogong/MiniMind2-Pytorch/blob/5a8310e48041044afb85ebee03edf133916f1851/pretrain_512.pth

Weight SHA256: `d6b9868ae7626cf14eea85fd4c94a90ba2a92f065ab308fe80ff42c691f91dba`

Tokenizer SHA256: `d98595c6aef70d95f72748582fb9b4f53d76dd58c1ae1dd702ad7c84e1caf5e4`
The tokenizer hash was also verified against the author's MiniMind2-Small repo,
revision `8c0c0de640cd532fee03d329b95a58c56591b5bc`.
The newer tokenizer in `minimind/model/` is incompatible and is not used.

Submission-copy modification: Chinese comments in the reference model were translated into English. Executable syntax was verified unchanged using an AST comparison. The tokenizer remains byte-for-byte unchanged.
