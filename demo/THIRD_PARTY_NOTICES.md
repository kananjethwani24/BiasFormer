# Third party sources

The demonstration uses the pretrained **ModernBERT-base** model published by
Answer.AI and LightOn at
[answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base).
Its model card declares Apache License 2.0. The source repository revision checked
for this release is `8949b909ec900327062f0ebf497f51aef5e6f0c8`. The deployed
checkpoint adds role-token embeddings and trained prediction heads; it is a
modified downstream model. The frozen backbone file hash and final checkpoint
hash are recorded with the results.

The real demonstration examples derive from Marcel Binz and colleagues'
[Psych-101 dataset](https://huggingface.co/datasets/marcelbinz/Psych-101), whose
dataset card declares Apache License 2.0. The source revision checked is
`611565c66395e2787cd7e3305149bb75dc138024`. The full JSONL source is verified against
SHA-256 `7a370a94084acd6f73f20d6559214683cfadcab8a1f69e369df285ba75ccef01`.
Prepared examples are transformed extracts with explicit target/input separation;
the demonstration archive does not include the full corpus.

Overconfidence label validation uses the original Jansen, Rafferty and Griffiths
2021 grammar source files from [OSF](https://osf.io/er9ms/). Their hashes and the
official answer-key verification are recorded by the existing Person 4 pipeline.
Those raw OSF files are downloaded for reproducibility and are not included in
the demonstration archive.

A copy of Apache License 2.0 is provided in `licenses/APACHE-2.0.txt`. Python,
PyTorch, Transformers, and other dependencies retain their own licenses in their
installed distributions. No third-party logos, web fonts, or remote UI assets are
required by the local demonstration interface.
