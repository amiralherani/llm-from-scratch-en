# The trained weights: a convenience only

These are the weights of the models we trained in the book, on the cloud machine on which its numbers were measured. They are a convenience only: for whoever wants to continue a chapter without waiting for the training before it, or to compare their result with ours. The point is that you train them yourself, as the book explains, since the training itself is the lesson.

| File | From chapter | What it is |
|---|---|---|
| `data/web_tokens/merges.json` | 23 | The merge rules of the 2048-token tokenizer, with which all the weights are read |
| `data/pretrain/best.pt` | 23 | The base model after pretraining |
| `data/sft/best.pt` | 25 | The model after instruction tuning |
| `data/dpo/dpo_sft/best.pt` | 26 | DPO with the tuning loss |
| `data/grpo/last.pt` | 28 | The model after GRPO |
| `data/tools/best.pt` | 35 | The model that learned to call tools |
| `data/pipeline/run/big/best.pt` | 38 | The larger model, 1,250,432 parameters, after the final pretraining |
| `data/pipeline/run/release/` | 40 | The whole release: the weights, the tokenizer, the config, the model card and the fingerprints |

## Using them

Copy the `weights/data` folder to `lab/data`, and each chapter finds the file it expects in its place:

```bash
cp -r weights/data/. lab/data/
```

Then check that the files arrived as they are:

```bash
cd weights && sha256sum -c SHA256SUMS.txt
```

Your own weights, if you train them on your machine, will not match these byte for byte: the order of floating-point operations differs between processors, as the book explains. But their numbers will be close to its numbers.

These weights are the same files as in the Arabic edition's lab, byte for byte: the English lab trained them again on our machine and got the very same bytes. Only the release's model card differs, since the English lab writes it in English.

## The data

These models were trained on samples of FineWeb and FineWeb-2, under the ODC-By 1.0 license. We do not upload the texts themselves: Chapter 23 downloads them.
