# Chapter 40 Exercises: The Birth of the Final Model

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch40` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why do we put the tokenizer in the release, when the model reads only numbers?
2. The hash reveals that a file changed. Does it reveal who changed it? What do we need in order to know that the release truly comes from its maker?
3. Why do we not write the best of the three seeds on the card, and write the seed we released instead?

## For practice

4. Flip the same bit in a copy of `model.pt`, then load the weights with `torch.load` directly, without `verify`. Does loading fail? Do the answers on the frozen set change?
5. In a copy of `card.json`, change the number correct from 40 to 60, without touching `SHA256SUMS`. What happens when you load the release? Why do we hash the card too?
6. Release the fine-tuned base model instead of the new one, by changing `params` in the `release` stage to `{"size": "small", "seed": 2026}`. Which stages are rerun? What changes on the card?

## For challenge

7. Write `ask_with_tool`: if the question is an addition, let the host compute it as in Chapter 35, and otherwise ask the model. How many addition questions of the frozen set does the release get right now?
8. Write a seventh item for the release checklist: that every file in `card.json` under `lineage` still has the hash in the run folder that was written. Then change one of these files, and see whether the item reveals it before you rerun the pipeline.

## Answers

1. Because the model reads numbers, and a person writes text. Only the tokenizer knows which number belongs to which piece of text. Had someone loaded our weights with another tokenizer, even with the same vocabulary size, 2048, the model would read numbers that do not mean to it what it learned, and would write numbers that read as other text. The mistake does not appear as a message: it appears as text without meaning. So the weights and the tokenizer are one file in meaning, even if they are two files.
2. No. The hash says that the file is the file whose hash was written, not who wrote it. Whoever changed `model.pt` can change `SHA256SUMS` with it, so the hashes match. To know that the release comes from its maker, we need a signature: the maker signs the hashes file with a secret key no one else has, and the recipient verifies with a published public key. This is what those who publish programs and models for people do, and we did not do it here.
3. Because the card describes the file that is in the folder, not the best we saw. Had we written 41, the number of seed 2027, and released seed 2026, the card would describe another model. Had we released seed 2027 because it is the best, we would have chosen with the frozen set, as we said in the last chapter. So we write the number of what we released, and write with it the numbers of the three seeds, so the reader knows how much the result changes with the seed.
4. Loading does not fail. The bit fell in one of the weights of `blocks.2.ffn.down.weight`, in the feed-forward network of the third block, so one number of 1.25 million changed. On the frozen set, not one of 120 answers changed, on both machines. The damaged model works like the sound one in everything we measured. This is exactly what makes it dangerous: we do not know what changed in questions we did not ask, and we do not know whether the next change will be in a bigger bit. The hash reveals it before any question.
5. `verify` returns `['card.json']`, so `load_release` refuses to load. Had we not hashed the card, someone could write 60 correct in it, with the weights sound, and whoever reads it would believe it. The card is part of the release like the weights: whoever receives it decides with it whether to use it.
6. The release stage alone is rerun, because its parameters changed, and nothing before it changed. The card changes with it: 353,472 parameters, and 25 correct of 120 on our machine, and 17 on Windows. But look at the stage's inputs: we wrote `sft39/big2026/best.pt` in them, and the stage now reads `sft39/small2026/best.pt`. This is a hidden input, like the one we found in Chapter 37: had the small model changed, the pipeline would not rerun the release. The remedy is to write the inputs from the parameters, not by hand.
7. The frozen set has 24 addition questions. The release alone got two of them right, and with the host it got 24: all of them, on both machines. But note who knows the answer. It is the program that read the question, saw the word *majmu'* ("sum") or "sum" and two numbers, and added them. The model learned nothing, and the rule is in our program. In Chapter 35, we taught the model to request the tool itself, so it was the one deciding when to compute. That is harder, and closer to what large models do.
8. The new item computes the hash of every file in `lineage`, and compares it with what was written on the card. Before the change nothing differs. After we added an empty line to `instructions/train.jsonl`, the item revealed it: `['instructions/train.jsonl']`, before we reran the pipeline. The release no longer describes what is in the run folder. Then we restored the file as it was, and the item came back empty. This item is useful to whoever works in the same folder after the release: it tells them that what they see before them is no longer what the released model came from.
