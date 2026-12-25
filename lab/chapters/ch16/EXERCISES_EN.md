# Chapter 16 Exercises: The Complete Modern Model

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch16` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. The modern model is smaller than the classic one by 16,832 parameters. Break this number down: how much from the position table, how much from GQA, how much from normalization, and how much from the feed-forward network?
2. In the experiment of Section 16.4, the models "-rope" and "-gqa" have the same number of parameters, 197,440. Is this a coincidence?
3. In the add-one experiment the effect of GQA was +0.01, and in Chapter 14 we found no difference. Do the two measurements contradict each other?

## For practice

4. Repeat the comparison of the classic and the modern with seeds 2029 and 2030.
5. Measure the time of one training step for the two models. Which is faster? Why is the answer not enough to say that the modern architecture is faster?
6. Tie the language head to the embedding table in the modern model, as in Section 16.7 but at width 172, and train with the three seeds. How many parameters does tying save, and how much does it cost?

## For challenge

7. In the modern model, use layer normalization but freeze β at zero: `requires_grad_(False)` for every parameter whose name ends in "bias". Compare it with the modern model ("RMSNorm") and with "-rms".
8. Write RMSNorm with β: a shift parameter that starts as zeros and is added after multiplying by γ. Put it in the modern model and train with the three seeds. What do exercises 7 and 8 say together?

## Answers

The numbers in the answers are from our machine. The third digit may differ on yours, and the conclusions do not change.

1. The position table is 128 × 64 = 8,192. GQA: W_k and W_v in each block became 64 × 32 instead of 64 × 64, saving 2 × 2,048 per block, and 8,192 in the two blocks. Normalization: five layers, each of which lost β of width 64, that is, 320. The feed-forward network: 33,088 − 33,024 = 64 per block, that is, 128. The total is 8,192 + 8,192 + 320 + 128 = 16,832.
2. An arithmetic coincidence in our model: the position table is 128 × 64, and what GQA saves in the two blocks is 2 × 2 × 64 × 32. Both are 8,192. In a model with another context length or another number of blocks they are not equal.
3. No. The difference between the two measurements is 0.01, which is the size of what the way of starting and the context change: in Chapter 14 we started the key and value heads from two heads of four, and here from a generator named after the matrix, and the model around it is different. The two measurements say the same thing at their precision: GQA costs only a little, if it costs anything.
4. With seed 2029: the classic 4.495 and the modern 4.393. With seed 2030: 4.474 and 4.387. The difference is −0.10 and −0.09, as in the first three seeds. The code is in `lab/chapters/ch16/solutions.py`.
5. On our machine, with one thread: the classic about 69 milliseconds, and the modern about 41. But a large part of the difference comes from the way of writing: our GELU and layer normalization we wrote by hand, step by step, and SiLU is from PyTorch. Another part comes from size: the modern is 8% smaller. On another machine, Windows, the difference was much smaller: about 36 and 33. So the measurement does not say that the architecture itself is faster, as we saw in Chapters 12 and 15.
6. The model becomes 140,096 parameters, that is, smaller by 49,152, a quarter of the model. The validation loss is 4.519, 4.533 and 4.561, worse than the untied modern model by about 0.12 in every seed. On Windows it came out at 4.513, 4.498 and 4.560: the tied model is more sensitive than others to rounding differences, so seed 2027 differed by 0.035. But it stayed worse by between 0.07 and 0.13 in every seed. For us tying saves a lot and costs a lot. The likely reason is that our vocabulary is small and our data scarce, so a single table with two jobs is too narrow to learn both jobs well.
7. Layer normalization without β: 4.396, 4.412 and 4.450, and its mean is like that of the modern model with RMSNorm (4.418). "-rms", that is, layer normalization with β, was 4.367, 4.388 and 4.404. So subtracting the mean alone gains nothing.
8. RMSNorm with β: 4.386, 4.393 and 4.387, about the same as layer normalization with β. The two exercises together: the whole gain comes from β, not from subtracting the mean. This is what we built the explanation of Section 16.6 on.
