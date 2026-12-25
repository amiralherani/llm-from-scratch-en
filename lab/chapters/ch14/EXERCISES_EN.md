# Chapter 14 Exercises: Grouped-Query Attention (GQA)

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch14` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A model with 32 layers, 32 query heads, a head width of 128, and every number stored in two bytes. How much key-value memory does it need for a text of 8,192 tokens with ordinary attention? With GQA with eight heads?
2. In GQA with two heads, how many parameters are in W_k for one block of our model? Why do we not change W_q and W_o?
3. Why do we apply RoPE to the keys before repeating them, not after? Does the output change?

## For practice

4. Write `kv_cache_bytes` for our model with 4, then 2, then 1 heads, and a text of 128 tokens at 32-bit precision. Then compute how many texts fit in 1 gigabyte in each case.
5. Repeat the comparison of Section 14.4 with seeds 2029 and 2030.
6. Measure the time of one training step, a forward and backward pass, for the three versions on one batch. Is GQA faster?

## For challenge

7. Train a model with four key-value heads to its best state. Then convert it to one head in two ways: with the first head of each group, and with the mean of the group's heads. Measure the validation loss right after the conversion, then after two epochs of training at a rate of 0.001. Which way is better? This is **uptraining**.
8. In a trained MQA model, measure for each pair of the four heads how much their attention weights differ: half the sum of the absolute differences between the two distributions, at each position. This is a number between 0 (the two distributions are identical) and 1 (they do not overlap). Have the heads become alike?

## Answers

1. With ordinary attention: 2 × 32 × 32 × 128 × 8,192 × 2 = about 4.3 gigabytes. With GQA with eight heads: a quarter, about 1.07 gigabytes. This is for a single text.
2. 64 × 32 = 2,048 parameters instead of 4,096. We do not change W_q because the queries remain for each head: this is what keeps each head's question. Nor W_o, because the output is still H heads of width d_h.
3. The output does not change: repeating copies the head as it is, and RoPE rotates every head by the same angles, so there is no difference between rotating then copying or copying then rotating. But rotating before repeating is cheaper, because it rotates fewer heads. In the key-value cache we store the keys after the rotation and before the repetition, so we store less.
4. With four heads 131,072 bytes per text, so about 7,600 texts fit in a gigabyte. With two heads 65,536 bytes, about 15,300 texts. With one head 32,768 bytes, about 30,500 texts. So every halving of the key-value heads doubles the number of texts that fit in the same memory.
5. With seed 2029: 4.467, then 4.445, then 4.443. With seed 2030: 4.424, then 4.409, then 4.399. The two shared versions are slightly better here, by about 0.02. With the first three seeds, the mean difference over the five seeds became about −0.009 for GQA, and about −0.009 for MQA, that is, less than the seed's variation alone. No loss, and no gain to read. The code is in `lab/chapters/ch14/solutions.py`.
6. On our machine, with one thread: about 49 milliseconds with four heads, 49 with two heads, and 46 with one head. No difference worth mentioning, as we expected in Section 14.5: the attention scores are still computed for every query head, and repeating copies the keys. Times differ from one machine to another.
7. The model trained with four heads: 4.43. Right after converting to one head: 4.64 with the first head, and 4.56 with the mean. After two epochs: 4.42 with the first head, and 4.39 with the mean. The conversion loses a little at first, a short training recovers the whole loss, and the mean is better at both stages. This is what Ainslie and colleagues found: the mean keeps more of the four heads' information than a single one of them keeps.
8. In the first block each pair of heads differs by between 0.18 and 0.21, and in the second between 0.20 and 0.44. That is, every two heads put between a fifth and about a half of their attention on different positions, even though their keys are the same. So the heads did not become copies: the different queries alone are enough to attend to different places.
