# Chapter 4 Exercises: A Map of the Model Before We Build It

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch04` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A design with d = 96 and 6 heads, each 16 long, and `n_kv_heads = 4`. Which of the two conditions holds? Which fails?
2. If we separated the language head from the embedding in the tiny design, how many parameters would it have? What share would the embedding and the head have together?
3. A text of 4 tokens. How many pairs of positions does attention compare in a full [T, T] table? How many pairs if each position were compared only with itself and what comes before it?

## For practice

4. Compute the size of the head's output [B, T, V] in `float32` in the tiny design, when B = 2 and T = 128. Then double T.
5. Change `ffn_hidden_dim` in the tiny design from 192 to 256. How many parameters does it add? What does the feed-forward share become?
6. Two batches: the first has 100 targets with a mean loss of 2, and the second has 20 targets with a mean loss of 5. What is the mean loss per target over the two batches together? Why do we not take the mean of 2 and 5?

## For challenge

7. Use `forward_flops` to compute attention's share of the computation in the reference design at T = 128 and T = 4,096. At roughly what length does attention become half the computation?
8. Build the tiny design with empty PyTorch tensors: a `torch.empty` tensor for every shape in `shapes(tiny)`. Then count their elements with `numel()`. Does the number match 147,776? How many bytes do they actually take?

## Answers

1. The first condition holds: 6 × 16 = 96. The second fails: 6 is not divisible by 4. So `load_model_config` rejects this design.
2. It adds 49,152, so it becomes 196,928 parameters. The embedding and the head together become 49.9% of it.
3. 16 pairs in the full table, and 10 pairs when each position sees itself and what comes before it: 4 × 5 ÷ 2.
4. 2 × 128 × 768 × 4 = 786,432 bytes, that is, 768 kibibytes. With T = 256 it doubles to 1,572,864 bytes.
5. It adds 2 × 3 × 64 × 64 = 24,576 parameters, so the total becomes 172,352, and the feed-forward share 57.0%.
6. (100 × 2 + 20 × 5) ÷ 120 = 2.5. The mean of 2 and 5 is 3.5, and it gives the small batch the same weight even though it has a fifth of the targets. So we sum the whole loss and divide it by the number of all the targets.
7. At 128 about 6%, and at 4,096 about 66%. It becomes half the computation at about 2,100 positions: at 2,048 it reaches 49%. The code is in `lab/chapters/ch04/solutions.py`.
8. Yes: 147,776 elements, taking 591,104 bytes in `float32`, that is, 4 bytes per element. And `torch.empty` takes nothing off that, because it reserves the memory without filling it.
