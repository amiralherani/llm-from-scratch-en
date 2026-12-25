# Chapter 20 Exercises: Mixed Precision and Gradient Accumulation

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch20` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. In float16 the fraction keeps 10 bits. What is the difference between 1024 and the number after it? Why can float16 not count beyond 2,048 without skipping numbers?
2. A model of a billion parameters. How much memory do the weights, gradients, m and v take at 32 bits? What of them changes with mixed precision as we described it? What changes with gradient accumulation?
3. Three micro-batches: they have 40, 80 and 10 targets, and their mean losses are 5.2, 4.3 and 8.1. What is the loss of the effective batch? What is the mean of the means?

## For practice

4. Add 0.001 a thousand times starting from zero, once in float32, once in bfloat16 and once in float16. What do you find? Why does the sum stop?
5. Train with an effective batch of 12 (two micro-batches of six) for thirty epochs instead of fifteen, with the three seeds. Compare with the batch of 6 in fifteen epochs.
6. Train with an effective batch of 12 for fifteen epochs, but with a learning rate of 0.006 instead of 0.003. Does the larger rate make up for half the steps?

## For challenge

7. Train with mixed precision in float16 instead of bfloat16, once without scaling and once with `torch.amp.GradScaler("cpu")`. Do you find gradients that became zero or infinite? How many times did the scaler change its value?
8. Write a check that confirms that `fit_mixed` with `accum=2` and micro-batches of three, and with `accum=1` and batches of six, give the same gradient at the first step, before any update. Why must they be given the batches in the same order?

## Answers

The third digit after the decimal point may differ on your machine, and the best epoch may differ by one.

1. 1024 = 2¹⁰, and the fraction is 10 bits, so after it comes 1024 × (1 + 2⁻¹⁰) = 1025: the difference is 1. At 2048 = 2¹¹ the difference becomes 2, so after 2048 comes 2050, and 2049 does not exist. So if a step counter were in float16, it would stop increasing by one at 2,048.
2. 10⁹ × 16 bytes = 16 gigabytes for the weights, gradients, m and v. Mixed precision as we described it changes none of them: they are all at 32 bits, and it may add a temporary bfloat16 copy of the weights, 2 gigabytes. Gradient accumulation does not change them either. Both methods save on activations alone. To save the memory of the weights and the optimizer there are other methods: spreading them over more than one processor, or keeping m and v at lower precision.
3. The correct one: (40 × 5.2 + 80 × 4.3 + 10 × 8.1) ÷ 130 = 633 ÷ 130 ≈ 4.869. The mean of the means: (5.2 + 4.3 + 8.1) ÷ 3 ≈ 5.867. Larger by about a whole unit, because the small micro-batch of ten targets took the weight of the one with eighty.
4. In float32 about 0.99999, very close to 1. In float16 about 0.979: every addition is rounded a little, so small errors accumulate. In bfloat16 the sum stops at 0.5: there the gap between two neighbouring numbers becomes about 0.004, so 0.5 + 0.001 is rounded to 0.5 itself, and it no longer changes however much we add. This is what happens to a bfloat16 weight that receives small steps. The code is in `lab/chapters/ch20/solutions.py`.
5. On our machine: 4.326, 4.354 and 4.360, with a mean of 4.347, against 4.348 with the batch of 6. Exactly like it, with about the same number of steps: 240 against 225. But it passed over the data twice as many times.
6. On our machine: 4.442, 4.516 and 4.384, with a mean of 4.447. On the Windows machine: 4.444, 4.614 and 4.425, with a mean of 4.494: the larger rate makes training more affected by computational differences. On both machines it does not make up for it: larger steps are not worth twice the steps.
7. On our machine, with seed 2026 and fifteen epochs: without scaling 4.347, and with the scaler 4.346 (and on the Windows machine 4.353 and 4.340), and no non-finite gradient in any of the 225 steps. The scaler stayed at 65,536 as it began: it met no overflow to shrink it, and did not pass 2,000 consecutive sound steps to double it, its default number. Our small model does not need scaling even in float16. The need for it appears in deep models, where the gradients of the first layers grow very small. The code is in `solutions.py`.
8. The two gradients match up to rounding error. The batches must come in the same order, because the two micro-batches must be the two halves of the same large batch. That is why `chunk_batches` starts each batch from its position in the order of the chunks: with size 3, the first and second batches are the same first six chunks in the order.
