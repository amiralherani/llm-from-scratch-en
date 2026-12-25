# Chapter 19 Exercises: The Learning Process

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch19` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A parameter whose value is 2, whose gradient at the first step is 0.5, with lr = 0.01 and wd = 0.1. Compute by hand its value after one AdamW step, with bias correction. Then compute it without the correction.
2. Why does v need correction for longer than m? After how many steps is each of them 99% full?
3. Our model has 189,248 parameters. How many bytes does AdamW keep for m and v at 32-bit precision? For a model of 7 billion parameters?

## For practice

4. Train with AdamW at a constant rate of 0.001, then 0.01, with seed 2026, and compare with 0.003.
5. Try the plain step at rates of 0.1, 0.3, 1 and 3, and momentum at rates of 0.01, 0.03, 0.1 and 0.3, with seed 2026. Which is best? What happens at the large rates?
6. Turn off gradient clipping, and train eight epochs at a constant rate of 0.01, then 0.03, once without warmup and once with a one-epoch warmup. Does warmup help here?

## For challenge

7. Write `step` in PyTorch's own order: the decay first, then `m.lerp_(g, 1 - b1)`, then `v.mul_(b2).addcmul_(g, g, value=1 - b2)`, then the denominator `(v.sqrt() / sqrt(1 - b2 ** t)).add_(eps)`, then `p.addcdiv_(m, denom, value=-lr / (1 - b1 ** t))`. Repeat the comparison of Section 19.5. What is the largest difference after 45 steps?
8. In many models, such as Llama, b2 = 0.95, not 0.999. Train with it with the three seeds and compare. Then try not decaying the one-dimensional parameters, that is, the normalization scales.

## Answers

The third digit after the decimal point may differ on your machine, and the best epoch may differ by one.

1. With the correction: m̂ = 0.5 and v̂ = 0.25, so the step is 0.01 × 0.5 ÷ 0.5 = 0.01. The decay makes 2 × (1 − 0.01 × 0.1) = 1.998. The value is 1.998 − 0.01 = 1.988. Without the correction: m = 0.05 and v = 0.00025, whose root is 0.0158, so the step is 0.01 × 0.05 ÷ 0.0158 ≈ 0.0316, and the value 1.998 − 0.0316 ≈ 1.966: a step 3.16 times larger.
2. Because v forgets more slowly, so it needs more steps to fill. m is 99% full when 0.9^t = 0.01, that is, after 44 steps. And v when 0.999^t = 0.01, that is, after 4,603 steps. Our whole training is fewer than 300.
3. 189,248 × 2 × 4 = 1,513,984 bytes, about 1.5 megabytes. For a model of 7 billion: 7 × 10⁹ × 8 = 56 gigabytes for m and v alone, on top of 28 for the weights and 28 for the gradients. That is why such a model is trained on more than one processor, or at lower precision, as in the next chapter.
4. On our machine: with 0.001 a loss of 4.312 at epoch 18, slightly better than 0.003 (4.332 at epoch 10), but it needs about twice the epochs. With 0.01 a loss of 4.763 (and 4.744 on the Windows machine), much worse: the steps are too large to descend to the bottom. The code is in `lab/chapters/ch19/solutions.py`.
5. The plain step: 4.597 with 0.1 (it reached the forty-epoch limit without finishing), 4.389 with 0.3, 4.426 with 1, and 4.741 with 3. Momentum: 4.562 with 0.01, 4.403 with 0.03, 4.402 with 0.1, and 4.617 with 0.3. The best is 0.3 for the plain step and 0.1 with momentum. At the large rates the result differs from one machine to another: with 1, the plain step gave 4.426 on our machine and 4.686 on the Windows machine. A large rate makes training sensitive to the smallest difference in computation, and this is another sign that it is large. Note that the plain step's rate is a hundred times larger than AdamW's: our model's gradients are small, Adam divides by them, and the plain step does not.
6. On our machine, after eight epochs: with 0.01 without warmup 5.199, and with warmup 5.054. With 0.03 without warmup 5.130, and with warmup 5.143. On the Windows machine: 5.121 and 4.824, then 5.144 and 5.128. The numbers differ a lot between the two machines, because training at these rates is unstable. But the direction is the same: warmup helped with 0.01, and did not help with 0.03. Both rates are large for our model, and the loss is far from 4.33. So warmup protects the first steps, but it does not fix a large rate throughout training.
7. Exactly zero in all forty-five steps. So the difference you saw in Section 19.5 came from the order of computation alone.
8. On our machine, with b2 = 0.95: 4.322, 4.365 and 4.381, against 4.332, 4.368 and 4.386 with 0.999: better in the three seeds, by a difference of about 0.005. But on the Windows machine it was worse with seed 2027 (4.377). Without decaying the scales: 4.335, 4.372 and 4.396 on our machine, slightly worse, and on Windows better in one seed. The two differences are too small to judge with three seeds: they have no clear effect on our model. The effect of b2 = 0.95 appears in long training: v forgets faster, so it follows the change in the gradients.
