# Chapter 15 Exercises: The Gated Feed-Forward Network (SwiGLU)

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch15` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. In a model of width d = 4096, the old feed-forward network had a width of 4 × 4096 = 16,384 and no biases. What is the width of SwiGLU with the same budget? Llama 7B uses 11,008. Why is it not exactly equal?
2. Why does SwiGLU not need biases in order to be able to close a neuron?
3. If a neuron's gate is exactly zero, what is the gradient of the loss with respect to that neuron's row in the up matrix? What does that mean during training?

## For practice

4. Measure the time of one training step for the four versions. Is SwiGLU slower than GELU at the same budget?
5. Repeat the comparison of Section 15.5 with seeds 2029 and 2030.
6. Start the GELU feed-forward network with biases as PyTorch starts it: uniform numbers between ±1/√(number of inputs), instead of zeros. Repeat GELU at width 256 and at width 384 with the five seeds. Does SwiGLU stay better?

## For challenge

7. Try other functions for the gate at width 172: the sigmoid, ReLU, GELU, and no function. Compare them with SiLU with the three seeds.
8. Write an ordinary feed-forward network of width 256, but with SiLU instead of GELU, without a gate. Compare it with GELU at width 256. What does the result say about the source of SwiGLU's win?

## Answers

The numbers in the answers are from our machine. The third digit may differ on yours, as we explained in Section 15.5, and the conclusions do not change.

1. Without biases: 2 × 4096 × 16,384 = 3 × 4096 × f, so f = 2 × 16,384 ÷ 3 ≈ 10,923. Llama rounds it up to the nearest multiple of 256: 11,008 = 43 × 256. The reason is the speed of computation on graphics processors, not the budget.
2. Because the gate is computed from the input with a full matrix: it is enough for gate(x) to be large and negative, or zero, for some neuron to close. The matrix can make it so for some inputs and not others. In an ordinary feed-forward network, closing a neuron at all small inputs needs a bias, whereas here the closing comes from the multiplication.
3. Zero. The output is silu(0) × up(x) = 0 × up(x), so the output does not change however up(x) changes, so its row in up has no gradient. That is, a closed gate does not only close the value, but stops the learning of that neuron's second path, at that input. The gate itself keeps learning, because the derivative of SiLU at zero is not zero.
4. On our machine, with one thread: GELU at width 256 about 72 milliseconds, at width 384 about 71, SwiGLU at width 172 about 59, and at width 256 about 66. SwiGLU is not slower here, but faster. But do not build much on this: our GELU is the function we wrote in Chapter 9, step by step, and `F.silu` is PyTorch's function written in a faster language. The time measures the way of writing as much as it measures the design, as we saw in exercise 4 of Chapter 12. Times differ from one machine to another. The code is in `lab/chapters/ch15/solutions.py`.
5. With seed 2029: 4.480, then 4.465, then 4.423, then 4.396. With seed 2030: 4.403, then 4.485, then 4.347, then 4.382. SwiGLU at width 172 is better than GELU at width 256 by 0.057 and 0.056. The larger budget differs between the two seeds: GELU at width 384 is worse by 0.08 with seed 2030. So size does not help consistently, and the gate does help consistently.
6. With PyTorch's biases, GELU at width 256 became 4.448, 4.466, 4.452, 4.465 and 4.419, with a mean about 0.02 better than the zero biases. At width 384: 4.475, 4.486, 4.464, 4.468 and 4.457, that is, not better than 256. SwiGLU at width 172 is better than GELU at width 256 in all five seeds, by between 0.035 and 0.072. So the way of starting changes a little, and does not change the result.
7. The means over the three seeds: the sigmoid 4.466, ReLU 4.412, GELU 4.404, SiLU 4.407, and no function 4.415. Four of them are close, and the differences between them are smaller than the seed's variation. Even the gate without a function, that is, the product of two linear paths, came out like them. Only the sigmoid is worse, because it gives only numbers between 0 and 1, so it cannot enlarge the value or flip its sign. This resembles what Shazeer found in larger models.
8. SiLU without a gate: 4.467, 4.463 and 4.472, and GELU at width 256: 4.483, 4.484 and 4.488. A small difference, about 0.02, much smaller than SwiGLU's difference (about 0.08). So most of the win does not come from replacing the function, but from the gate.
