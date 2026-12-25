# Chapter 17 Exercises: Fast Attention

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch17` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A model with 32 heads, and a text of 8,192 tokens, at 16-bit precision. What is the size of a single score matrix for one layer? If the model were 32 layers, and we kept one matrix per layer?
2. Why does the fast function not return the attention weights? What do you do if you need them?
3. Compute online softmax by hand on two blocks: the first has the scores [1, 3], and the second [2, 5]. Write m and l after each block. Then compare the final l with Σ exp(sⱼ − 5) over the four scores.

## For practice

4. Measure the time of the modern model's full training, once with our attention and once with the fast function. Does it differ? Why?
5. In PyTorch 2.5 the function accepts `enable_gqa=True`, so it takes keys and values with fewer heads without our repeating them. Compare it with repeating and then the function: is the output the same? How much does each keep?
6. Run `online_attention` on a text of 1,024 tokens with blocks of 32, 128 and 512, without gradients. Compute the size of the largest score tensor in each case, and measure the time. Compare with full attention.

## For challenge

7. Train with `online_attention`: do its gradients match those of full attention? How many tensors does it keep for the backward pass, compared with full attention and the fast function?
8. Measure what the whole modern model keeps for one batch of our data, once with our attention and once with the fast function. How much of what is kept comes from attention?

## Answers

1. 32 × 8,192 × 8,192 × 2 bytes = about 4.3 gigabytes, for one layer and one text. In 32 layers: 137 gigabytes. That is why a model with this context is not trained without a kernel such as FlashAttention.
2. Because the weights are the very [T, T] matrix that the function avoids building. Were it to return them, it would build and keep them, and the benefit would be lost. So if you need them for analysis, use our attention from Chapter 8 on a short text.
3. m and l after each block, then the direct computation:

```text
block 1:  m  = 3   l  = exp(1-3) + exp(3-3)                    = 1.135
block 2:  m' = 5   l' = 1.135 * exp(3-5) + exp(2-5) + exp(5-5)
                      = 0.154 + 0.050 + 1                      = 1.204
direct:   exp(1-5) + exp(3-5) + exp(2-5) + exp(5-5)            = 1.204
```

   The final l equals the direct computation. The number 1.135 × exp(3 − 5) is the correction step: the first block's sum rescaled to the new largest score.

4. On our machine: 9.0 seconds with our attention, and 9.4 with the fast function, and the same result: epoch 7 and a loss of 4.3951. No difference, because our texts are short and attention is a small part of the computation. The code is in `lab/chapters/ch17/solutions.py`.
5. The output is the same. But what `enable_gqa=True` keeps on our machine is larger: about 1,245 kilobytes against 266 with repeating. The reason is that PyTorch did not choose the FlashAttention kernel with this option on the CPU, but computed the ordinary way, so it kept the weight matrix. The option that looks more economical may choose a slower path. Always check: the name of `grad_fn` tells you what was chosen.
6. The largest score tensor: 0.52 megabytes with blocks of 32, 2.1 with blocks of 128, 8.4 with blocks of 512, and 16.8 for full attention. The time on our machine: about 65, 44 and 47 milliseconds with blocks, and 21 for full attention. Our block version saves memory and loses time, because the loop is in Python. Small blocks are slower, because the loop is longer.
7. The gradients match full attention. But our version keeps 38 megabytes at 1,024 tokens, more than full attention (19), because PyTorch keeps every block's tensors: the scores, the exponentials and the correction. The fast function keeps only 1.1. So saving memory in training does not come from blocks alone, but from recomputing in the backward pass, and this is what we cannot write with ordinary PyTorch operations.
8. For a batch of shape [8, 111]: 16.8 megabytes with our attention, and 14.7 with the fast function. Attention here is only about an eighth of what is kept, and the rest comes from the feed-forward network, the language head and normalization. With longer texts it turns around, because attention alone grows with the square of the length.
