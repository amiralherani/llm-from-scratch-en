# Chapter 6 Exercises: Normalization

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch06` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. How many parameters are in a layer normalization of width 256? Do they change with the text length or the batch size?
2. Why is it wrong to compute the normalization mean over the dimension T in a language model?
3. A vector whose variance is exactly ε. What is the variance of its output before γ and β?

## For practice

4. What is the output of layer normalization for a vector whose numbers are all 7, if β = [1, 2, 3, 4]?
5. Compute the variance of [2, 4, 4, 6] with `v.var()` and with `v.var(correction=0)`. Which gives what layer normalization computes? What is the difference in a vector of 64 numbers?
6. Take a random vector q of 64 numbers. Compare `LayerNorm(64)(q)` with `LayerNorm(64)(1000 * q)`. Then repeat with `0.001 * q` against `q`. Why does the answer differ in the two cases?

## For challenge

7. Run the experiment of Sections 6.1 and 6.5 on 32 layers instead of 16, with the function `stack` in `lab/chapters/ch06/norm.py`. How many times larger is what the last layer receives without normalization? How much is it with it?
8. Write RMSNorm: divide the vector by √(mean(x²) + ε). Compare it with layer normalization on the vector [1, 2, 3, 4], then on the same vector after subtracting its mean. When do they match?

## Answers

1. 2 × 256 = 512 parameters: a scale and a shift for each dimension. They do not change with the text length or the batch size, because γ and β are shared by all the positions.
2. Because the position's mean would include the numbers of later positions, so the position would know something about the future it predicts. Each position's statistics would depend on the text's length and on what comes after it.
3. var ÷ (var + ε) = ε ÷ 2ε = 0.5. This is not a mistake: it is the formula itself.
4. [1, 2, 3, 4]: the vector has equal numbers, so it becomes zero after subtracting the mean, and β remains.
5. `v.var()` gives 2.6667 because it divides by 3, and `correction=0` gives 2 because it divides by 4, which is what the normalization computes. With 64 numbers the ratio between them is 64 ÷ 63, that is, a difference of about 1.6%.
6. With the ordinary q the largest difference between the two outputs is less than 0.0001: normalization does not see the vector's size. With 0.001 × q the difference is about 2. The reason is ε: the variance of 0.001 × q is about 0.000001, a tenth of ε, so ε overwhelms the variance and the output does not get a variance of 1. The code is in `lab/chapters/ch06/solutions.py`.
7. Without normalization the last layer receives a vector of length about 7,400, about 47,000 times larger than what the first received. With normalization all the layers receive between 7.9 and 8.0. The vector itself at the end has length 46.6.
8. On [1, 2, 3, 4] they differ: RMSNorm gives [0.37, 0.73, 1.10, 1.46], all positive because it did not subtract the mean, and layer normalization gives [−1.34, −0.45, 0.45, 1.34]. After subtracting the mean they match, because the mean of the squares becomes the variance itself.
