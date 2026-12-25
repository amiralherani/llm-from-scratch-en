# Chapter 32 Exercises: Quantization

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch32` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. At eight bits, what is the distance between grid points for a group whose largest weight is 0.5? What is the largest error? What is it at four bits?
2. Why do we need only 15 values at four bits, from −7 to 7, when four bits are enough for sixteen? What do we gain if we used −8 too, and what do we lose?
3. A model of seven billion weights, at four bits with groups of 128, and the scales in float16. How many gigabytes does it need? How many did it need in bfloat16?

## For practice

4. Quantize all the matrices at four bits with one scale for the whole matrix, but return the rows of the three role tokens in the embedding to their original values in float32. How many answers does the model return to? How much of the size do these three rows cost?
5. Quantize at four bits with groups of 8, 16, 32 and 64. Plot the number of correct answers and the size. Does accuracy improve the smaller the group?
6. Compute, for every matrix, the mean squared error at four bits with one scale per row. Which matrices have the most error? Are they the ones that hurt the answers most?

## For challenge

7. Write **asymmetric quantization**: a scale and a zero point for every row, covering the range from the smallest weight to the largest. Compare it with symmetric quantization at four bits. When does it help?
8. Quantize the **key-value cache** of the last chapter at eight bits, with a scale for every position and every head. Do the replies change? How much does it save per position?

## Answers

1. At eight bits, Q = 127, so the distance is 0.5 / 127 ≈ 0.0039, and the largest error is half of it, about 0.002. At four bits, Q = 7, so the distance is 0.5 / 7 ≈ 0.071, and the largest error about 0.036. So the error at four bits is about eighteen times larger.

2. Four bits are enough for sixteen values, from −8 to 7. But this range is not symmetric: it has −8 and does not have 8. Had we used it, we would need to decide which end takes the largest weight, and zero would no longer be exactly in the middle of the range. We gain a value, and lose symmetry. Many libraries use −8 all the same, because the extra value reduces the error a little.

3. Each weight has four bits, and every 128 weights have a scale of 16 bits: 4 + 16/128 = 4.125 bits per weight. Seven billion weights take 7 × 10⁹ × 4.125 / 8 ≈ 3.6 gigabytes. In bfloat16, 14 gigabytes. So the model shrinks about four times, and fits on an ordinary computer.

4. On our machine, the model returns from 4 answers to 44, and the three role rows in float32 take only 768 bytes: 3 rows × 64 numbers × 4 bytes. On Windows, from 0 to 41. Most of the collapse came from them. What remains of the loss, from 56 to 44 on our machine and from 59 to 41 on Windows, comes from the other matrices with one scale each. This is the idea of LLM.int8(): keep the few that quantization breaks at their full precision, and quantize the rest.

5. On our machine:

| Group size | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Correct answers | 49 | 47 | 51 | 49 |
| Size | 346 KB | 260 KB | 218 KB | 196 KB |

On Windows:

| Group size | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Correct answers | 55 | 57 | 56 | 54 |

Accuracy does not improve steadily as the group shrinks, on either machine: the differences between 47 and 51, and between 54 and 57, are smaller than the difference between two seeds in Chapter 29, so we read nothing in them. The size, though, clearly grows: with groups of 8, the scale alone is four bits per weight, like the number itself. So in our model, groups of 32 or 64 are enough.

6. On our machine, the largest mean squared error is in the query and key matrices, about 3 × 10⁻⁴. The smallest in the value matrices, about 4 × 10⁻⁵, that is, about eight times smaller. But quantizing the value matrix in the second layer alone lowered the answers from 56 to 51, and quantizing the query in the first layer alone did not lower them, but they became 58. On Windows about the same order: the value in the second layer lowered them from 59 to 56, and the query in the first layer to 58. The size of the error in the weights does not say where it hurts. What matters is what passes through the weight, and what is built on its output. That is why methods such as AWQ look at what passes through the weights, not at the weights alone.

7. On our machine, at four bits with one scale per row: asymmetric got 45 right, and symmetric 48. On Windows, 56 and 55. A difference of three questions in one direction, and one question in the other: it did not help. The reason is that our model's weights are nearly symmetric around zero, so the zero point gains nothing, and costs extra rounding of its own. Asymmetric quantization helps when all the values are on one side, like ReLU outputs, or when one end is much farther than the other.

8. On our machine, with a cache quantized at eight bits, all the replies to the validation questions, 110 of 110, match the replies without quantization. On Windows, 109 of 110: one reply changed. When the two top tokens are close, a small error in the cache is enough to flip the top-token choice, and from that position the whole reply differs. The cache per position is 160 bytes instead of 512: for every layer, every key and value, and every head, 16 bytes for the numbers and 4 for the scale. So quantizing the cache at eight bits saves more than two thirds of it here without changing anything, and this is what serving engines do for long contexts.
