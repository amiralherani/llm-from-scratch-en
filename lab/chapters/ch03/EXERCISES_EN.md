# Chapter 3 Exercises: From IDs to Vectors

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch03` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A batch has five texts, each ten positions long, and each position has a vector of 64 numbers. What is its shape? How many numbers are in it? How many bytes in `float32`?
2. What is the shape of the output of `X @ W` if X has shape [4, 12, 64] and W has shape [64, 32]? Which dimension disappears?
3. In the experiment of Section 3.6, the BOS ID is in all four texts, and each text has a different target. What do you expect to happen to its row?

## For practice

4. Build by hand the batch for two texts whose IDs are [7, 8, 9] and [11]: the input, the target and the mask. Then check with the function `make_batch`.
5. In the gradient example, repeat ID 3 three times instead of ID 2 twice. What is the gradient of row 3? Check with code.
6. Rebuild the four-language batch without the Hindi sentence. What is its shape now? How many padding positions are in it?

## For challenge

7. Sort the texts of the corpus in the training split of Chapter 2 by length, then divide them into batches of four consecutive texts. How many padding positions are there in all the batches, compared with dividing them in their original order?
8. Change the learning rate in the experiment of Section 3.6 to 20, then to 200. What happens to the loss? Why do we not choose the largest possible rate?

## Answers

1. [5, 10, 64], with 3,200 numbers, and 12,800 bytes.
2. [4, 12, 32]. The dimension 64 disappears, because every element of the output is a sum of 64 products.
3. Its row receives gradients from the four texts, pulling it toward conflicting targets, so it learns a compromise. But it is an uneven compromise: after learning it became about [0.88, -0.20, 0.87, -0.21], closer to the targets of the Arabic and Chinese texts. The reason is that its weight in a short text's average is larger: it is a sixth of the Arabic text, and one part in 45 of the Hindi text. The loss falls all the same, because the other rows of each text make up for it. The code is in `lab/chapters/ch03/solutions.py`.
4. The first row: the input [257, 7, 8, 9], the target [7, 8, 9, 258], and the mask all True. The second row: the input [257, 11, 256, 256], the target [11, 258, -100, -100], and the mask True, True, False and False.
5. Threes in row 3: every element in it is 3.
6. [3, 16]: the longest text is the Chinese one with 15 tokens, plus BOS. It has 13 padding positions out of 48, after 100 out of 180.
7. In the original order 1,130 padding positions, and after sorting by length 74, about fifteen times fewer. The code is in `lab/chapters/ch03/solutions.py`. That is why training programs group texts of similar length together, and we will return to this in the data-loading chapters.
8. With 20 the loss falls faster: 0.0106 after ten steps. With 200 the loss jumps after ten steps to about 15 billion, then becomes `inf`, that is, infinity. A large step overshoots the bottom and moves further from it every time. There is no rate that is right for every problem, so we try and measure, and we will return to this in the training chapters.
