# Chapter 7 Exercises: Attention

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch07` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Q has shape [2, 7, 8], K has shape [2, 5, 8], and V has shape [2, 5, 12]. What is the shape of the weights? What is the shape of the output? By what number do we divide the scores?
2. A self-attention whose input width is d = 96, with d_k = 24 and d_v = 32, without `bias`. How many parameters are in its three projections? Does the number change with the text length?
3. In the worked example of Section 7.4, mask the third key. What are the new weights? What is the output?

## For practice

4. A tensor of zero scores with shape [1, 2, 3]. Apply softmax once on `dim=-1` and once on `dim=1`. What is the sum of each row in the two cases? Why does the shape not reveal the mistake?
5. Create a new bag model with width d = 256 instead of 16, and do not train it. Compute the attention weights for all the examples once with division by √d_k and once without it. What is the mean of the largest weight in each row?
6. A model that sees only the question always chooses the answer that was most frequent for this question in training. Compute its hit rate on training and on the held-out examples. Why do the two rates differ so much?

## For challenge

7. Compute `attention` on a row whose keys are all masked. What comes out? Suggest a way to prevent that before it reaches softmax.
8. Add to the bag model an `nn.Embedding(4, 16)` layer for each word's position, and add it to the word's embedding. Then change the task: the answer is always the first word in the bag, whatever the question. Does the model solve it without the position embedding? With it?

## Answers

1. The weights are [2, 7, 5]: for each of the seven queries a weight for each of the five keys. The output is [2, 7, 12]: for each query a mix of the values at their width. We divide by √8, the width of the query and the key.
2. 96 × (24 + 24 + 32) = 7,680 parameters. It does not change with the text length, because the same matrices are multiplied at every position.
3. The two scores [1, 0] remain, so the weights become [0.7311, 0.2689, 0], and the output [0.7311, 0.2689]. Had we taken the old weights and then zeroed the third, their sum would be 0.69, not 1: masking comes before softmax, not after it.
4. On `dim=-1` every element is 1/3 and the sum of each row is 1. On `dim=1` every element is 1/2, so the row's sum is 1.5. The shape is [1, 2, 3] in both cases, so only checking the values reveals the mistake: the sum of each row must be 1.
5. With the division about 0.34, close to the 0.25 that equal weights over four positions give: the model starts out looking at all the positions. Without the division about 0.88: before any training, nearly every row gives a single position all its weight, at random, and the gradient nearly stops for the other positions. The code is in `lab/chapters/ch07/solutions.py`.
6. On training 26.1%, and on the held-out examples 8.3%. Every held-out example contains *azraq* ("blue") and "horse", so the answer to its colour and animal questions is always one of these two words, and they are the least frequent words in training, because we held out their examples together. So the model never chooses them, and it hits only on the fruit questions, a quarter of the time: a third of the questions × a quarter = 8.3%.
7. `nan` comes out in the weights and the output. The solution is to check the mask before computing: if a row has not a single real key, we reject the batch with a clear message, as the project version does.
8. Without the position embedding it hits on 33.3% of the held-out examples, that is, it guesses among the bag's three words: attention does not know which word is the first. With the position embedding it hits on all of them. The code is in `solutions.py`.
