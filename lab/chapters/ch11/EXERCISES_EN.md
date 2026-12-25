# Chapter 11 Exercises: Real Training

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch11` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. In Section 11.2, had we used a patience of 1 instead of 3, when would training have stopped? Which model would `fit` have returned? With a patience of 10?
2. A model whose perplexity on validation is 90, and whose vocabulary is 768. What does the perplexity mean here? Why do you not compare its perplexity with that of a model whose vocabulary is 32,000?
3. Why do we count the steps that needed clipping? What does it tell you that their share is 0.26 in the short training, and 0.75 had we completed the thirty epochs with the same initialization?

## For practice

4. Repeat the training of Section 11.4 with a learning rate of 0.001, then 0.01. Which epoch is best in each, and what is the best validation loss?
5. Repeat the training of Section 11.4 without clipping: make `clip` a very large number. Does the result change?
6. With the default initialization, shrink only one table to a standard deviation of 0.02: once the position table, and once the token table. What happens to the best validation loss each time?

## For challenge

7. Compute the validation loss for each language separately, for the best transformer and for the bigram model. Is the difference between the two models equal in the two languages? Use `read_jsonl` and `split_by_group` from Chapter 2 to find each text's language.
8. Write a function that computes the model's mean loss on a single sentence. Then compare a correct sentence with the same words in reversed order, in Arabic and in English.

## Answers

1. With a patience of 1 it stops after epoch 10, the first epoch after the best without improvement, and returns the same epoch 9 model. With a patience of 10 it stops after epoch 19, and returns the same model too. Patience does not change the result here, because the validation loss never fell again after epoch 9. It changes the time alone.
2. The model is as uncertain as if it were choosing equally among 90 tokens at every position, out of 768. Perplexity is measured per token, and a token in a vocabulary of 32,000 is longer on average, so it covers more of the text. So the two perplexities do not measure the same thing, as we said in Chapter 5.
3. To know whether clipping works at all or is a limit never reached. In the short training about a quarter of the steps were clipped. In the thirty epochs three quarters of them were clipped: the gradient's length exceeds 1 more often as memorization advances. A growing share like this is a signal worth watching, and we learn to read it in Chapter 22.
4. With a rate of 0.001 the best epoch was 14 and the validation loss 4.52. With a rate of 0.01 the loss was 4.84, at epoch 10 on Linux and 11 on Windows: the two epochs are very close, so a small rounding difference swapped their order. The smaller rate reaches about the same result in twice the epochs, and the larger reaches a worse result. The code is in `lab/chapters/ch11/solutions.py`.
5. It does not change: the best epoch is 7 and the loss 4.50. The reason is in AdamW: it divides each parameter's step by the size of its recent gradients, so if we shrink the whole gradient by a ratio, the step changes little. Clipping here is insurance for larger models and longer training, in which gradients much larger than 1 appear, not a remedy for a problem we saw.
6. Shrinking the position table alone, the best validation loss fell to 4.57, close to the whole small initialization (4.50). Shrinking the token table alone, it worsened to 5.04. So what matters here is the ratio of the two tables: when the position embedding is large relative to the token embedding, it covers up the token's identity.
7. The transformer: 4.49 in Arabic and 4.51 in English. The bigram model: 5.14 in Arabic and 4.90 in English. The transformer improved more in Arabic (0.65 against 0.39), until the two languages became close. The likely reason is that an Arabic word splits into more tokens, so the last token alone knows less about it, and context helps more.
8. The Arabic sentence *yata'allam al-namudhaj min al-bayanat.* ("The model learns from data."): 3.86 in its order and 5.35 reversed. The English "The model learns from data.": 3.62 and 4.83. The model knows something about the order of words, not about the words alone.
