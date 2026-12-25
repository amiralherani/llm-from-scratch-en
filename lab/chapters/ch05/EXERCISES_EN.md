# Chapter 5 Exercises: A First Language Model

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch05` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. In the table of the five sentences: what is the probability of *al-qahwa* ("coffee") after *uhibbu* ("I like")? What is the probability of the whole sentence "I like tea"? What is its perplexity?
2. Why does the perplexity of a model that gives every token 1/V equal exactly the number V?
3. Add 10 to every score in the row [0, 1, 2]. Why do the softmax probabilities not change?

## For practice

4. A batch has 500 positions, 400 of them real targets, and the model is a table of zeros. What is the correct loss? What comes out if we divide the sum by 500?
5. A bigram model with a vocabulary of 8,192 IDs. How many parameters does it have? How many mebibytes in `float32`? How much does it need for training with AdamW, by the rule of 16 bytes per parameter from Chapter 4? Compare it with the reference model.
6. Run `generate` on the beginning *al-dhaka' al-istina'i* ("artificial intelligence") with seed 2027 and temperatures 0.5, 0.8 and 2.0. What changes?

## For challenge

7. Write a function `accuracy` that computes the share of real positions in which the top-scoring token is the correct target. What is it on validation and training for the model of epoch 25? Why is it not enough on its own as a measure?
8. Counting pairs of tokens came before: count the triples, that is, every two tokens and the token after them, in training. How many of the validation triples did not appear in training? What does that say about a model that looks at two tokens by counting?

## Answers

1. 1/2. The probability of "I like tea" = 2/5 × 1 × 1/2 × 1 = 0.2, like *ana uhibbu al-shay* ("I like tea" in Arabic). But its pairs differ: the greatest doubt in it is at its start, between *ana* ("I" in Arabic) and "I". Its perplexity is 1.495, like the Arabic sentence too: each of the two sentences has four pairs, and the product of their probabilities is 0.2.
2. Because the loss of every target is −ln(1/V) = ln V, so its mean is ln V, and e raised to ln V is V.
3. e^(z + 10) = e^z × e^10. Both the numerator and the denominator are multiplied by e^10, and it cancels. What matters is the differences between the scores, not the scores themselves.
4. The correct loss is 400 × ln 768 ÷ 400 = 6.644. Dividing by 500 gives 0.8 × 6.644 = 5.315, as if the model had improved when it had not changed.
5. 8,192 × 8,192 = 67,108,864 parameters, that is, 256 mebibytes in `float32`, and about 1 gibibyte for training. That is 5.2 times the whole reference model (12,884,352 parameters), which sees everything before the token, not the last token alone.
6. With τ = 0.5: *al-dhaka' al-istina'i wal-tab bi'a al-waraqa, bayn al-farq. la yumkin tafsir awdahmulu khaff* (Arabic text that is mostly real words without meaning): more correct words, and pieces common in training. With 0.8, the text you saw in Section 5.9. With 2.0 the text fills with � marks, Latin letters and control symbols: rare tokens got a large share. The code is in `lab/chapters/ch05/solutions.py`.
7. 174 out of 1,452 on validation, that is, 12.0%, and 2,049 out of 11,522 on training, that is, 17.8%. Accuracy looks only at the first token: a model that gives the correct target a probability of 0.4 in second place, and a model that gives it 0.0001, get the same accuracy. The loss tells them apart.
8. 1,167 out of 1,452, that is, 80%, against 40% for pairs. Every token we add to what counting looks at makes most of what we ask about something we have not seen. That is why modern models do not count, but learn vectors.
