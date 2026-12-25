# Chapter 2 Exercises: Data We Can Trust

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch02` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. You have a book of a hundred paragraphs, and you want to measure the tokenizer on books it has not seen. May you distribute the paragraphs across the splits at random? What is the right group here?
2. A text has 60 bytes and 30 characters, and a tokenizer encoded it in 20 tokens. Compute bytes per token, and tokens per character. Then compute them for the byte baseline on the same text.
3. One tokenizer gave, on validation, 0.4 tokens per byte for Arabic and 0.6 for English, and another gave 0.5 and 0.5. Which does the balanced mean choose? If they tie, may we decide with the test?

## For practice

4. Repeat the experiment of Section 2.4 with five copies, then ten, then fifteen. How many rules go each time to pieces that appear only in the two documents? When do the two documents become two tokens?
5. Change the seed in `split_by_group` to 7. Does each split keep the same number of documents for each language? Why?
6. Add to the comparison of Section 2.7 a tokenizer that learned from articles 1 to 24 in English and Arabic alone, with a thousand rules. How does the cost of Spanish and French change?

## For challenge

7. Write a function `split_report(splits)` that checks that every language has at least five documents in validation and test, and raises an exception with a clear message if not. Try it on the simple remainder split of Section 2.5.
8. Normalize the whole corpus to NFC form, then train the tokenizer with a cap of 768. Do the tokens of the validation split change? Explain the result by the number of documents the normalization changed.

## Answers

1. No. The paragraphs of a single book share the author and the style, so if they were spread across the splits, we would be measuring on a book the tokenizer has seen. The group is the book, and all its paragraphs go in one split.
2. 60 ÷ 20 = 3 bytes per token, and 20 ÷ 30 ≈ 0.67 tokens per character. For the byte baseline, 60 tokens: one byte per token, and 60 ÷ 30 = 2 tokens per character.
3. The first's mean is (0.4 + 0.6) ÷ 2 = 0.5, and the second's is 0.5 too. They tie, so we decide by a rule we write before measuring, such as preferring the smaller vocabulary. We never decide with the test, or it becomes a second validation set.
4. With five copies: zero rules. With ten: 9 rules. With fifteen: 105 rules, and each document becomes a single token. The effect does not grow gradually, but jumps: as long as the two documents' pairs are less frequent than the corpus's most common pairs, they win no rule. Once they pass them, they win them all. The critical number depends on the corpus size, so with a larger corpus memorization needs more copies. The code is in `lab/chapters/ch02/solutions.py`.
5. Yes: 58, 7 and 7 for each language, whatever the seed, because the stratified split takes a fixed number from each stratum. What changes is which documents fall in each split.
6. Spanish becomes 1.89 and French 1.93, after 1.22 and 1.24 with the six languages. They were absent from the data, so they lost, as happened to Hindi in Chapter 1. They lost more here than with the project tokenizer (1.52 and 1.60), even though this tokenizer learned from the same legal text. We do not know the reason from this experiment alone. One possible explanation is that a thousand rules from a short text go to its whole English words, so nothing is left that Spanish and French share. You must test this explanation before you believe it.
7. See `split_report` in `lab/chapters/ch02/solutions.py`. On the simple split it raises: "val: ar has 1 documents, need 5".
8. They did not change: 1,438 tokens in both cases. The normalization changed only one document, in the training split, and it neither added a character nor removed one: it reordered the shadda and the kasra (two Arabic diacritics) in the word *ta'allim* ("learn"). The shadda had been written before the kasra, and the NFC form puts the kasra first. The word on the screen is one, and its bytes differ. The result does not mean that normalization has no effect, but that our corpus hardly needs it. It reminds you that normalization changes things you do not see.
