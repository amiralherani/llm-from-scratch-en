# Chapter 34 Exercises: The Evaluation Harness

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch34` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A model was asked 200 questions, answered 150 of them in an acceptable format, got 90 of those right, and did not stop in 50. What is its accuracy? What is the share of correct answers among those in an acceptable format? Why do we write the first in the report?
2. Why do we reject the test file if a single byte changed, and not settle for the number of questions not having changed? Name a change that does not change the number and does change the result.
3. Two models with different tokenizers: the first's loss is 3.0 nats per token, and its token is 2 bytes on average, and the second's 4.0 nats with a 3-byte token. Which gives the text a larger probability?

## For practice

4. Add to `card` the number of groups in which the model got both questions right in the two languages together. How many is it for each model? What does it say about the difference between the two languages?
5. Compute the bits per byte of the base model on the web test for each document alone, instead of the whole text. Which documents are easiest and hardest? Is the gap between them large?
6. Add to the GRPO card a line for the speculative decoding of the last chapter, with a bigram table from the training conversations. Do the answers change? What is the time?

## For challenge

7. Write a third phrasing for each task, build from it another small set in the same way, and freeze it before you measure. Does what we saw repeat?
8. Fine-tune the fine-tuned model again, for one epoch, on the training questions in both phrasings together. Then measure it on the new set. Did it improve? Why can you not say after that that the new set is a clean test for this model?

## Answers

1. The accuracy is 90 of 200, that is, 45%. The share of correct answers among those in an acceptable format is 90 of 150, that is, 60%. We write the first, because whoever uses the model asks it all the questions, not those the model likes to answer. The second hides the fifty in which it did not stop, and a model that keeps silent on the hard ones looks better with it than it is.
2. Because the number does not see what is in the questions. Had a number changed in a question, as we did when we made 13 into fourteen, the correct answer would change, and the count would stay 120. Had someone fixed a mistake in a question after seeing that the model got it wrong, the result would improve without the model improving. The hash sees any byte that changes.
3. We compare per byte. The first is 3.0 / 2 = 1.5 nats per byte, and the second 4.0 / 3 ≈ 1.33. So the second gives the text a larger probability, even though its loss per token is larger: its token carries more.
4. We counted the groups in which the model got both questions right. On our machine: the fine-tuned 3 of 60, DPO 1, the extra fine-tuning 2, GRPO 3, and GRPO at four bits 1. On Windows: 2, 2, 2, 1 and 1. Most of what the model gets right it gets right in one language. The two questions ask about the same fact, so had the model understood the task it would get both right. This is another reason to resample groups, not questions, for the confidence interval: the two hits in one group are not independent.
5. We measured every document with at least 200 bytes. On our machine, in Arabic 22 documents: the easiest 1.28 bits per byte, the hardest 1.98, and the median 1.53. In English 38 documents: from 1.68 to 3.35, and the median 2.11. On Windows about the same numbers: from 1.27 to 1.98 in Arabic, and from 1.70 to 3.29 in English. The difference between documents is larger than the difference between any two models in the table. That is why we measure on a lot of text, and write which text: a number on other documents may be much higher or lower, and the model is the same.
6. On our machine, the speculative decoding answers matched GRPO alone in 120 of 120, so the accuracy is the same. The time is 4.5 milliseconds per answer with both methods. On Windows, 120 of 120 as well, and 3.0 and 2.8 milliseconds. The answers are about three tokens, and the first round passes the whole question, so nothing is left to guess, as we saw in exercise 6 of the last chapter. The card has a new line with the same accuracy, the same probability and the same time. Had the answers been long, the time column alone would differ.
7. The third phrasing: *ijma' 3 wa-4.* ("add 3 and 4."), *ma alladhi ba'd 41?* ("what comes after 41?"), *ikhtar al-akbar: 6, 11* ("choose the larger: 6, 11"), *insakh: shams* ("copy: sun"), and *bil-injliziya, shams hiya* ("in English, sun is"). We built it from the new set itself, so the numbers and words are the same, and froze it. It matches no old question, and the closest similarity is 0.57, below the threshold. On our machine the fine-tuned got 26 right, DPO 33, the extra fine-tuning 31, GRPO 35, and the baseline 36. On Windows: 20, 22, 20 and 23. The order changed, and the baseline is still above them all. Each phrasing gives a different order, and no phrasing alone says anything about the task.
8. On our machine, after one epoch on the training questions in both phrasings, the model got 50 of 120 right on the new set, instead of 25, and 42 of 98 on the old test, instead of 41. On Windows: 33 of 120 instead of 17, and 36 of 98 instead of 33. It doubled on the new set, on both machines. But it has now trained on the new phrasing itself, and on most of the set's facts in it. The set has become contaminated for this model: it now measures what it has seen. Searching by words will find that this time, because the phrasing itself is now in training. Had we wanted to know whether the model learned the task and not the two phrasings, we would need a third phrasing it has not seen, as in exercise 7.
