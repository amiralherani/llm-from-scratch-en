# Chapter 27 Exercises: Verifiable Rewards

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch27` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why does the verifier compute the answer from the question instead of taking it from the data? Name two mistakes in the data that this reveals, and that taking it from the data does not.
2. If we made the strict reward accept `7.` and *al-jawab 7* ("the answer is 7"), write three wrong replies it also accepts if we write the rule in the simplest way.
3. In one group of eight replies, the model was right in one reply. In another group it was right in four. Which has the larger standard deviation? What does that mean for what the model learns from each?

## For practice

4. Compute pass@k on validation for k from 1 to 8, in addition and in the larger of two numbers. How does pass@k grow with k in each, and why do they differ?
5. Give the naive and the strict reward all the replies of the fine-tuned model with eight samples on all the training questions. In which task do they differ most? Read the replies that the naive reward alone rewards.
6. Write questions for a task the model was not trained on: *ayyuhuma asghar: 3 am 8?* ("which is smaller: 3 or 8?"), with the same template as Chapter 24's larger of two numbers, in both languages. Compute the correct answer from the question. How often is the fine-tuned model right? What does it write when it is wrong?

## For challenge

7. Write a single fixed reply that takes a naive reward on as many questions as possible of the larger of two numbers and the next number together. How many questions does it win? Can you write a fixed reply that takes a strict reward on more than one question for each different answer?
8. A real reward model learns from examples; it does not compute. Build the simplest predictor that sees the reply alone, without the question: for each reply text, the reward it got most often in half the samples. Measure its accuracy on the other half, and compare it with a predictor that always says the most common answer. What do you conclude about a reward model that does not see the question?

## Answers

1. Because the reward teaches the model what is in it. Had we taken it from the data, and there were a mistake in it, we would reward the mistake and teach it. Computing it from the question reveals, for example: an answer written wrongly, such as the answer to "3 + 4" being eight; and a question whose template or numbers changed without its answer changing. The comparison of the two ways in Section 27.2 found no disagreement in 818 problems.

2. The simplest rule that accepts `7.` and *al-jawab 7* is: "take the first number in the reply". This accepts *7 aw 8* ("7 or 8"), *7, la, bal 9* ("7, no, rather 9"), and "7 + 0 = 7". Each of them starts with the correct answer, and none of them is a single answer. Every rule you add to close these three opens others.

3. The first: the mean is 0.125, and the standard deviation is the square root of 0.125 × 0.875, that is, 0.331. The second: the mean is 0.5, and the deviation 0.5, which is the largest possible for rewards of 0 and 1. The second varies more. But the first is not worthless: it has a rare correct reply, which is exactly what we want to become more common. In the next chapter we see how GRPO divides by this deviation, so it gives the rare correct reply a large push.

4. On our machine, with the unbiased estimate of pass@k from eight samples:

| k | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Addition | 0.09 | 0.16 | 0.29 | 0.50 |
| Larger of two numbers | 0.67 | 0.86 | 0.95 | 0.98 |

In the larger of two numbers the model is usually right on the first attempt, so pass@k approaches 1 quickly and then stops. In addition it is rarely right, so pass@k grows slowly and steadily: every new attempt opens some questions. Notice something else: pass@8 for addition here is 0.50, and in the table of Section 27.6 it was 0.20. The solution gives each question a different seed, because it counts the addition questions alone. On the Windows machine it became 0.70. So ten questions are not enough to trust a single number.

5. On our machine, of 7120 replies, the naive reward alone rewarded 51, and on the Windows machine 24. In all the tasks, not in numbers alone. In the larger of two numbers: "13" for a question whose answer is 3. In copying and translation: *ukht* ("sister") when the answer is *akh* ("brother"), and "moons" when it is "moon", and a word followed by text. So the naive reward is fooled in texts too: the correct answer is part of a longer reply.

6. On our machine, of 420 questions, the model was right in 6, and wrote the larger number in 396. On the Windows machine: 4 and 400. It did not learn "compare and choose", but learned that the template *ayyuhuma ... am ...?* ("which ... or ...?") has the larger number as its answer. Had we trained it with reinforcement on this task, it would find a signal only in the few in which it was right.

7. The reply "0 1 2 ... 99" takes a naive reward on 478 of 478 questions, in both tasks together. As for the strict reward, a fixed reply is a single number, so it is right only when it is the answer. The best is "13", which is right in 50. So no fixed reply takes a strict reward on two questions whose answers differ.

8. On our machine, the accuracy of the predictor that sees the reply alone is 0.77, and the accuracy of one that always says "wrong" is 0.79. On the Windows machine they are equal: 0.76 and 0.76. Seeing the reply without the question helped nothing. The reply "7" is correct for one question, and wrong for another. A model that learns a reward without seeing the question does not learn correctness, but learns the form of replies that were usually correct. The trained model can raise its reward by writing that form, without answering. This is a small example of what happens to real reward models when a piece of information escapes them.
