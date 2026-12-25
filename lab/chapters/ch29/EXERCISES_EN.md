# Chapter 29 Exercises: Evaluating Post-Training

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch29` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why are *uktub hadhihi al-kalima: qamar* ("write this word: moon") and *tarjim: qamar* ("translate: moon") not counted as two independent questions, even though they are two different tasks?
2. Compute by hand the sign test's value for 5 wins and 0 losses. For 6 wins and 1 loss. Which is stronger evidence?
3. You trained ten methods, measured them on validation, and chose the highest. Why is its number on validation higher than its truth? How do you know its truth?

## For practice

4. Compare the models by the mean reward over the eight samples, not by the top token. Write `paired` for this measure: for each question, the difference in the number of correct samples. Do the conclusions change?
5. Divide the validation results by language: did the extra fine-tuning gain in Arabic and English together?
6. Compute the confidence interval for the difference of the extra fine-tuning from fine-tuning by resampling questions instead of groups. How much narrower does it get? Why is this interval false?

## For challenge

7. Train GRPO with two more seeds. Does the difference between GRPO's seeds exceed the difference between fine-tuning's seeds? Does this change what we said about GRPO?
8. The winner's curse: of the five fine-tuning seeds, choose the highest on validation. What is its rank on the test? Repeat that by resampling the groups: how many times is the winner on validation the winner on the test?

## Answers

1. Because they are about the same word. A model that did not see *qamar* ("moon") in training knows neither how to copy it nor how to translate it, and one that memorized it usually knows both. The result of one tells us a great deal about the result of the other. That is why Chapter 24 put them in one group, and in one split.

2. 5 wins and 0 losses: n = 5, and the tail is the probability of 0 losses, that is, 1 in 32, so the value is 2 × 1/32 = 0.0625. 6 wins and 1 loss: n = 7, and the tail is (1 + 7) of 128, so the value is 2 × 8/128 = 0.125. Five questions all in one direction are stronger evidence than six against one, even though the net difference in both is five. Neither of them is usually enough.

3. Because each method's number on validation is its truth plus luck. When we choose the highest, we usually choose a method whose luck was good. The winner's number on validation is higher than its truth on average. We know its truth by a new measurement that did not enter the choice: the test, once. Exercise 8 shows us that.

4. On our machine, the difference in the number of correct samples on validation, out of 880 samples, and the confidence interval by resampling groups:

| Comparison | Difference | Interval |
|---|---:|---|
| Extra fine-tuning vs. fine-tuning | +103 | 67 to 147 |
| DPO with fine-tuning vs. fine-tuning | +108 | 68 to 156 |
| GRPO vs. fine-tuning | +67 | 41 to 97 |

On Windows: GRPO +84 (from 39 to 127), DPO with fine-tuning +6 (from −22 to 34), and extra fine-tuning zero because it is fine-tuning itself there.

With samples, GRPO got a clear difference on both machines, with its interval far from zero, even though its difference with the top token is small. This is what we saw in the last chapter: GRPO raises the model's confidence in what it writes, so more samples match the top token's reply. The measure you choose changes the answer. That is why we decide the measure before we measure, and say which measure we chose.

5. On our machine, the wins and losses on validation for each language: the extra fine-tuning won 5 and lost 0 in Arabic, and won 5 and lost 1 in English. DPO with fine-tuning: 6 and 1 in Arabic, and 5 and 1 in English. The gain is close in the two languages. This is expected: the question in two languages is a single problem, and the model that learned it usually learned it in both languages.

6. On our machine, the difference of the extra fine-tuning from fine-tuning: by resampling questions, the interval is from 3 to 15. By resampling groups, from 2 to 18. Resampling questions narrows the interval by about a quarter. It is false, because it treats the two siblings as two pieces of evidence, so it thinks it has more evidence than it does.

7. On our machine, GRPO with three seeds on validation: 59, 60 and 58. Fine-tuning with five seeds: from 55 to 58. GRPO's range is slightly higher than fine-tuning's range, and the two ranges touch at 58. On Windows: GRPO 62, 61 and 60, and fine-tuning from 55 to 59, so GRPO's whole range is above fine-tuning's range. GRPO's effect on the top token is small, but it repeats on both machines and in all the seeds. This is what we could not have said from a single training.

8. On our machine, the highest seed on validation is seed 2, with fifty-eight questions. On the test, its rank is third of five, with forty questions. When we resampled by groups a thousand times, the winner on validation was the winner on the test 21% of the time. Had we chosen a seed at random, we would be right 20% of the time. On Windows: the highest on validation is seed 2026, with fifty-nine questions, its rank on the test is fourth, and the two winners matched only 1% of the time. So choosing the "best seed" on validation was no better than a lottery: the differences between the seeds are all noise.
