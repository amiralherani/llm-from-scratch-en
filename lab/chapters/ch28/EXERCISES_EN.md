# Chapter 28 Exercises: GRPO

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch28` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Compute the advantages of the group [1, 1, 0, 0] by hand. Why does each of them equal about 1 or −1? What are they in [1, 0, 0, 0, 0, 0, 0, 0]?
2. Why do we not update the model when there is no mixed group in the step, instead of computing a zero loss and updating?
3. If we summed the objective over the reply's tokens instead of taking their mean, which replies would take a larger weight? What happens to a long wrong reply?

## For practice

4. Make `inner=1`. What is the ratio at each token? How many tokens are clipped? Why does clipping have no effect?
5. Train a hundred and fifty steps with K = 4 instead of 8. What happens to the share of mixed groups, and to the mean reward?
6. Remove the division by the standard deviation, as in Dr. GRPO, and train a hundred and fifty steps. Does the reward differ? Which questions came to take a larger weight?

## For challenge

7. Train GRPO on the addition questions alone, for a hundred and fifty steps. Does it learn addition on the validation questions when nothing else shares the weights with it?
8. At the large rate, follow the mean reward for each task separately, every 25 steps. When did copying start to break? Was that before the next number's reward rose, or after?

## Answers

1. The mean is 0.5, and the standard deviation 0.5. The advantage of each correct reply is (1 − 0.5) / 0.5 = 1, and of each wrong one −1, minus a very small amount because of δ. When the model is right half the time, the advantages are as large as they can be together. In [1, 0, 0, 0, 0, 0, 0, 0]: the mean is 0.125 and the deviation 0.331, so the advantage of the correct one is 2.646, and of each wrong one −0.378. So the rare correct one takes a large push, and the common wrong one a small push.

2. Because AdamW moves the weights with its momentum, that is, with the mean of the past gradients, even if the gradient now is zero. It subtracts a small part of them at every step. An update with a zero loss is not "nothing": it changes the weights without a signal. That is why `step_once` returns before `opt.step()` when there is no mixed group.

3. The long reply takes a larger weight, because it has more tokens being summed. Our way, the mean of the tokens in each reply, avoids this, but it has its opposite bias. The long wrong reply has its penalty divided by its length, so each of its tokens takes a smaller penalty. The model learns that a wrong reply is "cheaper" if it is long. This is what the Dr. GRPO paper described, so it proposed dividing by a fixed number instead of the reply's length.

4. On our machine: the share of clipped tokens 0.0, and the KL 0.0. With a single update, the new probability is computed from the same weights that sampled the replies, so the ratio is 1 at every token, and nothing falls outside the range. Clipping works only from the second update on the same replies. Still the first update keeps its full gradient.

5. On our machine, with four samples: the share of mixed groups 0.59 in the first 25 steps, and 0.54 in the last 25. With eight samples it was 0.78 in the first 25 steps. The reward rose from 0.40 to 0.47 in a hundred and fifty steps, and with eight samples it reached 0.50 in the same steps. So four samples are cheaper, but the chance that a hit and a miss come together in them is smaller, so more signal is lost.

6. On our machine: the reward in the last 25 steps is 0.50 without division, and 0.51 with division, and on Windows 0.48 and 0.47. No difference worth mentioning in the reward. But the weight is distributed differently. In a group with one hit out of eight, the advantage of the correct one without division is 0.875, and with division 2.646. The division gives a larger weight to the questions in which the model is rarely right or rarely wrong. Without it, the questions in which it is right about half the time take the largest weight.

7. On our machine: the reward on the addition replies in training rose from 0.29 to 0.51. But on the addition questions in validation, the match with the top token stayed at 0 of 10. The mean reward by sampling fell from 0.087 to 0.025, and pass@8 fell from 0.5 to 0.2. On Windows: from 0.125 to 0.025, and from 0.7 to 0.2. The seeds here are not the seeds of the table in Section 28.7, because the solution counts the addition questions alone, so the numbers before training differ. Even when nothing shares the training with addition, the model did not learn it. Rather it memorized the training questions more, and lost the rare hits on the others.

8. On our machine, every 25 steps:

| Steps | 1–25 | 26–50 | 51–75 | 126–150 | 201–225 | 276–300 |
|---|---:|---:|---:|---:|---:|---:|
| Copying | 0.11 | 0.01 | 0.00 | 0.01 | 0.05 | 0.04 |
| Next number | 0.15 | 0.11 | 0.12 | 0.21 | 0.61 | 0.71 |

Copying broke in the first fifty steps, about a hundred steps before the next number started to rise. It was not that the model "sold" copying to buy the next number. Rather the first large steps broke copying at once, and the next number's rise came much later. On Windows the same order: copying from 0.07 to 0.01 in the first fifty steps, and the next number stayed near 0.15 for the first hundred steps, then rose.
