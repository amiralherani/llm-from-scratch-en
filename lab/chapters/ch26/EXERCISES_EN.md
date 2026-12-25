# Chapter 26 Exercises: Preference Alignment (DPO)

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch26` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why is the DPO loss before training exactly log 2, whatever the pairs? What does it mean if you found it at 0.5 at the first measurement?
2. If we made β very small, 0.001 for example, what happens to z at the start, and to the loss's gradient? If we made it very large?
3. In the fine-tuning-only experiment the policy never sees the rejected answer. So how did its preference accuracy rise?

## For practice

4. Compute for each task: how many pairs from the top token and how many from sampling? In which task did the model make more mistakes on the training questions?
5. Train DPO alone with β equal to 0.5 instead of 0.1. Does the probability of the two answers fall less? What happens to the match rate?
6. Build the pairs from the top token's mistakes alone, without samples. Does anything change in DPO with fine-tuning?

## For challenge

7. Measure when the preferred answer falls: divide the validation pairs into two parts, pairs in which the two answers differ in a single token, and pairs in which they differ in more. In which does the preferred answer's probability fall more in DPO alone?
8. Repeat the two experiments, DPO with fine-tuning and fine-tuning alone, with three seeds each. Is the difference between them larger than the difference between the seeds?

## Answers

The numbers may differ on your machine. The code is in `lab/chapters/ch26/solutions.py`.

1. Because the policy and the reference are exactly identical at the start. The two differences s_θ − s_ref are zero for both answers, z is zero, sigmoid(0) is a half, and −log(1/2) is log 2. This depends neither on the pairs, nor on β. So had you found it at 0.5, there would be a mistake: the policy is not a copy of the reference, or the reference changes with training, or we made a mistake in summing the log probabilities.
2. z is β times the difference, so with a very small β, z stays close to zero even after the model has changed a great deal. The loss stays near log 2, the gradient is very small, and the model needs to move far from the reference to change the loss. That is, moving away has become cheap. With a large β, a small change is enough to make z large, so the loss approaches zero quickly and learning stops. So β says how much we care about staying near the reference.
3. Because it raises the probability of the correct answer. The rejected answer is another answer, which it does not raise, but which falls a little when the correct one rises, because the probabilities sum to one. The gap between them widens without its seeing the rejected answer: z is positive in most pairs. The preference accuracy rises with any training that raises the correct answer.
4. On our machine, pairs from the top token and pairs from sampling: addition 86 and 92, next number 35 and 127, larger of two numbers 5 and 263, copying 33 and 67, translation 46 and 54, and the author's conversations 22 and 12. On the Windows machine, the top token's mistakes: addition 103, next number 61, larger of two numbers 4, copying 44, translation 66, and the author's conversations 20. Most of the model's mistakes on the training questions are in addition, translation and the author's conversations. The fewest in the larger of two numbers: only five or four mistakes of 316. So in this task nearly every rejected answer is a sample, a mistake the model does not make when it answers with the top token.
5. With β equal to 0.5: the preference accuracy 0.68, the preferred answer relative to the reference −2.85, and the rejected −4.00. Both fell about half as much as with 0.1, because moving away became dearer. On the Windows machine: 0.86, −3.03 and −6.16. But the match rate is still worse than at the start in every epoch, on both machines: its highest is 0.445 and 0.482, and it was 0.509 and 0.536. So a larger β slows the problem down, and does not solve it.
6. 227 pairs from the top token on our machine, and 298 on the Windows machine. The match rate did not exceed the start in any epoch, on both machines: the best epoch is zero. The pairs of the model's actual mistakes alone, a quarter of the pairs, are not enough to change anything that can be measured. Most of what DPO with fine-tuning learned in Section 26.5 came from the other pairs, that is, from the fine-tuning loss on more questions.
7. On our machine, 13 validation pairs in which each of the two answers is a single token, and 90 pairs that differ in more. The log probability of the preferred answer fell by 2.65 on average in the first, and by 5.29 in the second. But a sum over more tokens is naturally larger. Per token: 1.32 in the first and 1.70 in the second. On the Windows machine: 15 pairs and 90, a fall of 5.82 and 6.34, and per token 2.91 and 2.09: the reverse. The per-token comparison flips between the two machines, and the first pairs are very few, thirteen or fifteen, so we conclude nothing from them. What holds on both machines is that the preferred answer falls a great deal in both parts. This does not contradict the study of Pal and colleagues: "close" pairs for them are long answers that differ in a few tokens, whereas for us the whole answer is a token or two. So all our pairs are close in the sense that matters to them, and the difference between our two parts is not the difference they studied.
8. On our machine, the highest match rate with the three seeds: DPO with fine-tuning 0.591, 0.555 and 0.555, and fine-tuning alone 0.591, 0.600 and 0.600. Fine-tuning alone is as good or better with every seed. On the Windows machine: 0.545 with all three seeds, and 0.536, 0.555 and 0.555. The difference between the two means is about 0.03 on our machine, and about 0.005 on the Windows machine: three questions or less than one, and less than the difference between the seeds. So there is no evidence in our data that preference added anything.
