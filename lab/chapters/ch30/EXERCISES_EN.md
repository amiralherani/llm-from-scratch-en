# Chapter 30 Exercises: The Generation Engine

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch30` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why do we not forbid EOS as we forbid PAD and BOS? What happens if we forbid it?
2. At a very small temperature, 0.01, what does the distribution become? Why do we write a special path for a temperature of zero instead of dividing by it?
3. A distribution with one token of probability 0.95, and the rest spread over a thousand tokens. How many tokens remain with top-p = 0.9? With top-k = 40? Which method is more suitable here?

## For practice

4. Reverse the order: apply top-p before the temperature. On the example with scores 2, 1 and 0, at temperature 2 and top-p = 0.8, what remains in each order?
5. Add to `generate` a **repetition penalty**: divide the score of every token that has already appeared in the reply by 1.3. Generate with the top token from the web beginnings. What did the repetition become? What happened to the probability?
6. Measure top-p with values of 0.3, 0.5, 0.7, 0.9 and 1.0 on the validation questions. Plot the mean reward and pass@8. Where do they cross the top token?

## For challenge

7. Write **beam search**: at every step keep the four highest sequences by the sum of their log probability. Compare it with the top token on the validation questions, and on repetition in free text.
8. Compute, for every continuation with the top token, the position at which repetition began. Does it begin early or late? Does Arabic differ from English?

## Answers

1. Because EOS is the model's decision that the reply has ended, and it is part of what we taught it in fine-tuning. Had we forbidden it, no reply would stop before the token limit. So every reply would be cut off, and would add meaningless text after the answer, and the verifier would reject all of it for "did not stop".

2. Dividing by 0.01 multiplies every difference between two scores by a hundred. If the difference between the two top tokens was 0.5, it becomes 50, and the second's probability becomes about e^−50, that is, practically zero. The distribution is nearly the top token. But dividing by zero itself has no meaning: it gives infinity, then NaN in softmax. That is why we write a special path for it: we take the top token directly, and do not sample, so we consume nothing from the random generator.

3. With top-p = 0.9, the first token alone is enough to reach 0.95, so it remains alone. With top-k = 40, forty remain: the first, and thirty-nine from the tail, each about 0.00005. Top-p is more suitable here: the model is confident, and the whole tail is noise. Had the distribution been flat over a thousand tokens, top-p would keep about nine hundred, and top-k only forty.

4. On the example with scores 2, 1 and 0, at temperature 2 and top-p = 0.6. In our order, that is, temperature first, the distribution is [0.506, 0.307, 0.186]. The first alone does not reach 0.6, so two remain, and the result is [0.622, 0.378, 0]. In the reversed order, top-p is applied to the distribution at temperature 1, and the first alone is 0.665, so it remains alone. The result is [1, 0, 0], whatever the temperature after that. The order changes what remains. In the reversed order, the temperature cannot bring back a token that top-p removed.

5. On our machine, with a penalty of 1.3 with the top token: the repetition became 0.0, after it was 0.562. But the mean log probability is −2.44, which is still much higher than human text, −3.95. On Windows: the repetition 0.003, and the probability −2.50. The penalty removed the loop, and did not make the text human. It treats the symptom, that is, repetition, not the cause, that is, that we always take the likeliest.

6. On our machine:

| Top-p | 0.3 | 0.5 | 0.7 | 0.9 | 1.0 |
|---|---:|---:|---:|---:|---:|
| Mean reward | 0.509 | 0.501 | 0.486 | 0.399 | 0.364 |
| pass@8 | 0.518 | 0.582 | 0.618 | 0.618 | 0.609 |

With top-p = 0.3, the mean reward exactly equals the top token, 0.509: at most steps the first token alone is enough to reach 0.3, so there is no sampling. The larger p grows, the more the mean falls and pass@8 rises, up to 0.7. Then pass@8 gains nothing, and the mean keeps falling.

7. On our machine, beam search with four sequences got 57 of 110 validation questions right, and the top token 56. A difference of one question is smaller than the difference between two seeds in Chapter 29, so we learn nothing from it. On Windows: 59, exactly like the top token. In free text, the repetition is 0.444 on our machine and 0.486 on Windows, close to the top token. Beam search looks for a sequence likelier than the one the top token finds, and the likeliest thing in free text is the loop. That is why beam search is not usually used to generate free text, and is used in tasks with a single answer, such as translation.

8. On our machine, all the top-token continuations repeat in the end: 36 of 36 in Arabic, and 29 of 29 in English. The first repetition, at the median, is at token 19 in Arabic, and at token 8 in English. On Windows: 35 of 36 in Arabic and 29 of 29 in English, and the median at 22 and 10. English enters the loop much faster. This measurement alone does not say why: the difference may come from the model, or from the corpus, or from the tokenizer, which divides the two languages in two different ways.
