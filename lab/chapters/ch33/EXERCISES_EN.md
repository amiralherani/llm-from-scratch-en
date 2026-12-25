# Chapter 33 Exercises: Speculative Decoding

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch33` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Let p = (0.5, 0.3, 0.2) and q = (0.2, 0.2, 0.6). What is the probability of accepting each token if the draft sampled it? What is the total probability of rejection? What is the residual distribution r? Check that the output is p.
2. Had we accepted every guess with probability a, independently of the others, how many tokens would we take per round on average, with γ guesses? Compute it for a = 0.4 and γ = 1, 4 and 8, and compare it with what we measured with the bigram table.
3. Each round has a price: γ steps in the draft, and passing γ + 1 tokens through the model. Write the expected speedup in terms of the tokens per round and these two prices. Then compute it for the quantized version with γ = 4, with the numbers of Sections 33.1 and 33.4. Why does it slow down, even though it is accepted often?

## For practice

4. Write a trigram draft: it guesses from the last two tokens, and falls back to the bigram table when it did not see the pair in training. How many tokens does it give per pass with γ = 4? Is it faster?
5. With the top five tokens, make the draft distribution q also over the five most frequent tokens that came after the last token. Does the number of tokens per pass rise? Does the distribution stay correct? Why?
6. Try speculative decoding with the top token on the fine-tuned model's answers to the validation questions of Chapter 24, with the bigram table. Do the answers stay the same? How many tokens per pass? Why fewer than with text?

## For challenge

7. Build the bigram table from the model's own text instead of people's text: generate with the top token after hundreds of beginnings from the training texts, and count the pairs in what it generated. How many tokens per pass on the validation beginnings? Why?
8. Remove `truncate` from `speculative`, that is, make it do nothing. What happens on the validation beginnings? Do some of them survive? Why?

## Answers

1. The probability of accepting each token if the draft sampled it is min(1, p / q). What we accept of it in total is min(p, q):

| Token | p | q | Acceptance probability | min(p, q) | max(p − q, 0) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5 | 0.2 | 1 | 0.2 | 0.3 |
| 2 | 0.3 | 0.2 | 1 | 0.2 | 0.1 |
| 3 | 0.2 | 0.6 | 1/3 | 0.2 | 0 |

The total we accept is 0.6, so the probability of rejection is 0.4, which is also the sum of the positive difference. The residual distribution r is 0.75, 0.25 and 0. The output for each token is what we accept of it, plus 0.4 × r: for the first 0.2 + 0.3 = 0.5, for the second 0.2 + 0.1 = 0.3, and for the third 0.2. This is p.

2. Every round we take at least one token from the model, together with the accepted guesses from the first. We accept the first j guesses with probability a^j. The mean is `1 + a + a² + … + a^γ`, which is `(1 − a^(γ+1)) / (1 − a)`. The bigram table was right about 40% of the time on our machine, and about 36% on Windows:

| γ | Rule, our machine | Our machine | Rule, Windows | Windows |
|---:|---:|---:|---:|---:|
| 1 | 1.40 | 1.38 | 1.36 | 1.35 |
| 4 | 1.65 | 1.62 | 1.55 | 1.53 |
| 8 | 1.67 | 1.64 | 1.56 | 1.54 |

The rule is very close, even though the hits are not truly independent.

3. A round costs γ × c + t(γ + 1), and gives N tokens that would have cost N × t(1). The speedup is as in Section 33.4. For the quantized version c ≈ t(1), so with γ = 4 we expect 0.88 on our machine and measured 0.85, and we expect 0.90 on Windows and measured 0.92. For this draft to win, N must exceed γ plus t(γ + 1) / t(1), that is, at least γ + 1. N does not exceed γ + 1. So a draft at the model's price never wins, even if it were always right.
4. On our machine, with γ = 4: the trigram gives 1.68 tokens per pass, and the bigram 1.62, and the speedup 1.31 and 1.27. On Windows: 1.61 and 1.53, and the speedup 1.24 and 1.18. All the outputs matched the model on both machines. The gain is small: the last two tokens say a little more than the last token, but the model looks at the whole context. The trigram table is much larger too: a `dict` for every pair we saw.
5. On our machine, with the top five tokens: q over everything that came after the last token gives 1.24 tokens per pass, and q over the five most frequent gives 1.75. On Windows: 1.22 and 1.75. The guesses now come from the tokens the model usually samples from, so what we certainly reject falls. The distribution stays correct, because the proof in Section 33.5 requires nothing of q: any distribution the draft samples from, whose probabilities it knows, is enough. A good q increases acceptance alone.
6. We built the table from the training conversations of Chapter 24, with 2051 tokens, so that it knows the role tokens. The answers matched the model alone in 110 of 110 on both machines, and we took only 1.28 tokens per pass on our machine, and 1.24 on Windows. The answers are short: about three tokens on average, with EOS. The first round passes the whole question, and in it the table must guess the answer's first token, which is a number the table does not know. So speculative decoding helps with long texts, not with a one-word answer.
7. We generated 64 tokens with the top token after 300 beginnings from the training texts, and counted the pairs in what the model generated. On the validation beginnings, with γ = 4 on our machine: this table gives 2.39 tokens per pass, and a speedup of 1.78, and the table from people's text 1.62 and 1.19. On Windows: 2.42 and a speedup of 2.22, against 1.53 and 1.24. Even though it was built from only about twenty thousand tokens, not from four million. The draft does not need to know the language, but to know what the model chooses. That is why drafts in real systems are sometimes trained on the target's own text.
8. On both machines, generation failed on 35 of 36 beginnings with an IndexError, and one survived and matched the model. When we do not truncate, the keys and values of the rejected guesses remain in the cache, and its length counts them. So `seen[cache["length"]:]` jumps over fixed tokens that we did not pass, and the model sees guesses we threw away as if they were part of the text. When the input becomes shorter than we expect, the rows fall below γ + 1, so we read past the last of them. The beginning that survived on our machine is one in which the model repeats a single token, and the table guesses it every time. Every guess was accepted in every round, and there was nothing to truncate. The bug appears only when we reject. The crash here is a blessing: it would have been worse had the model silently generated wrong text.
