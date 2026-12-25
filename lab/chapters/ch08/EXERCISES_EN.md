# Chapter 8 Exercises: Causal Multi-Head Attention

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch08` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A text of length 6 without padding. How many (query, key) pairs does the causal mask allow? How many with padding in the last two positions, if we combine the two masks?
2. In the experiment of Section 8.1, if we made the sequence length 24 instead of 12, what do you expect the cheating model's loss to be at its best?
3. A multi-head attention of width d = 64. How many parameters does it have with 4 heads? With 8? How many [T, T] tables does it need in each case?

## For practice

4. Put the padding at the start of the text instead of its end: make the padding mask [False, False, True, True, True, True], and compute `causal_attention` without a padding mask. Does position 2 see the padding? Then pass the mask. What happens to positions 0 and 1, which are padding?
5. In `split`, replace `z.view(B, T, H, d_h).transpose(1, 2)` with `z.view(B, H, T, d_h)`, and on the way back `reshape(B, T, d)` without `transpose`. The shape is [B, H, T, d_h] in both cases. Does the check of Section 8.3 pass? Is the output that of the correct layer with the same weights?
6. In `causal_attention`, change the mask from `torch.tril` to `torch.triu` (the upper one). What does the first position see now? What does the experiment of Section 8.3 say?

## For challenge

7. Train the two-question bag model with one head, two heads and four heads, with five seeds (0 to 4), 300 steps each. Compare the test accuracy. What can you say about the number of heads, and what can you not?
8. In the experiment of Section 8.1, remove the position embedding from the non-causal model. Can it cheat? Why?

## Answers

1. Without padding: 6 × 7 ÷ 2 = 21 pairs. With padding in the last two positions: the four real positions see 4 × 5 ÷ 2 = 10 pairs, and each of the two padding positions sees the four real positions: 8 pairs. The total is 18.
2. About ln 16 ÷ 24 ≈ 0.12: only the last position has no neighbour to copy, and the rest cheat completely at best.
3. 4 × 64 × 64 = 16,384 parameters in both cases, because the heads are pieces of the same projections. It needs 4 [T, T] tables with 4 heads, and 8 with 8.
4. Without the padding mask, position 2, the first real position, sees the two padding positions before it, and takes weight from them. With the mask it sees itself alone. As for positions 0 and 1, no key is ever allowed for them, because what comes before them is padding, so their two rows come out `nan`. That is why padding at the start of the text needs special handling, and the project version rejects a row with no key.
5. The causality check passes, and the output is wrong all the same: it differs from the output of the correct layer with the same weights by about 0.5. `view(B, H, T, d_h)` reads the numbers in their order in memory, so the first head takes the vectors of the first positions whole, cut into pieces, not the first piece of every position's vector. The order from oldest to newest remained, so the future did not leak. The lesson: every check proves one property. The causality check does not prove that the computation is correct, which is why we also compare with a reference, as in Section 8.7.
6. With `torch.triu` every position sees itself and what comes **after** it: the first position sees the whole text, and the last sees itself alone. The experiment of Section 8.3 fails: the output of the first positions changes when we change the last ones.
7. The mean test accuracy after 300 steps for us: one head 0.92, two heads 0.95, and four heads about 1.00. But the difference between seeds for one head (from 0.78 to 1.00) is larger than the difference between the means. We can say that more heads did not hurt here and tended to learn faster, and we cannot say that they are always better. The code is in `lab/chapters/ch08/solutions.py`.
8. It cheats partially. Without the position embedding, position t does not know which of the positions is t + 1, because attention does not know the order, as we saw in Section 7.10. But it sees all the text's tokens, and knows that the answer is one of them, so it gives them a higher probability than the others. Its loss falls to about 0.84 of the guessing loss, not to a tenth of it, and its accuracy when it sees the whole text reaches about three times guessing, and when it writes it stays at guessing itself. Leakage creeps in even without a direct copying path.
