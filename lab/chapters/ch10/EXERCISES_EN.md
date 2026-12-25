# Chapter 10 Exercises: A First Complete Transformer

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch10` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Compute our design's parameters if we made L = 4 instead of 2. What is the share of the two token tables and the language head then?
2. If we tied the language head to the embedding table, as in Chapter 4, how many parameters would the model have?
3. A model whose first loss is 6.8, and whose training loss after 200 steps is 0.9. What can you say about it? What can you not?

## For practice

4. Write a `PostNormBlock` that normalizes after the addition: x ← LayerNorm(x + Attention(x)). Then build a model of eight blocks with it and repeat the experiment of Section 10.5. What remains of the input before training?
5. Remove the position embedding from the model, then repeat the causality check of Section 10.3. Does the model stay causal? Why does this check not reveal the missing position?
6. Plant a deliberate mistake: in `Block`, make the normalization over the dimension T instead of d. Which of the checks of Section 10.3 reveals it?

## For challenge

7. Train the two-block model for 200 steps. Then compute on the validation split the mean probability it gives the correct token three times: from the residual stream after the embedding alone, then after the first block, then after both blocks. Pass the stream each time through the final normalization and the language head.
8. Repeat the experiment of Section 10.5 with two blocks instead of eight. Does the same difference appear? What do you conclude about depth and the residual connection?

## Answers

1. Each block is 49,728, so four blocks are 198,912, and the total 305,536. The two token tables and the language head are 98,304, that is, about 32% instead of 48%.
2. 206,080 − 49,152 = 156,928 parameters: the whole language head goes, because it becomes the embedding table itself.
3. You can say that it learns, and that the first loss is sound. You cannot say that it is good: the training loss does not distinguish a model that learns rules that apply to new texts from a model that memorizes the training texts, and you do not know which it is until you measure validation. In Chapter 11 we measure, and find both at once.
4. About 0.8 of the input remains, less than what remains with pre-normalization (0.9). After 200 steps the training loss is between 2 and 2.5, not 0.9: it learns, but more slowly. (We measured it at 2.5 on Linux and 2.25 on Windows with the same seed: this training is more sensitive than others to the small rounding differences between processors, so do not expect a particular number.) In post-normalization the stream itself passes through normalization after every part, so no perfectly straight path remains from the embedding to the loss. We return to this comparison in detail in Chapter 12. The code is in `lab/chapters/ch10/solutions.py`.
5. Yes, it stays causal: the check asks whether a position sees what comes after it, and the position embedding does not change that. But it now does not know the order inside what comes before it, as in Section 7.10, and the causal mask alone gives it a little of it: position t sees t + 1 tokens. This check reveals leakage, not missing information, so we need other checks for each property, as we saw in exercise 5 of Chapter 8.
6. The causality check reveals it: a position's normalization becomes a mean over all the positions, the later ones included, so the scores of the first positions change when we change the last ones. The padding check reveals it too, because the padding positions enter the mean. The shape does not reveal it.
7. For us: 1.2% from the embedding alone, then 3.8% after the first block, then 4.4% after both blocks. Every block adds something to the stream that raises the probability of the correct answer, and the first block added more. This is the simplest form of analysing the model as a sum of contributions, in the optional section.
8. It appears even with two blocks: with the residual connection 0.98 of the input remains and the training loss falls to about 1.8 in 200 steps, and without it nothing of the input remains and the loss stays at about 5.2. The residual connection does not help deep models alone: it is what makes the model start from something reasonable. With depth, what it can reach grows, and so does what it loses without it.
