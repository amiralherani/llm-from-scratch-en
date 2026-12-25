# Chapter 38 Exercises: The Final Pretraining

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch38` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Compute the number of parameters of a model with width 256, six blocks, eight query heads and two shared heads, and a feed-forward network of width 688, with 2048 tokens. How many epochs on our data does the Chinchilla rule suggest for it?
2. Why do we choose the learning rate with validation, then measure with the test? What would have happened had we chosen it with the test and then measured on it?
3. Why did we write a threshold of 0.05 for the first criterion, and not just "lower than the base"?

## For practice

4. Read from the training log the training loss over the last two hundred steps, and compare it with the validation loss at the last measurement, for the two models. Which is closer to memorization?
5. Generate sixty tokens after the four beginnings of Chapter 23 with the two models, at a temperature of 0.8 and the top forty tokens. Do you see a difference in the text?
6. Compute the loss on validation for the two models, for each document alone. In how many documents was the new one better?

## For challenge

7. Repeat the pilot with seed 2027. Does it choose the same learning rate? What does this say about a choice made with three hundred steps?
8. Train a model of width 96 and three blocks, for two epochs, at the learning rate that a pilot like ours chooses for it. Where does it fall between the two models? What does this say about size and data?

## Answers

1. By the same computation: the embedding and the head are 2048 × 256 each, that is, 1,048,576. For each block: the query and the output are 256 × 256 each, and the key and the value 256 × 64 each, because each head is 32 wide, and the two shared heads together 64. The feed-forward network is 3 × 256 × 688, and normalization 2 × 256. A block is 692,736, the six blocks 4,156,416, and with the final normalization 5,205,248 parameters. By the rule, it needs 20 × 5.2 million, that is, about 104 million tokens: about 26 epochs on our four million tokens. So the larger a model grows on fixed data, the further we move from the rule.
2. Because choosing measures too. When we try two rates and take the better of them on a set, we take its luck on that set along with it: had the difference been chance, we would have chosen it by chance, and it would look better than it is. Had we chosen with the test and then measured on it, the number would be optimistic, and we would have no clean measurement left. We saw this in Chapter 34 when we chose among many versions. Here the test difference was slightly smaller than the validation difference in both languages: a small effect of this choice.
3. Because "lower" alone is satisfied by any difference, even by chance. Two models of the same size with two different seeds differ by hundredths, as we saw in Chapter 29. Had we written only "lower", we would count such a difference as success. The threshold says in advance: we want a difference worth paying three and a half times the size for, and a longer time in everything after it. Had we set it after seeing 0.194, it would be easy to choose it below that.
4. The mean training loss over the last two hundred steps is 3.911 for the base, and 3.699 for the new. The last validation mean is 4.011 and 3.817. The gap is 0.100 for the base and 0.118 for the new. The new one is slightly closer to memorization, as we expected for a larger model on the same data, but the difference is small, and validation was still falling. On Windows the numbers are close: a gap of 0.095 for the base and 0.117 for the new.
5. The texts are broken in both models: mostly correct words, with no meaning tying them together. Hardly any difference between them can be seen. Rather, in some beginnings a single piece repeats: *shahida al-waqt bi-bina'* (a phrase without meaning, "the time witnessed with building") in the base's text after *kan ya ma kan* ("once upon a time"), and in the new one's text after *tu'add al-miyah* ("water is considered"). The seed is the same, so if the two distributions are similar, sampling chose the same words. Likewise the new one produced the same English sentence after "The history of" and after "Water is". A few samples are not enough for comparison. The difference we measured, 0.2 nats per token, does not make the text understandable, but it shows in the mean over thousands of tokens.
6. The new one was better in every document: 36 of 36 in Arabic, and 29 of 29 in English. The improvement does not come from a few easy documents, but is in every text the model saw. On Windows, the same result: 36 of 36, and 29 of 29.
7. With seed 2027, it chose 0.001 too, and the difference of the two means was 0.153 instead of 0.179. The choice is stable here because the difference is larger than the seed's variation. But the pilot does not tell us about step 3860: it tells us which of the two rates is better at the start. We saw in the figure that the order between the two models flipped after 800 steps. The order between two rates may flip too, and we know only with a longer experiment. On Windows, it chose 0.001 with seed 2027 too, with a difference of 0.148.
8. The middle model has 698,016 parameters. Its pilot chose 0.001 too, with a smaller difference: 5.242 against 5.292. After two epochs, its best validation was at the last step: 4.012 in Arabic and 3.859 in English, with a mean of 3.936. So it falls between the two models, as we expect:

   | Model | Parameters | Mean validation |
   |---|---:|---:|
   | Base | 353,088 | 4.011 |
   | Middle | 698,016 | 3.936 |
   | New | 1,250,432 | 3.817 |

   The surprise is that the second step gave more than the first: from the base to the middle, with about twice the parameters, the loss fell by 0.075. From the middle to the new, with less than twice, it fell by 0.119. We have not yet reached a size at which the benefit diminishes on our data. But note a difference in the experiment: the base was trained at a rate of 0.003 from Chapter 23, not at a rate chosen by a pilot like this. Part of the first difference may come from the learning rate, not the size. To know, we train the base at a rate of 0.001 too. On Windows, the pilot chose 0.001 too, and the middle ended at 4.012 and 3.859: the same third decimal digit, with different weights.
