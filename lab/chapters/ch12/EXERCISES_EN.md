# Chapter 12 Exercises: RMSNorm, and Normalizing Before or After the Addition

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch12` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A model with 8 blocks and width 384, with two normalizations in each block and a final normalization. How many parameters are removed if we replace every layer normalization in it with RMSNorm?
2. What does RMSNorm give for the vector [2, 2, 2, 2] before γ? What does layer normalization give before γ and β?
3. In a paired comparison with three seeds, the difference was positive in two seeds and negative in the third, and its mean was a small positive. Do you announce that the first version is better? What do you need in order to decide?

## For practice

4. Measure the time of a forward and backward pass on a batch of size [8, 128, 64] for four layers: the layer normalization we wrote, the RMSNorm we wrote, `nn.LayerNorm`, and `nn.RMSNorm`. Run each hundreds of times and take the mean. Which is fastest?
5. Repeat the last experiment of Section 12.5, eight post-normalization blocks at a rate of 0.01, with linear warmup: the learning rate starts small and grows to 0.01 over the first 45 steps, then 150, then 300. Use `torch.optim.lr_scheduler.LambdaLR`. When does warmup rescue it?
6. Freeze γ in RMSNorm at one, with `requires_grad_(False)`, and train. Do you need γ?

## For challenge

7. Combine the two changes: RMSNorm in post-normalization blocks. How does it compare with layer normalization in post-normalization blocks?
8. In the trained layer-normalization model, measure for every normalization: what is the ratio of the |mean| of the vector entering it to the square root of the mean of its squares? Use `register_forward_pre_hook` to read each layer's input. What does the ratio say about the experiment of Section 12.4?

## Answers

1. Every layer normalization has γ and β, and RMSNorm has γ alone, so β is removed from every normalization: (2 × 8 + 1) × 384 = 6,528 parameters.
2. RMSNorm: the mean of the squares is 4, so each number is 2 ÷ √(4 + ε), that is, about one: [1, 1, 1, 1]. Layer normalization: zeros, because the vector after subtracting its mean is zeros. So do not expect a zero mean from RMSNorm's output.
3. No. The sign changed with the seed, so you do not know whether the difference is the effect of the change or the effect of the start. You need more seeds, and to compare the difference with what the seed alone changes. If the difference stays in the same direction in most seeds, and is larger than the seed's variation, it becomes worth reading.
4. On our machine, with one thread, the times were about: the layer normalization we wrote 580 microseconds, the RMSNorm we wrote 370, `nn.LayerNorm` about 180, and `nn.RMSNorm` about 360. RMSNorm is faster than layer normalization when we write both the same way. But `nn.LayerNorm` is faster than all of them, because PyTorch computes it in a single function written in C++, whereas `nn.RMSNorm` in this version computes step by step. The simpler formula is not enough on its own: speed comes from the way it is computed. Times differ from one machine to another. The code is in `lab/chapters/ch12/solutions.py`.
5. A warmup of 45 steps, that is, three epochs, was not enough: it stayed at 5.88. A warmup of 150 steps, ten epochs, rescued it: 4.47. 300 steps: 4.42. Warmup cures post-normalization's stumbling, but it adds a new setting that must be chosen: a short warmup does not help. We return to warmup and learning-rate scheduling in Chapter 19.
6. Without γ the best validation loss was 4.49, and with it 4.48, with seed 2026. No difference to read. This is expected: the layer that follows the normalization, the attention or feed-forward matrix, can multiply each dimension by any number, so it takes γ's place.
7. RMSNorm in post-normalization blocks: 4.38, 4.40 and 4.38 with the three seeds. Layer normalization in post-normalization blocks was 4.39, 4.39 and 4.37. So no difference here either: the effect of the order is large, and the effect of the kind of normalization is small.
8. The ratio is between 0.03 and 0.06 in the five normalizations. That is, the mean of the vector entering each normalization is a small part of its size, so subtracting it changes the vector very little. That is why RMSNorm did not differ from layer normalization in Section 12.4: what RMSNorm leaves out hardly exists in our vectors.
