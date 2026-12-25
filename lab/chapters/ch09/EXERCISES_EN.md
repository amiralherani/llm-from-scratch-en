# Chapter 9 Exercises: The Feed-Forward Network

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch09` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. How many parameters are in a feed-forward network of width d = 128 and f = 512, with the two biases and without them? Does the number change with the text length?
2. The feed-forward input has shape [3, 20, 128], and f = 512. What is the shape of the hidden layer? What is the shape of the output?
3. Why is it not enough to make f much larger without an activation function?

## For practice

4. Compute GELU(0), and its gradient at zero. Use `requires_grad_()` and `backward()` as in Chapter 3. Does a zero output mean a zero gradient?
5. Replace `gelu` in `FeedForward` with `torch.relu`, and train `WithFFN` on the "same language?" task. Does it solve it?
6. Replace attention with a simple mean of the two words' embeddings, that is, weights of 1/2 and 1/2 always, and try a linear layer after it, then the feed-forward network. What do you expect from the argument of Section 9.1? What happens?

## For challenge

7. In the trained "same language?" model, count the neurons whose activation never exceeds 0.05 in any example. Then remove the "both Arabic" detector we found in Section 9.5, by setting its row in W_up and its bias to zeros. What happens to the accuracy on the both-Arabic examples?
8. Write a feed-forward network without the two biases. Prove by experiment that its output for a zero vector is zero. Why? Does that make the mask unnecessary?

## Answers

1. With the two biases: 2 × 128 × 512 + 512 + 128 = 131,712. Without them 131,072. It does not change with the text length: the same two matrices for every position.
2. The hidden layer is [3, 20, 512], and the output [3, 20, 128]: each of the sixty positions passes on its own.
3. Because the two layers without activation are a single linear transformation, as in Section 9.2, whatever f is. Great width adds no bend; the activation is what adds it.
4. GELU(0) = 0, and its gradient at zero is 0.5: half the probability times 1, and the other product is zero. The output is zero and the gradient is not zero, and a neuron silent at zero still learns. ReLU, though, has a gradient of exactly zero for negatives.
5. Yes, it solves it too: any non-linear activation function gives the bend. The difference between ReLU and GELU appears in deeper models trained longer, not in a task of this size. The code is in `lab/chapters/ch09/solutions.py`.
6. The argument says that the linear layer alone can never do it with equal weights. That is what happens: it stays at about the share of "no" itself, 54% on training and 39% on test. With the feed-forward network it hits on every example. So what is missing in Section 9.1 is the bend, not attention.
7. In our run 11 of 64 neurons never exceed an activation of 0.05 in any example: always silent. Removing the "both Arabic" detector does not change the accuracy at all: it stays at 100% on the both-Arabic examples and on the others. Other neurons carry the same information, and the detector was the clearest of them, not the only one. We do not say that a single neuron "is" the place of the answer: the information is spread over many neurons, and this is one of the reasons large models are hard to read. The code is in `solutions.py`.
8. Without the two biases: down(gelu(0 × W_up)) = down(gelu(0)) = down(0) = 0. But the mask is still necessary, because padding does not reach the feed-forward network as zero: the normalization before it makes it β, and the position embedding is added to it.
