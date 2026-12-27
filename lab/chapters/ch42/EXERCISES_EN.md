# Chapter 42 Exercises: Distributed Training by Hand

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch42` folder. Times differ from one machine to another, but the comparisons between weights and gradients come out the same, or almost, on every machine.

## For understanding

1. The gradients of our base model are 353,088 float32 numbers. How many megabytes does each process send per step with the ring all-reduce, with two processes, with four, and with a thousand?
2. Why must every process call the collective operations in the same order? What happens if process 0 sums array A then B, and process 1 sums B then A, and the two arrays are the same size? And what if their sizes differ?
3. A model with eight billion parameters trains with AdamW on eight GPUs. How many gigabytes does each GPU need for the weights, the gradients and AdamW's two averages, with data parallelism, and then with each of the three stages of ZeRO?

## For practice

4. Run `compare_ring` with three processes and an array of length 1000, then think about an array of length 3 and four processes. What breaks in `ring_all_reduce`? Fix it without changing the ring itself.
5. Repeat data parallelism with four processes instead of two, and compare with the single process as in Section 42.3.
6. Split the gradients into 1, 3, 7 and 21 buckets, and sum each bucket with one message. How does the talking time over thirty steps change?

## For a challenge

7. Build stage two of ZeRO: once each parameter's gradient has gone to its owner, the other processes drop it. Make sure the weights did not change, and count the gradients left in each process.
8. Split the attention of the first block across two processes by heads: each process gets two query heads and one shared key/value head, with the matching columns of `W_o`. Is the output the full output?

## Answers

1. The gradients are 1.41 megabytes. In the ring all-reduce each process sends 2(W − 1)/W of them: 1.41 megabytes with two processes, 2.12 with four, and 2.82 with a thousand. So with a thousand processes, each one sends only about twice the gradients. If every process sent its gradients to a single process, that process alone would receive 999 × 1.41, about 1.4 gigabytes, every step.
2. Because the processes do not know the arrays' names: they know this is the first call, and this the second. If the order differs and the sizes are equal, the library sums A from process 0 with B from process 1, without any error. The model then trains on wrong gradients, and you only see it in the loss, if you see it at all. If the sizes differ, the library stops with an error, or each process waits for a message of a size other than the one it receives, and they deadlock. That is why `ShardedAdamW` goes over the parameters in a single order in every process, and why it sorts them all the same way before assigning them.
3. Each parameter has 4 bytes for the weight, 4 for the gradient, and 8 for AdamW's two averages. With data parallelism each GPU holds 16 × 8 billion: 128 gigabytes. With stage one, the averages are split eight ways: 4 + 4 + 1, that is 72 gigabytes. With stage two, the gradients are split too: 4 + 0.5 + 1, that is 44. With stage three, everything is split: 16 / 8, that is 16 gigabytes. And this is before the layer outputs the backward pass keeps, which are also large.
4. With three processes and length 1000, `chunk` gives three pieces, 334, 333 and 333, and the result matches the library: 0.0. So the pieces need not be equal. But `torch.zeros(3).chunk(4)` gives only three pieces, not four: it does not make an empty piece. So process 3 asks for piece number 3, fails with an error, and the others keep waiting for a message that will never arrive, so they all deadlock. The fix is to pad the array with zeros until its length divides by the number of processes, sum, and then take the original length. Zeros do not change the sum. That is `ring_padded` in the solutions, and its result matches the library: 0.0. We do not run the broken case in the solutions, because it never ends.
5. With four processes, the first-step gradient differs from the single process by 9 × 10^-9, the four processes end with exactly identical weights, and the difference from the single process after thirty steps is 6 × 10^-5. So nothing in the method depends on the number of processes: only the order of summation changes. And note that a quarter of the batch, 4 rows, still gives the same gradient, because we divide by the number of tokens in the whole batch.
6. On our machine, the talking time over thirty steps: 0.14 seconds with one bucket, 0.25 with three, 0.46 with seven, and 0.93 with twenty-one, that is, one message per matrix. So the time is almost proportional to the number of messages, not to their size: all the gradients are only 1.4 megabytes, and each message costs about 1.5 milliseconds here however small it is. So why doesn't DDP always send a single bucket? Because a single bucket can only be sent after the whole backward pass ends, so talking does not overlap with computing. Medium buckets are sent while the first layers are still computing. So the bucket size is a balance between latency and overlap.
7. The weights after thirty steps are the data-parallel weights to the last bit: 0.0. And after the step each process holds 176,576 and 176,512 gradients, instead of 353,088: half. The talking is the same: the reduce to the owner happens in stage one too, and all that changed is that we dropped what we do not need. In a real implementation, the gradient is dropped as soon as its sum is complete during the backward pass itself, so all the gradients are never in memory at the same moment.
8. Yes: the largest difference between the split and the full output is 1.5 × 10^-8, the order of summation alone. Attention heads are independent: each head computes its weights and its output on its own, as we saw in Chapter 8. So if each process takes whole heads, with its shared head from Chapter 14, it computes them without talking to anyone. The talking happens once at the end of the layer, after `W_o`, as in the feed-forward network. That is why Megatron splits attention by heads, and the number of shared heads must divide by the number of processes. With two shared heads, we cannot split across four processes this way.
