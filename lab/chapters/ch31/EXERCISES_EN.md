# Chapter 31 Exercises: The KV Cache

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch31` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why do we not need to keep the old queries, as we keep the keys and values?
2. A model with twenty-four layers, and eight key heads of 128 numbers each, in float16. How many bytes per position? How many for a context of eight thousand positions, for ten users at once?
3. In the prefill we pass the whole question at once. Why do we not pass it token after token too? What changes if we did?

## For practice

4. Compare `F.scaled_dot_product_attention` with `is_causal=True` against an attention you write by hand, on random tensors with four heads, for lengths 8, 24 and 88, in float32 and float64. Do they agree on your machine?
5. Break the mask: make `attend` allow every query to see all the keys. In which of the two cases does the mistake appear: the prefill, or the single-token steps? Why?
6. Keep the keys after the repetition, not before it. Do the scores change? What does the memory size per position become?

## For challenge

7. Write **batched decoding**: generate for four questions at once, with one cache of shape [4, …]. What do you do when the questions' lengths differ? When one reply ends before the others?
8. When the context fills, we stop. Write instead a **sliding window**: remove the oldest positions from the cache, and carry on. Do the RoPE angles stay correct? Does this match passing the last 128 tokens without a cache?

## Answers

1. Because a query is used once: when its position is compared with what came before it. The new token needs its own query, and the keys and values of what came before it. The queries of the old positions, though, no one will ask again: no new position needs to be compared with them.

2. Per position: 24 layers × 2 (key and value) × 8 heads × 128 numbers × 2 bytes = 98,304 bytes, that is, 96 kilobytes. For eight thousand positions, 8192 × 96 kilobytes = 768 megabytes. For ten users at once, 7.5 gigabytes. This is for a model with only eight key heads. Had it 32 heads without sharing, it would be four times that.

3. Because the prefill computes all the question's positions together in large matrix multiplications, and the computer is much faster at one large multiplication than at many small ones. Had we passed it token after token, the result would be the same, as we saw in Section 31.3, but slower. That is why people measure two different times in large models: the prefill time, which decides when the first token appears, and the step time, which decides the speed of what follows.

4. On our machine, the largest difference between the two functions in float32 is less than 10⁻⁶ for the three lengths, and in float64 less than 10⁻¹⁵. On the Windows machine, in float32 the same, and in float64: 4.5, then infinity, then 480. At 24 positions the function gave an infinite value in some outputs. The library function is correct in float32 on both machines, and wrong in float64 on Windows, as in Section 31.3. If what appeared on Windows appears on your machine, do not use this function in float64.

5. On our machine, the largest difference in the scores of the prefill positions is 7.3, and in the positions of the steps after it 0.11. On Windows: 6.7 and 0.27. The mistake begins in the prefill: every position in it came to see what comes after it. The single-token step, though, has as its only query the last position, and all the keys are before it, so the mask changes nothing in it. But it is not entirely correct: the second layer's keys for the old positions were computed from the first layer's wrong outputs in the prefill, and they are in the cache. So the mistake passes through the cache into every step after it.

6. The scores do not change: repetition does not change what attention computes, but where it happens. But the memory becomes 1024 bytes per position instead of 512. So repeating the heads before storing throws away what the shared heads saved in Chapter 14.

7. Our solution is the simplest case: four validation questions of one length, so the cache has shape [4, heads, positions, width], and there is no padding. The replies match generating each question alone. When one reply ends before the others, we keep passing it in the batch, and add nothing to what we return from it. This is simpler than removing it from the batch, but it wastes computation. When the questions' lengths differ, we need padding at the start of the shorter ones, a mask that prevents looking at the padding, and RoPE angles that start from each question's real position. This is what serving engines do, as we will see in Chapter 36.

8. The RoPE angles stay correct: every key was rotated by its real position's angle when it was computed, and RoPE makes attention follow the difference between the two positions alone, so nothing changes when we remove what came before. But the window does not match passing the last 33 tokens without a cache. With a window of 32 positions, the largest difference in the last token's scores is 0.14 on our machine, and 0.05 on Windows. The reason is that the second layer's keys for the positions in the window were computed when they could see what came before the window, so they carry something of it. Passing anew, though, sees only the window.
