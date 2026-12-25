# Chapter 36 Exercises: The Serving Engine

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch36` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A model with 32 layers, 8 key-value heads, and 128 numbers per head, in bfloat16. How many bytes does a request with a question of 1000 tokens and a limit of 1000 reserve? How many such requests fit in 40 gigabytes?
2. In a static batch of four slots, the requests' limits are 8, 8, 8 and 64. How many steps does the batch pass through? What is the occupancy? What would it be in a continuous batch if many requests with a limit of 8 came after it?
3. A chat service and a nightly summarization service for millions of documents. Which measures matter most for each: tokens per second, time to first token, or completion time at the 95th percentile? Why?

## For practice

4. Sort the queue by limit, shortest first, then serve it with a continuous batch of eight slots. What happens to the completion time at the median and at 95%? Who pays the price of this order?
5. At the end of each request, compute how much of the memory it actually used, and compare it with what we reserved for it. What percentage of the reservation went unused?
6. Give each request a temperature and a generator with its own seed, and sample instead of taking the top token. Does every reply match what `generate_cached` generates with the same seed? Why must each request have its own generator?

## For challenge

7. Make the requests arrive over time: request i arrives i × 20 milliseconds after the start, and does not enter the queue before that. Compare the time to first token, from arrival, between the static and the continuous batch.
8. Add a deadline in steps for each request: if it has not finished after a number of steps, we stop it, return what it generated, and free its memory. How do the continuous batch's numbers change if the deadline is 20 steps?

## Answers

1. Per position: 32 layers × 2 (key and value) × 8 heads × 128 numbers × 2 bytes = 131,072 bytes, that is, 128 kilobytes. The request reserves 2000 positions: 262,144,000 bytes, about 250 megabytes. Only about 150 requests fit in 40 gigabytes, and we have not yet counted the weights themselves. Memory, not computation, is what limits the batch in large models.
2. The first token comes from the prefill, so the batch passes through 63 steps, until the request with a limit of 64 finishes. The other three requests finish after 7 steps. The busy rows are 7 + 7 + 7 + 63 = 84, of 4 × 63 = 252, that is, an occupancy of 0.33. In a continuous batch, every slot that empties after 7 steps is filled by a new request with a limit of 8, so the occupancy stays close to 1, until the queue runs low.
3. For chat: the time to first token, and the completion time at 95%. Whoever types a question waits for the reply to start, and a user who waits longer than others sees the service as slow, even if the mean is good. For nightly summarization: tokens per second. No one is waiting for a particular document, and what matters is that they all finish before morning at the lowest cost.
4. On our machine: in arrival order, the completion at the median is 0.63 seconds and at 95% 1.12. Shortest first, the median became 0.38, and at 95% 1.08, and the tokens per second about the same. On Windows: 0.36 and 0.63 in arrival order, then 0.25 and 0.69 shortest first: the median is faster, and 95% slightly slower. Half the requests finished much faster on both machines. Those who pay the price are the long requests: they start after all the short ones finish, so the last of them finishes after 1.19 seconds on our machine, and 0.76 on Windows. Had short requests kept arriving, the long one might never start. That is why "shortest first" alone is not enough in a real service.
5. We tried it on the questions of the frozen set from Chapter 34, with the fine-tuned model, and a limit of 64 per request. All 120 requests finished with EOS on our machine. We reserved 4,855,808 bytes for them, and they used only 1,050,112: 78% of the reservation went unused. On Windows 79%. The reply is about three tokens, and the reservation 64. This waste is what makes paged memory gain more than twice the requests in the same memory.
6. We gave each request a temperature of 1 and a generator with its own seed. Every reply, 16 of 16 on both machines, matched what `generate_cached` generates with the same seed. Had the batch had a single generator, each request would consume random numbers according to who was with it in the batch, so the same request's reply would change with who arrived alongside it. A generator per request makes its reply depend on it alone.
7. On our machine, with request i arriving after i × 20 milliseconds: the time to first token from arrival, at the median and at 95%, is 0.071 and 0.143 seconds in the static batch, and 0.004 and 0.017 in the continuous. On Windows: 0.048 and 0.12, then 0.002 and 0.002. In the static batch, a request that arrives waits until the whole batch empties. In the continuous, it enters the first slot that empties. This is the difference the user sees more than any other.
8. With a deadline of 20 steps, we stopped 33 of 65 requests on both machines, all the requests with a limit of 32 or 64. The engine generated 1101 tokens instead of 2040, in 139 steps instead of 279. The completion at 95% became 0.65 seconds instead of 1.12 on our machine, and 0.34 instead of 0.63 on Windows. The deadline shortens the wait, but it gives incomplete replies whose owners do not know they are incomplete unless we tell them. That is why we return with every reply the reason it stopped: `eos`, `max_new` or `deadline`.
