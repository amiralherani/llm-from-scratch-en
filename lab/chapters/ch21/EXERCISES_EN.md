# Chapter 21 Exercises: Saving and Resuming Training

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch21` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A model of a billion parameters trained with AdamW. How large is the checkpoint file at 32 bits if we save the weights, m, v and the best state so far? How large if we do not save the best state?
2. Our loop skips the batches it has trained on: it makes them and then leaves them. Why do we not skip by starting the generator from the eleventh batch directly? What does that require of `chunk_batches`?
3. We forgot to save t in AdamW, and saved m and v. What happens at the first step after resuming? Use what you know about bias correction.

## For practice

4. Save after step 100, then corrupt the file by writing only its first half into it. What does `torch.load` do? Then repeat with atomic writing: write only half the temporary file and do not replace. Did the old file remain sound?
5. Add `torch.nn.Dropout(0.1)` after the embedding, and train with saving at step 100 and resuming, once with restoring the generator and once without it. Do the weights match?
6. Save at step 100, and resume after changing the number of threads to 2: `torch.set_num_threads(2)`. Do the weights match bit for bit? Why?

## For challenge

7. Make `chunk_batches` start from a position in the order, instead of making the batches we are going to skip. Then check that resuming still matches the continuous training.
8. Save every 30 steps, and keep only the last three files. Then corrupt the last of them, and write a function that finds the newest sound file and resumes from it.

## Answers

The third digit after the decimal point may differ on your machine.

1. The weights 4 gigabytes, m and v 8, and the best state 4: about 16 gigabytes. Without the best state 12. That is why large models do not keep a "best state" in memory as we do, but measure validation at every save, and choose the best file from disk.
2. Because the order of the chunks is made whole from the seed, and the eleventh batch is chunks 60 to 65 in this order. We must make the whole order, which is cheap, but we do not need to read the first sixty chunks from the file. It is enough for `chunk_batches` to take the number of the first batch, and start the loop from it. That is exercise 7.
3. t goes back to 0, so it becomes 1 at the next step. Adam divides m by 1 − 0.9 = 0.1 and v by 1 − 0.999 = 0.001, even though they are already full. M̂ becomes ten times its true value, and v̂ a thousand times, and the step m̂ ÷ √v̂ is about three times smaller than its true value. The steps return to their size gradually as t grows.
4. `torch.load` rejects the half-written file with an error, so we cannot resume from it, and the earlier save is lost if we wrote over it. With atomic writing the old file remains sound, and we resume from it. The code is in `lab/chapters/ch21/solutions.py`.
5. With restoring the generator the weights match bit for bit. Without it they differ, because the dropout mask after resuming is not the mask in the continuous training. So the global generator has become part of the state.
6. On our machine they matched even with two threads: our operations are small, so PyTorch did not split them between the two threads. But this is not guaranteed. When PyTorch splits an operation between threads, each thread sums a part, and then the parts are summed in an order other than the single thread's order, so the last bit differs, and then the difference grows with training as we saw in Chapter 19. So bit-for-bit matching needs the same settings, the number of threads among them, not the state alone.
7. After the change, resuming matches the continuous training, as before, and becomes slightly faster.
8. We try the files from newest to oldest, and read each with `weights_only=True` inside `try`. The first file that is read without an error is the one we resume from. From step 90, after we corrupted the file of step 120, resuming matched the continuous training too.
