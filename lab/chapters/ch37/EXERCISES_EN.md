# Chapter 37 Exercises: The Complete Pipeline

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch37` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why are the hashes of the inputs alone not enough to decide whether to rerun a stage? Give an example from our chapters.
2. Why do we not write a stage's time in its outputs, but in the manifest alone? What would have happened to the stages after it had we written it in `serve.json`?
3. On two machines, the tokenizer came out the same, and the weights differ. Does this mean that an experiment on Windows does not confirm an experiment on our machine? What do you compare between the two machines, then?

## For practice

4. For each stage, print the number of code files it depends on, and whether `ch16/modern.py` is among them. Which stages are rerun if you change a line in it?
5. Delete `evaluate.json` from the run folder, and run the pipeline. Which stages are rerun? Why is the engine stage not rerun, even though it comes after it?
6. The evaluation and engine stages turn the questions into tokens with `S.ENC`. Is `merges.json` among their inputs? Write a function that checks each stage: does it import `ch24/chat.py`, without mentioning `merges.json` in its inputs?

## For challenge

7. When do the two machines part ways? Save the base model's weights before training, and after one step, ten, a hundred and a thousand, on each machine. Then compare their hashes, and the largest difference between two corresponding weights.
8. Pretrain for fifty steps with two threads, then with one thread with `torch.set_num_threads(1)`, on the same machine. Are the two hashes the same? What does this mean for what we write in the environment?

## Answers

1. Because the output depends on the code too. Had we changed the learning rate written in `pretrain.py`, or fixed a bug in `chunk_batches`, the token files would stay as they are, and the model would change. In Chapter 31 we fixed a bug in the attention mask, and no data file changed. So had we hashed the inputs alone, we would skip training after the fix, and the old model with the bug would remain.
2. Because the time differs from one run to another, even if nothing changed. Had we written it in `serve.json`, its hash would change on every run, and we would never skip the engine, nor any stage that reads its file. What changes without reason is not put in the outputs that are hashed. We put it in the manifest, where we read it and do not hash it.
3. No. The experiment on Windows repeats exactly what we described, with the same data, tokenizer and code, and gives slightly different weights. If the two results agree in what we conclude, such as that fine-tuning did not teach addition, and that the continuous batch is faster, this is a stronger confirmation than two runs on one machine: the result did not come from a peculiarity in one machine's computation. So we compare the data byte by byte, and the results by what we conclude from them, together with their range, as we did with the seeds of Chapter 29.
4. The corpus depends on two files, pretraining on 22, the questions on one file, fine-tuning on 25, evaluation on 34, and the engine on 32. And `ch16/modern.py` is in pretraining, fine-tuning, evaluation and the engine, not in the corpus nor in the questions. Changing a line in it reruns four stages of six, the longest of them pretraining. On Windows exactly the same numbers, because the code is the same.
5. Evaluation alone is rerun. Its output was missing, so its existing outputs did not equal its recorded outputs. The engine, though, does not read `evaluate.json`: its inputs are the fine-tuned weights and the frozen set, and nothing of them changed. So a stage does not depend on what comes before it in the order, but on what it reads of it.
6. No. Evaluation and the engine import `ch24/chat.py`, which reads `merges.json` when we import it, and we did not write it in their inputs. The function found them: `['evaluate', 'serve']`, on both machines. The remedy is to add `data/web_tokens/merges.json` to the inputs of each. We did not do it in the text, to leave the hidden input to be seen in an exercise.
7. On both machines, we saved the weights after 0, 1, 10, 100 and 1000 steps, and compared each file with its counterpart. The largest difference between two corresponding weights:

   | Step | Largest difference |
   |---|---|
   | 0 | 7 × 10⁻⁹ |
   | 1 | 1.4 × 10⁻⁷ |
   | 10 | 5 × 10⁻⁷ |
   | 100 | 0.0018 |
   | 1000 | 0.35 |

   The surprise is that the two machines did not agree even at step 0, before any training: the same seed, the same random number generator, and a difference in the eighth decimal place, because turning random numbers into a normal distribution passes through mathematical functions whose libraries differ slightly between the two machines. Then the difference grows: about twentyfold at the first step, then roughly a thousandfold every hundred steps at the start, until at step 1000 it was about the size of the weights themselves. Training magnifies small differences, as weather magnifies a small difference in today's measurement. That is why we do not ask for identical weights between two machines, but for results from which we conclude the same thing.
8. On our machine, after fifty steps with two threads and then with one thread: the two hashes differ, and the largest difference between two weights is about 5 × 10⁻⁷. On Windows, with eight threads and then with one thread, the weights matched exactly: their difference is zero. The machine's library there sums in the same order whatever the number of threads at this size, and our machine's library does not. The number of threads alone, on the same machine and with the same code, changes the last digits of the weights, because it changes the order of summation. That is why we write it in the environment. Had we wanted the same bytes on two machines, we would have to fix the number of threads, the library, and sometimes the processor itself. This we cannot always do, so we compare the results by what we conclude from them.
