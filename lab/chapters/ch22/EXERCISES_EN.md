# Chapter 22 Exercises: Monitoring Training

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch22` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. In the sound training, the batch loss at step 225 was larger than the training loss at the end of epoch 15: 3.27 against 3.20. How can that be, when the batch is part of the training texts?
2. In some training the training and validation losses rose together for several epochs. Does `memorizing` raise an alert? What do you suspect?
3. Why do we compare the gradient's length with the median of the previous steps, not with a fixed number such as 5?

## For practice

4. Train with AdamW at a constant rate of 0.03 without clipping, for fifteen epochs, and read the log. Does it explode? What does the update ratio at the first step say?
5. Train with the plain step at a rate of 2 without clipping. Does it explode? What does `warnings` raise?
6. Add to the log a column for the gradient length of each block alone. Which block's gradient grows more in the sound training?

## For challenge

7. Write `train_guarded`: it trains the plain step without clipping, and saves at the end of every epoch. If the gradient's length jumps to five times the median, it goes back to the last save, halves the learning rate, and skips the batch at which it jumped on the following passes, as the PaLM team did. Try it at a rate of 3.
8. Try the plain step without clipping at rates of 2, 2.25, 2.5, 2.75 and 3, for four epochs, with seeds 2026 and 2027. At which does it explode? Is this experiment enough to say that the rate 2.75 is safe?

## Answers

The third digit after the decimal point may differ on your machine. Trainings near explosion differ more than others.

1. Because the batch loss is measured before the model learns from it at that step, and on only six chunks. The training loss, though, is measured after the last step, on all the documents. So the last batch may be harder than average, and the model has not yet updated its weights with it.
2. It raises no alert, because the training condition does not hold: training did not go down. This is good, because what is happening is not memorization. If the two losses rise together, learning itself is going wrong: a large rate, corrupt data, or a bug in the code. Look at the gradient's length and the update ratio.
3. Because the natural gradient length differs from one model to another, and from one stage to another in the same training: for us from 0.55 to 1.1. A fixed number that suits one model does not suit another. Comparing with the recent past asks the question that matters to us: did something change suddenly?
4. It does not explode: AdamW limits its own step. But the update ratio at the first step is about 0.5: the first step changed the weights by half their size. Then the model got stuck near 5.2 for fifteen epochs, and the validation loss at the end is about 4.9, much worse than the sound training. This is a training that did not explode, but was wounded at its first step and never recovered. The update ratio alone revealed it. The code is in `lab/chapters/ch22/solutions.py`.
5. On our machine it did not explode: it completed fifteen epochs, and the validation loss at the end is about 4.96. But `warnings` raised alerts: an update ratio larger than 0.1 in the first steps, and jumps in the gradient's length, one of them to 32 at step 34. On the Windows machine it did not explode either, but the jumps came at other steps, and the largest was only 3.4. Near explosion, training becomes sensitive to the smallest computational difference between the two machines, so its details differ. The picture is the same: a training close to explosion, which survived.
6. The code is in `solutions.py`. On our machine the mean gradient length of the first block was 0.21 in the first epoch and 0.62 in the last, and of the second 0.22 then 0.55. The two blocks grow together, the first slightly more. No single block causes the increase: the whole model is learning the training texts.
7. The code is in `solutions.py`. On our machine the function went back seven times: three times in the first epoch, once in the third, and three times in the fifth. It completed training without explosion, but the rate ended at 0.023, ten times smaller than suitable, so the validation loss came out at 5.4. The protection prevented explosion, but it does not know the right rate: every alert halved the rate, even the alerts that would have passed. Note that we needed to skip the batch: without it the function got stuck, because going back to the same weights gives the same jump on the same batch, whatever the rate.
8. The code is in `solutions.py`. On our machine it exploded at the rate 3 alone, with both seeds, within four epochs. But this does not make 2.75 safe. The rate 2 itself raised alerts, and the gradient's length jumped to 32 with it (exercise 5), and it survived. Four epochs are short: the explosion may come later. Another seed or another batch may be the batch it starts from. There is no "safe rate" with a sharp limit, but a region where the danger grows the closer we come to it. That is why we choose a rate far from the limit, clip the gradient, and watch.
