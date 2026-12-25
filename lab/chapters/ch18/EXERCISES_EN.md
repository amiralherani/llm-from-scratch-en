# Chapter 18 Exercises: The Training Data Engine

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch18` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. A corpus of 10 billion tokens. How much memory do Python lists take, at 31 bytes per token? How large is its file in uint16? How large is the order of the chunks if a chunk is 2,048 long?
2. Why do we make the BOS target −100? What happens to the printed training loss if we leave it? Why does the training loss then become not comparable with the validation loss?
3. A chunk whose input is [a, b, EOS, BOS, c, d]. Draw the document mask by hand. How many pairs does it allow? How many does the causal mask alone allow?

## For practice

4. Make a corpus of four copies of our corpus, and change the texts and groups in each copy a little so they are not removed as duplicates. Then measure the memory with `tracemalloc`: once with `bigram.load_data` its own way, and once with `build_store`. How does each change from one copy to four?
5. In `chunk_batches` we turn the slice of the order into a list only at each batch: `order[i:i + size].tolist()`. Change it to turn the whole order into a list once at the start, then measure the memory while you read a hundred batches from the large file of Section 18.4. What changed, and why?
6. Train with chunks of 64 tokens with a random offset, and 12 chunks in the batch so that the number of targets per step stays 768. Compare with chunks of 128.

## For challenge

7. Write a shuffle buffer: it reads the chunks in file order, keeps K of them, and each time outputs one at random. Train with it with K = 6 and K = 24, and compare with full shuffling and with no shuffling.
8. Divide the training file into files of 2,048 tokens. Then write a version of `chunk_batches` that reads its chunks from all the files, without a chunk crossing from one file to another. How many targets does it cover in an epoch, compared with the single file?

## Answers

The third digit after the decimal point may differ on your machine, and the best epoch may differ by one.

1. In Python lists: 10 billion × 31 bytes = 310 gigabytes. In a uint16 file: 20 gigabytes on disk, and none of it in memory except what we read. The order of the chunks: 10 billion ÷ 2,048 ≈ 4.9 million chunks, × 8 bytes ≈ 39 megabytes.
2. Because BOS always follows EOS, so there is no language in it. Had we left it, about 1% of our targets would be an easy one that the model learns until its loss approaches zero, so the printed training loss would fall without the model learning anything. We measure the validation documents whole, with no BOS target in them, so the two losses would measure two different things.
3. The first document is [a, b, EOS], and the second [BOS, c, d]:

```text
1 0 0 0 0 0
1 1 0 0 0 0
1 1 1 0 0 0
0 0 0 1 0 0
0 0 0 1 1 0
0 0 0 1 1 1
```

   The document mask allows 6 + 6 = 12 pairs, and the causal mask alone 21. The nine remaining pairs are what the second document sees of the first.

4. On our machine, with one copy, about 0.45 megabytes remained in memory after loading the old way, and with four copies 1.70: about four times, and the peak was 0.66 then 2.47. With `build_store`, only about 0.02 then 0.05 megabytes remained afterwards, and its peak while working was about 0.15 then 0.35. What grew there is the first pass's records, a few hundred bytes per document, not the tokens. The code is in `lab/chapters/ch18/solutions.py`.
5. The peak that `tracemalloc` counted became 3.64 megabytes instead of 0.02. In the large file there are about 91 thousand chunks, and a Python list takes an address and an object for every number in it, about 36 bytes, instead of 8 in the tensor. Note: `tracemalloc` does not count the memory of PyTorch tensors, because PyTorch allocates its memory itself. The tensor itself, 8 × 91 thousand ≈ 0.73 megabytes, does not appear in its number, and the real comparison is about 0.7 against 3.6. The same lesson as Section 18.1, in a place we did not expect.
6. On our machine: 4.343, 4.370 and 4.353 with the three seeds, with a mean of 4.355, against 4.361 with chunks of 128. No difference worth mentioning, because our documents are short: the longest is 127 tokens, so a chunk of 64 sees more than half of any document. The price of short chunks appears when the documents grow long.
7. With the three seeds: with a buffer of 6, between 4.70 and 4.74, closer to no shuffling (4.93) than to full shuffling. With a buffer of 24, between 4.37 and 4.42 on our machine, close to full shuffling (4.36). On the Windows machine, seed 2026 with a buffer of 24 gave about 4.51, because the best epoch changed. So the buffer's size decides how far an example moves from its place in the file, and a small buffer makes the result more affected by chance.
8. In the single file, chunking without an offset covers 11,406 targets. With six files of 2,048 tokens it covers 10,772, 634 fewer, because the end of each file is not enough for a whole chunk, so it is left out. The smaller the files, the more is left out, which is why projects make them hundreds of megabytes: what is left out becomes a negligible part of them. The code shuffles (file, chunk) pairs together, so a batch comes from different files.
