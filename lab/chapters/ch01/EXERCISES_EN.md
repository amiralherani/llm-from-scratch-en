# Chapter 1 Exercises: How Does a Computer Read Text?

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch01` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. How many bytes do Hello, *marhaba* ("hello" in Arabic) and 你好 each take in UTF-8? Work it out in your head, then check.
2. What is the first rule the tokenizer learns from the two documents `["ab", "cd"]` with `min_frequency=1`? Why?
3. What does it learn from `["a", "b"]` under the same condition?

## For practice

4. A tokenizer learned from `["ab"] * 4 + ["bc"] * 3`. What is the encoding of `abc`? What changes if you swap the counts 4 and 3?
5. Repeat the experiment of Section 1.8 with a cap of 320, once with the two English sentences alone, and once with the two Arabic ones alone. How many tokens does each phrase need?
6. Add to `texts` two sentences in a third language you know, then encode a new phrase in it before and after the addition. How many tokens did you save? You can also try this in the interactive tool.

## For challenge

7. Rewrite `encode` with a single loop that passes over the rules in their order and applies each one once. Is the result always identical? Why?
8. Prevent merges from crossing word boundaries, then repeat the experiment of Section 1.8 with a cap of 320. Did the number of tokens change? Which rules disappeared?

## Answers

1. **5, 10 and 6.** Five letters of one byte each, five of two bytes, and two characters of three bytes.
2. **`(97, 98)`**, that is, `ab`. The two pairs are tied, so we chose the numerically smaller.
3. **Nothing.** Each document has a single character, and we do not count pairs across document boundaries.
4. **`[259, 99]`**, that is, `ab` then `c`, because `ab` is more frequent, so we learned it first. After the swap, `bc` comes first, and the encoding is `[97, 259]`, that is, `a` then `bc`.
5. **In English alone: 8 and 31. In Arabic alone: 20 and 4.** The phrase whose language was absent stayed as raw bytes.
6. The result differs with your language and your sentences. Before the addition, the number of tokens will be close to the number of bytes, unless your language shares letters with English or Arabic. After it, the number falls by as much as the phrase's pieces repeat in the two sentences.
7. **Yes, always identical.** Applying a rule produces its new ID, and this ID appears only in rules we learned after it. So a later rule cannot open the door to an earlier one.
8. **It did not change here: 8 and 4** with the splitting method in `solutions.py`, and with 41 rules instead of 43. Rules that crossed words disappeared, such as *al-ta'allum yaht* (a word plus the start of the next one), which is a coincidence in our small texts, not a useful unit. And `solutions.py` relies on spaces, so it does not work as it is for a language such as Chinese.

The programmatic solutions to exercises 7 and 8 are in `lab/chapters/ch01/solutions.py`.
