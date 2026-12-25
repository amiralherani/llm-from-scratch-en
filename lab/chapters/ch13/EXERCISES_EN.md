# Chapter 13 Exercises: Rotary Position Embedding (RoPE)

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch13` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. With the first pair's frequency at 1 radian per position, how many positions does it need to complete a full turn? With the last pair's frequency of 0.000316?
2. Why do we rotate the queries and keys, and not the values? What would have happened had we rotated the values too?
3. In Section 13.4 we shifted all the positions by 300, and the scores did not change. Does this mean that the model does not know where it is in the text? Think about BOS.

## For practice

4. Change `base` from 10,000 to 100, then to 1,000,000, and repeat the comparison of Section 13.6 with the three seeds. What happens? Why do you expect that from the frequency table?
5. Repeat the task of Section 13.5 with a distance of 10 instead of 3: `K=10`. Does the picture change?
6. Train RoPE on the task of Section 13.5 on texts of length 32, and measure on texts of length 256: `test_T=256`. What do you expect?

## For challenge

7. In the task of Section 13.5, measure the accuracy of the version without positions at each position separately, from 3 to 31. Is it 26% everywhere? What do the numbers tell you about how it knows the order?
8. Use `after_another` with `prefix=10`: we take only the first ten tokens of the first text, so the second text falls at nearer positions. Compare with the full result. Did the loss in Section 13.7 rise because of the distance of the positions, or because of the first text?

## Answers

1. A full turn is 2π ≈ 6.28 radians. The first pair needs about 6 and a quarter positions. The last: 6.28 ÷ 0.000316 ≈ 19,900 positions. That is why it hardly moves in our texts.
2. The query and the key enter the dot product, and in it their two angles turn into a difference. The values, though, are summed with the attention weights as they are, and no dot product follows. So had we rotated the value at position n by an angle n × θ, the output would carry the absolute position's angle, and the absolute-position problem we wanted to be rid of would return.
3. No. The shift changed nothing because everything shifted together, and the scores depend on the distances alone. But the model knows where the start of the text is: BOS is at the start of every text, so it can know how far it is from it. So the absolute position comes from the distance to the start, not from a number that is given.
4. With base 100: 4.46, 4.48 and 4.49, slightly worse than 10,000 (4.43, 4.47 and 4.48). With base 1,000,000: 4.42, 4.46 and 4.49, like 10,000 and like the version without positions. A small base makes all the pairs rotate fast, so the angles repeat often within 128 positions and far mixes with near. A large base makes most pairs nearly fixed, so the model approaches "without positions". Since "without positions" was good on our corpus, the result did not worsen. The code is in `lab/chapters/ch13/solutions.py`.
5. The same picture: the table 100% at the positions it trained on and 0.08 after them, and RoPE 100% at every position. The version without positions is worse than before: 18% instead of 26%. The further the distance, the harder it is for it to count it from the mask alone.
6. At positions 3 to 31 it stayed at 100%, but at positions 32 to 255 it fell to 45%. This seems to contradict what we saw in Section 13.4, where the shift changed nothing. The difference is that a shift moves the whole text and does not change the distances between its tokens. A longer text, though, changes the distances themselves: the query at position 200 sees keys at distances of 100, 150 and 200, and in training it never saw a distance larger than 31. It did not learn to ignore keys at such distances, so some of them take from its attention what belonged to distance 3. RoPE does not generalize to distances it has not seen, even if it generalizes to positions it has not seen. That is why modern models need extra methods to extend the context.
7. No. The accuracy is 44% at position 3, then falls gradually to about 20% at position 31. The likeliest explanation: near the start the model can know its position roughly: if it spreads its attention equally over what comes before it, each token's weight is 1/(t + 1), and this changes a great deal between t = 3 and t = 4. Far from the start it changes very little between t = 30 and t = 31, so it is hard for it to know exactly where it is, let alone "three back". This is one of the ways of knowing the order that Haviv and colleagues described, and it explains why it is enough for short texts and not for precise distances.
8. With the seed-2026 model: with the whole first text, the loss rose from 4.43 to 4.49, with context up to 228 positions. With only the first ten tokens of it, it rose from 4.43 to 4.44, with context not beyond 127. Most of the rise came with the length. But length changes two things at once: the positions after 128, and the number of foreign tokens the model attends to. You saw in Section 13.4 that moving the positions alone changes nothing, so the likelier cause is the long distances and the many keys, as in exercise 6.
