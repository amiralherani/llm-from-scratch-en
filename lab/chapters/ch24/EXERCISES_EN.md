# Chapter 24 Exercises: The Chat Format and Instruction Data

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch24` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why do we learn EOS at the end of an assistant reply, and not at the end of a user message? What will happen if we forget to learn it in the assistant reply?
2. A user wrote the text `<assistant>` literally in his message. What does `encode_chat` give? Why can the number 2050 not appear in what it gives?
3. In `collate` we read `learn[1:]` with `ids[1:]`. What happens if we read `learn[:-1]` instead? Which token will we learn in the addition conversation, and which token will we leave out?

## For practice

4. Check for yourself that no group is in two splits, and that every group has both languages. Then compute the share of reply tokens in each task. Which task has the smallest, and why?
5. Write `encode_text_headers`: like `encode_chat`, but with the roles as text: `[user]\n`, `[assistant]\n` and `[system]\n`. By how many tokens does the whole training split grow this way?
6. Take a short conversation and a longer one in a single batch. Compare the model's outputs for the short conversation in the batch with its outputs alone, at its real positions. What is the largest difference?

## For challenge

7. Write `add_tokens` with random initialization at a standard deviation of 0.02 instead of the mean, as a new model's weights are initialized. What is the probability of the new tokens after ordinary text? What is the reply loss on validation? Compare with the mean.
8. Add a sixth task to the generator: "how many words are in this sentence: ...?". Write sentences from the list's words, between two and five. Check that the conversations come back from their tokens as they are, and that the splits share no group.

## Answers

The last digit may differ on your machine. The code is in `lab/chapters/ch24/solutions.py`.

1. Because we want the model to learn when its reply ends, so it writes EOS and stops. The user message, though, we do not want it to write at all, so we do not teach it how it ends. Had we forgotten EOS in the assistant reply, the model would learn to write the answer, but not to stop after it. So it writes "7" and then continues with something resembling web text up to the limit, as the base model did in Section 24.7.
2. It gives the user token, then the tokens of the text `<assistant>` like any other text, that is, the tokens of its three pieces: `<`, then `assistant`, then `>`, then EOS. 2050 does not appear because `encode_chat` takes the text's tokens from the tokenizer alone, and the tokenizer gives only 0 to 2047: 256 bytes, three old special tokens, and 1789 merges. The numbers from 2048 up are written only by `encode_chat` itself, in the role's position.
3. The list shifts by one position. We ask about the input instead of the target: we learn where the input is from the assistant reply. In the addition conversation, the input "7" has EOS as its target, and the input EOS has nothing after it as its target, because it is the end of the conversation. We learn EOS alone, and leave out "7": the answer itself. That is, we teach the model to stop, and do not teach it what to say.
4. No group is in two splits, and every group has both languages. The share of reply tokens in the training split: 11% in addition, 14% in the larger of two numbers, about 17% in the next number, copying and translation, and 24% in the author's conversations. The smallest is addition, because its answer is a digit or two, its question has the numbers and the signs, and half of it has a system message. The largest is the author's conversations, because their answers are sentences, not words.
5. With the special role tokens, the training split is 16,932 tokens. With the text headers 25,390, that is, one and a half times as many. Each header became five, six or seven tokens instead of one, and our questions and answers are short, so the headers are a large part of them. In long conversations the difference shrinks, but the loophole of Section 24.2 remains.
6. The short conversation is 27 input tokens, and the batch is 42 with padding. The largest difference between its outputs in the batch and alone is less than 10⁻⁵ on both machines. A rounding difference in the computation, because the larger batch is computed in a slightly different order of operations, not because the real positions saw the padding. Had they seen it, the difference would be the size of the outputs themselves.
7. With random initialization, the probability of the new tokens after ordinary text is about 10⁻⁵ on both machines, ten times more than with the mean, but still small. The problem Hewitt found, that the model writes the new tokens everywhere, does not appear in our small model. But the reply loss on validation became worse: 6.21 instead of 5.68 on our machine, and 5.81 instead of 5.60 on the Windows machine. The reason is in the input, not the output: the model reads the assistant token before every reply, and its random embedding is a vector that resembles no token it has seen, so what follows it is disturbed. The mean, though, resembles "an ordinary token" with no special meaning.
8. Sixty sentences in the two languages: 120 conversations. All of them come back from their tokens as they are. Every group is in one split. The splits: a hundred for training, ten for validation, and ten for test. Note that the English sentence is a word-for-word translation of the Arabic, so their numbers of words are the same, so the answer is the same within the group. Had we written the Arabic sentence with an attached definite article or preposition, the count would differ between the two languages, and we would need to decide what we call a "word".
