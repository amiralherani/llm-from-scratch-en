# llm-from-scratch-big2026

## What it is
A small language model with 1,251,200 parameters,
in Arabic and English, trained from scratch in the book
*LLM from Scratch*.

## What it was made for
For learning only: to see every step from the byte to the answer.
Not for use.

## What it knows
- The frozen set: 40 right out of 120.
- By task, out of 24 each: addition 2, copying 13, larger 12, next number 12, translation 1.
- With the three seeds of the same recipe: 40, 41, 27.
- Against the base model with the same seed: it gained 22, and lost 7, with a p-value of 0.0081, and a range of 5 to 26.

## What it does not know
- Addition and translation: close to zero. So trust no number and no meaning from it.
- Free text: mostly correct words, with no meaning holding them together.
- Anything outside Chapter 24's short questions.

## The data
Arabic and English web texts from Chapter 23,
and questions made in Chapter 24.
The fingerprints of every file are in card.json.
