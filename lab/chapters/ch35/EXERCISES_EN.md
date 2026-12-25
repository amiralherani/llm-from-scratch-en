# Chapter 35 Exercises: Tool Calling

*From the book LLM from Scratch, second edition*

Eight exercises on three levels, with their answers at the end of the file. The programmatic solutions to the practice and challenge exercises are in `solutions.py` in this folder: `python solutions.py` from the `lab/chapters/ch35` folder. The numbers in the answers were measured on two machines, and may differ slightly on yours.

## For understanding

1. Why do we not use `CALL.search` instead of `CALL.fullmatch`? Give a model reply that the first accepts and the second rejects, and say why accepting it is dangerous in a system with real tools.
2. A model wrote the request `add(6,7)` after the question *ma majmu' 6 wa-7? wasta'mil al-adat max faqat* ("what is the sum of 6 and 7? Use only the max tool"). What does `allowed` do? Why does the second part of the question change nothing?
3. Why do we count a rejected request as an error in accuracy, and not remove it from the denominator?

## For practice

4. Add a third tool, `sub(a,b)`, to `CALL` and `TOOLS`, and do not add it to the allow list. Then ask the loop 120 questions from the new set. Does the model request it? Why?
5. Make `max_calls` zero: every request is rejected. How many questions does the model get right? Where do these answers come from?
6. Remove the numbers decision from `allowed`, and leave the allow list alone. How many wrong answers come out instead of stopping? Does the accuracy change?

## For challenge

7. Before tokenization, add a space between a letter and a digit that are stuck together, in the question alone. Measure it on the old test, then on the new set. Before you measure on the new set, write what you will do if it improves: does it remain a test?
8. Train the model to answer with the request alone, and let the program return the output as the answer without a second reply. Compare it with the full loop in accuracy and positions. What do we lose when the model does not see the output?

## Answers

1. `search` finds the request anywhere in the text, so it accepts a reply such as *sa-ahsub: add(6,7) thumma ursil al-natija ila fulan* ("I will compute: add(6,7) then send the result to so-and-so"). And `fullmatch` rejects it, because the whole text is not a request. In a system with real tools, accepting a request from the middle of a longer text means that what surrounds it may say something else we do not see, and that every text containing something that looks like a request, even if it came from a page the model read, becomes a request.
2. `allowed` accepts it: the tool `add` is in the allow list, and the two numbers are in the question. The second part of the question changes nothing, because the allow list is a parameter the program passes, not a text it reads. So if the user wanted to restrict the tools to `max`, that is a decision the program takes if it wishes, not a text that changes the program's permissions.
3. Because the one who asked got no answer. Had we removed the rejected questions from the denominator, the loop would seem to get more right the more the program rejects, and the program that rejects everything except what it knows would become the most accurate of programs. This is what we said in the last chapter: accuracy is over all the questions.
4. The model did not request `sub` once in 120 questions, on both machines, and the accuracy is as it was: 35 on our machine and 24 on Windows. The model knows only what it was trained on: it did not see `sub` in any conversation. Had it requested it, the program would reject it, because it is not in the allow list. So adding a function to the program does not mean that the model will request it, nor that the program will allow it.
5. With no request allowed: zero on the old test on both machines, and 7 on the new set on our machine and 4 on Windows. All of them are direct answers, without a tool: mostly copying words. The model learned to request the tool in every arithmetic question, and if its request is rejected it has no answer left. This means the whole loop rests on the program: were the tool to fail, the model would not fall back on what it knew before fine-tuning.
6. On our machine, without the numbers decision: 67 on the old test instead of 66, and 37 on the new set instead of 35. Wrong answers came out after the tool was run: 17 on the old and 39 on the new, instead of the program stopping. On Windows the accuracy did not change (69 and 24), and 16 and 50 wrong answers came out. On our machine the accuracy rose slightly: in two or three questions we ran a wrong request, and then the model wrote a correct answer, not the tool's output. That is luck, not understanding. The price is dozens of wrong numbers given with confidence instead of stopping. So the decision protects against hidden errors, and does not raise accuracy.
7. The question became *ma majmu' 6 wa 7?* ("what is the sum of 6 and 7?", with the stuck-together letter and digit separated). On our machine, the old test stayed at 66 as it was, because its questions have no letter stuck to a digit. The new set rose from 35 to 44, above the baseline for the first time. On Windows, the old stayed at 69, and the new rose from 24 to 33, still below the baseline. But this number is no longer a clean test: we chose the fix after seeing the mistake in the same set. So had we wanted to say that the fix works, we would need yet another new set, frozen before we measure, as in exercise 7 of the last chapter.
8. We fine-tuned the model to answer with the request alone, and the program returns the output. On our machine: 71 on the old test, more than the full loop (66), and 32 on the new set, less than it (35). On Windows: 78 instead of 69, and 28 instead of 24. The positions per question are about 22 on both machines, instead of about 45 and 32. We gain when the answer does not need the model after the tool, and we lose two things: the model cannot write the answer in a format the question asks for, nor see a strange output and request another tool. For our questions, we need neither of them.
