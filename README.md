<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
  <img src="./assets/hero-light.svg" alt="Mahatma Kawa. I build with language models, and I like knowing why they work. Above the name, a band of four-petal kawung batik flowers grows from small to large." width="100%">
</picture>

I build AI systems at a large bank in Indonesia, mostly with language models. That work stays private, so this page is about the ideas underneath it. Each one has a picture and a small program you can run.

I've built and tested offline versions of an agent harness and a dreaming memory, trained LoRA adapters, and classified requests by reading logits. Of the four loops below, I've run hill climbing by hand; the fully automated version is something I'm still studying.

The pattern above is kawung, a batik motif from Yogyakarta. All examples and numbers here are made up for teaching.

You can find me on [LinkedIn](https://www.linkedin.com/in/mahatma-kawa).

## Dreaming: stop falling into the same hole

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/dream-dark.svg">
  <img src="./assets/dream-light.svg" alt="A small platform game played three times. In runs 1 and 2 the context holds only the task, and the robot falls into the same hole. A dream reads both runs and writes a note: hole after the tree, jump. In run 3 the note is in the context, and the robot jumps the hole and reaches the flag." width="100%">
</picture>

A language model starts every run with a blank memory. If it fell into a hole yesterday, nothing stops it falling in again today. Dreaming fixes that between runs: a model reads the logs of past attempts, works out what keeps going wrong, and writes it down as short notes. The next run gets those notes in its context. No weights change.

A wrong note repeats a mistake just as reliably as a good one prevents it. So I make each note point to the runs it came from, keep the old version to roll back to, and test on levels the notes have never seen. Passing the same level again only shows that it remembers.

Further reading: [Dreams, in Anthropic's docs](https://platform.claude.com/docs/en/managed-agents/dreams).

<details>
<summary>Try it in Python</summary>

```python
from collections import Counter

def play(level, notes):
    """Walk right. Jump a hole only if a note warns about the thing before it."""
    for here, ahead in zip(level, level[1:]):
        if ahead == "hole" and here not in notes:
            return f"fell after the {here}"
    return "reached the flag"

def dream(notes, logs):
    """Read past runs and return new notes. One fall is bad luck, two are a lesson."""
    falls = Counter(log.removeprefix("fell after the ") for log in logs if log.startswith("fell"))
    return notes | {thing for thing, times in falls.items() if times >= 2}

level = ["grass", "tree", "hole", "grass", "flag"]
notes, logs = set(), []

for run in (1, 2, 3):
    logs.append(play(level, notes))
    print(f"run {run}, notes {sorted(notes)}: {logs[-1]}")
    notes = dream(notes, logs)

print("new level, tree:", play(["tree", "hole", "grass", "tree", "hole", "flag"], notes))
print("new level, rock:", play(["grass", "rock", "hole", "flag"], notes))
```

Prints:

```text
run 1, notes []: fell after the tree
run 2, notes []: fell after the tree
run 3, notes ['tree']: reached the flag
new level, tree: reached the flag
new level, rock: fell after the rock
```

</details>

## LoRA: most of a change fits in a low rank

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/lora-dark.svg">
  <img src="./assets/lora-light.svg" alt="Top: a frozen matrix plus the product of two thin trained matrices gives an adapted matrix of the same shape. Bottom: the same change learned at three ranks. Rank 1 captures 82%, rank 2 captures 98%, and rank 3 captures 98%." width="100%">
</picture>

LoRA freezes the model and learns the update as a product of two thin matrices, B × A. The bet is that adapting a trained model takes a simple change, so a low rank can hold it. In the bottom row, the change was built from two patterns plus noise. Rank 2 finds both, and rank 3 mostly spends its extra numbers on noise.

B starts at zero, so the first step begins from exactly the original model. A starts random, because if both were zero, neither would ever get a gradient. After training, B × A can be added into the weights, so the adapter costs nothing extra at run time.

Further reading: [the LoRA paper](https://arxiv.org/abs/2106.09685).

<details>
<summary>Try it in Python</summary>

```python
import random

random.seed(1)
n = 8

def times(B, A):
    return [[sum(b * A[k][j] for k, b in enumerate(row)) for j in range(n)] for row in B]

def noise(rows, cols, size):
    return [[random.gauss(0, size) for _ in range(cols)] for _ in range(rows)]

target = times(noise(n, 2, 1), noise(2, n, 1))  # a change made of two patterns

def left_over(rank, steps=1500, lr=0.02):
    A, B = noise(rank, n, 0.1), noise(n, rank, 0)
    for _ in range(steps):
        now = times(B, A)
        err = [[now[i][j] - target[i][j] for j in range(n)] for i in range(n)]
        dB = [[sum(err[i][j] * A[k][j] for j in range(n)) for k in range(rank)] for i in range(n)]
        dA = [[sum(err[i][j] * B[i][k] for i in range(n)) for j in range(n)] for k in range(rank)]
        B = [[B[i][k] - lr * dB[i][k] for k in range(rank)] for i in range(n)]
        A = [[A[k][j] - lr * dA[k][j] for j in range(n)] for k in range(rank)]
    now = times(B, A)
    miss = sum((now[i][j] - target[i][j]) ** 2 for i in range(n) for j in range(n))
    return miss / sum(x * x for row in target for x in row)

for rank in (1, 2):
    print(f"rank {rank}: {2 * n * rank} numbers, {left_over(rank):.0%} of the change missed")
```

Prints:

```text
rank 1: 16 numbers, 18% of the change missed
rank 2: 32 numbers, 0% of the change missed
```

</details>

## Harness: don't take the model's word for it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/harness-dark.svg">
  <img src="./assets/harness-light.svg" alt="Left: a model surrounded by tools, context and guardrails. Right: on the first try the model says it upvoted a post, but the check finds it is still on the sign-in page. The harness signs in. On the second try the vote is on the page." width="100%">
</picture>

A harness is the code around the model, in three parts. Tools are what it can do. Context is what it gets to see. Guardrails are what keeps it honest and in bounds, such as a step limit or a check on the result. In a talk by Tejas Kumar, an older model is asked to upvote a post. It hits a sign-in page and still reports success. He leaves the prompt alone and fixes the harness.

The guardrail that catches it looks at the browser, never at the model's summary. A failure reported honestly is already progress, because the harness can now act on it. It is one demo, not proof, but the habit is a good one: look at the world, not the claim.

Further reading: [Harnesses in AI: A Deep Dive](https://ai.engineer/talks/ai-agent-harnesses), Tejas Kumar, AI Engineer Europe 2026.

<details>
<summary>Try it in Python</summary>

```python
class Browser:
    signed_in = False
    voted = False

    def upvote(self):
        self.voted = self.signed_in  # does nothing until you sign in

def model(browser):  # stands in for a real language model
    browser.upvote()
    return "Done, I upvoted it."

def harness(browser, max_tries=3):
    for attempt in range(1, max_tries + 1):
        claim = model(browser)
        print(f"try {attempt}: model says {claim!r}, page shows a vote: {browser.voted}")
        if browser.voted:
            return "success"
        if not browser.signed_in:
            browser.signed_in = True  # a fixed step in code, not left to the model
    return "failed, and says so"

print(harness(Browser()))
```

Prints:

```text
try 1: model says 'Done, I upvoted it.', page shows a vote: False
try 2: model says 'Done, I upvoted it.', page shows a vote: True
success
```

</details>

## Loops: what wraps the agent matters more over time

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/loops-dark.svg">
  <img src="./assets/loops-light.svg" alt="Four nested rings. From the inside: the agent loop calls tools until the task is done; the verification loop grades the result and sends it back; the event-driven loop starts a run from a message or a schedule; the hill climbing loop reads traces and tunes the harness. Below, a chart: over three changes the practice score climbs from 25 to 100 percent, while the hidden score rises to 100 and then falls to 50." width="100%">
</picture>

LangChain describes four loops, each built on the last. The agent loop does the task. The verification loop grades the result and sends it back with feedback. The event-driven loop starts runs without anyone asking. The hill climbing loop reads the traces those runs leave behind and changes the harness itself: prompts, tools, even the grader.

The outer loop is the powerful one, and the easiest to fool. If it keeps every change that raises the score, it can end up fitting the test cases, as the third change in the chart does. So change one thing at a time, and keep some cases out of its sight to judge the final version.

Further reading: [The Art of Loop Engineering](https://www.langchain.com/blog/the-art-of-loop-engineering), Sydney Runkle, LangChain.

<details>
<summary>Try it in Python</summary>

```python
def agent(rules, text):  # stands in for a real agent; "rules" is its harness
    return next((label for word, label in rules.items() if word in text), "other")

def score(rules, cases):
    return sum(agent(rules, text) == want for text, want in cases) / len(cases)

practice = [("refund my order", "billing"), ("cannot sign in", "account"),
            ("the invoice looks wrong", "billing"), ("nice app", "other")]
hidden = [("refund please", "billing"), ("sign in fails", "account"),
          ("the app crashes", "other"), ("thanks for the help", "other")]
ideas = [("refund", "billing"), ("nice", "account"), ("sign in", "account"), ("the", "billing")]

rules = {}
for word, label in ideas:
    changed = {**rules, word: label}
    before, after = score(rules, practice), score(changed, practice)
    print(f"{word!r}: practice {before:.0%} to {after:.0%}, {'keep' if after > before else 'drop'}")
    if after > before:
        previous, rules = rules, changed

print(f"hidden cases: {score(previous, hidden):.0%} before the last change, {score(rules, hidden):.0%} after")
```

Prints:

```text
'refund': practice 25% to 50%, keep
'nice': practice 50% to 25%, drop
'sign in': practice 50% to 75%, keep
'the': practice 75% to 100%, keep
hidden cases: 100% before the last change, 50% after
```

</details>

## Semantic if: one pass, then decide

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/semif-dark.svg">
  <img src="./assets/semif-light.svg" alt="A race on one time axis for the request 'Compare our last three reports'. Reading the scores takes one pass and is done: easy 7 percent, medium 23 percent, hard 70 percent, so ordinary code picks the large model. Writing the same answer as JSON takes nine passes, one per token, and is still running long after." width="100%">
</picture>

A model runs once for every token it writes. Ask it to label a request as JSON and you wait for the brackets, the quotes and the key, when all you wanted was one word. But the first pass has already scored every possible next token. So offer a few answer words, read their scores, and stop. **One pass, no text to generate or parse, and a decision your `if` can use.**

How much time that saves depends on the setup, because the first pass also has to read the prompt. In [SemIf](https://github.com/TheoLeeCJ/SemIf-OpenJev)'s published test, 21 yes/no decisions took 1.0 second by reading scores and 5.3 seconds by writing a short list, with the same 4B model on one RTX 3090. Putting the rule before the request saves more, since the server can reuse the part that never changes.

Fast doesn't mean right: it can still pick the wrong option, though never one you didn't offer. Two things help. Make each answer word a single token, and read the word itself, because labels like A, B and C can make a model favour a position. The idea became popular through Jev, a closed service by TypeSafe; SemIf is the open project I learned the method from.

<details>
<summary>Try it in Python</summary>

```python
import math

OPTIONS = ["easy", "medium", "hard"]
CLUES = {"easy": {"hi": 1.5, "thanks": 1.5}, "medium": {"find": 2, "reports": 1.25},
         "hard": {"compare": 1.35, "three": 1}}

def next_word_scores(text):  # stands in for one pass through a real model
    words = text.lower().split()
    scores = {o: sum(CLUES[o].get(word, 0) for word in words) for o in OPTIONS}
    return {**scores, "banana": 9.0}  # a real model scores every word it knows

def read(text):
    scores = next_word_scores(text)
    total = sum(math.exp(scores[o]) for o in OPTIONS)  # only the words on offer count
    return {o: math.exp(scores[o]) / total for o in OPTIONS}

for text in ["hi and thanks", "find the opening hours", "compare our last three reports"]:
    p = read(text)
    model = "large" if p["hard"] > 0.5 else "small"
    print(f"{text:<31} hard {p['hard']:>3.0%}  {model} model")
```

Prints:

```text
hi and thanks                   hard  5%  small model
find the opening hours          hard 11%  small model
compare our last three reports  hard 70%  large model
```

</details>

<sub>The pictures are drawn by [one Python script](./scripts/build.py) with no dependencies. Typefaces: [Bricolage Grotesque](./scripts/fonts/BricolageGrotesque-OFL.txt) and [IBM Plex Mono](./scripts/fonts/IBMPlexMono-OFL.txt), both under the Open Font License.</sub>
