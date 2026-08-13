<h1 align="center">🔤 Kronecker V2 — Problem 5</h1>
<p align="center"><b>Making the codec reversible, and removing the output layer</b><br>
<i>ERA V5 · Session 7 assignment</i></p>

---

> **The problem, as set:**
> *"Kronecker is forward deterministic (same word will always give same embedding). How do I make a reverse of
> this? If we can do this, then we can get rid of the final head as well! Then we can have a vocab of 1M as
> well without any issues!"*

## 📦 Where this starts — Kronecker V1

The published paper (*Kronecker Embeddings*, Rohan Shravan) attacks the **input** side of a language model.

Ordinarily a model looks each word up in a stored table with one row per word. At the course's settings that is
**131,072 × 8,096 = 1.06 billion numbers** — a billion parameters spent before a single attention head exists,
and 17 GB of memory once the optimiser's bookkeeping is counted.

**V1 replaces that table with a rule.** Instead of storing a row, it *builds* one from the word's spelling:

```
"cat"  ->  bytes 99, 97, 116
       ->  mark a 256 x 32 grid at (byte value, position), scaled by 1/sqrt(length)
       ->  8,192 numbers, of which 3 are non-zero
       ->  one shared learned projection turns those into the model's width
```

The grid is fixed arithmetic — nothing in it is learned. Only the projection is, and it is shared by every
word. Which produces the property the whole family is built on:

> **The vocabulary size disappears from the arithmetic.** `8,192 × 8,096 = 66.3 million` numbers, whether the
> vocabulary holds thirty thousand words or five hundred thousand.

| What V1 achieved | |
|:--|:--|
| Input-side parameters | **66.3 M** instead of 1.06 B — a **93.75%** saving |
| Quality vs. an ordinary model | **2.5% ± 0.2% lower loss** (0.083 nats) over 3 seeds, at 124 M parameters on 2.5 B words |
| Training speed | **1.43×** fewer steps to reach the ordinary model's final quality |
| Robustness to typos | top prediction survives a single-character typo **55.5%** of the time vs **47.3%** |
| Cost in vocabulary | none — the input path stops growing with it entirely |

### 🔓 What V1 deliberately left alone

**The output layer.** The paper's stated scope is *"replace the input embedding table, change nothing else"*,
and it is explicit that the usual trick of reusing the input table as the output table is **architecturally
inapplicable** here: the code is 8,192 wide while the model is 8,096, and a rectangle whose shape does not fit
cannot be reused.

So after V1, the model still carries **a second billion-parameter table at the other end** — and it still grows
with the vocabulary, which is exactly the cost V1 removed from the input side.

The paper's §8.3 sketches a fix — a head that predicts byte distributions in parallel, and a variational
variant — and states plainly that **neither hypothesis has been tested.**

**That is where this work starts.**

---

## 🏁 The conclusion, up front

**The output layer can be removed and replaced by spelling the word out, and it trains from the first step —
which is what the instructor believed impossible.** But only if the letters are produced **in order**.
Producing them all at once, which is the version the paper sketches, costs about **forty times the entire
gain** the approach exists to deliver, and no decoding trick recovers more than a quarter of that.

**The best design we found is not pure spelling at all.** It is a small lookup for the thousand commonest
words, with spelling for everything else — which removes **90%** of the damage, cuts invented words from
**22% to 9%**, and keeps the unlimited vocabulary the whole exercise is for.

```
cost per word (lower is better) — 5 versions, 3 random starts each, 15 runs

1. ordinary lookup table          3.412  ████████████
2. grid input, ordinary output    4.053  ██████████████
5. hybrid: lookup + spelling      4.612  ████████████████            <- best speller
4. spelling, letters in order     5.166  ██████████████████
                                         ─────────────────────────────────────────
   blind guessing (4,096 words)   8.318  █████████████████████████████
3. spelling, all at once          9.722  ██████████████████████████████████
```

| | cost | damage removed | invented words | verdict |
|:--|--:|--:|--:|:--|
| **3.** letters all at once | 9.722 | 0% | 77.4% | ❌ ruled out — worse than guessing at random |
| **4.** letters in order | 5.166 | 80% | 22.4% | ✅ works, and the smallest |
| **5.** hybrid — lookup + spelling | **4.612** | **90%** | **8.9%** | ✅ **the recommendation** |

*Everything below is how we got there, what each number means, and how to check it.*

---

**📄 The full write-up is [`docs/working_report.html`](docs/working_report.html)** — five tabs, every term
explained in plain language, every experiment with its code. This README is the same story in short.

---

## 📑 Contents

| | |
|---|---|
| [📦 Where this starts — Kronecker V1](#-where-this-starts--kronecker-v1) | what the published paper did, and what it left |
| [🏁 The conclusion, up front](#-the-conclusion-up-front) | the answer, before the working |
| [🎯 1. The problem, in one page](#-1-the-problem-in-one-page) | what the output layer is, and why it is in the way |
| [🧭 2. What we set out to test](#-2-what-we-set-out-to-test) | six questions, and where each is answered |
| [🔍 3. Finding one](#-3-finding-one--the-word-can-be-read-back-even-from-a-badly-wrong-grid) | the word can be read back |
| [🔍 4. Finding two](#-4-finding-two--the-old-method-fails-at-the-start-for-a-measurable-reason) | why the old decoder fails at the start |
| [🔍 5. Finding three](#-5-finding-three--the-words-that-compete-are-spelled-completely-differently) | competing words are spelled differently |
| [🔍 6. Finding four](#-6-finding-four--what-that-costs) | what that costs |
| [🔍 7. Finding five](#-7-finding-five--the-repair-and-why-it-is-also-smaller) | the repair, and why it is smaller |
| [🔍 8. Finding six](#-8-finding-six--hand-the-common-words-to-a-lookup) | hand the common words to a lookup |
| [📊 9. The training runs](#-9-the-training-runs) | five versions, measured |
| [🏁 10. Conclusion](#-10-conclusion) | what we can and cannot say |
| [🔁 11. Reproducing everything](#-11-reproducing-everything) | exact commands |
| [🚧 12. Limitations, prior art, and how to attack this](#-12-limitations-prior-art-and-how-to-attack-this) | |

---

## 🎯 1. The problem, in one page

A language model has three parts. An **input layer** that turns each word into a list of numbers, a **middle**
that does the thinking, and an **output layer** that turns the middle's answer into a guess at the next word.

```mermaid
flowchart LR
    A["word id<br/>e.g. 812"] --> B["<b>input layer</b><br/>look it up in a table<br/>1.06 billion numbers"]
    B --> C["<b>the middle</b><br/>the transformer<br/>unchanged throughout"]
    C --> D["<b>output layer</b><br/>a score per word<br/>1.06 billion numbers"]
    D --> E["the next word"]
    style B fill:#ffe9d6,stroke:#e0a640
    style D fill:#ffd6d6,stroke:#c0392b
```

**What the output layer actually does**, since everything turns on it: it holds one row of numbers for *every
word the model knows* — 131,072 rows at the course's settings. To predict, it compares the middle's answer
against every row and produces **one score per word**.

```
the middle says: "something soft, indoors, a thing a cat sits on"

  the output layer scores all 131,072 words:
     mat    8.4     <- highest, so this is the answer
     floor  7.9
     rug    7.1
     ...
     banana -2.3
```

So it can only ever choose from a **fixed menu**, and its size is set by **how long that menu is**.

The published paper replaced the *input* layer with a rule that **builds** each word's numbers from its
spelling — saving 94% — and left the output layer untouched. **Problem 5 asks whether the same rule can run
backwards at the output layer.** If a grid can be turned back into a word, the model could spell its answer out
letter by letter, and the output layer's billion numbers would disappear.

<details>
<summary>📐 <b>The codec — what the grid is</b></summary>

Every token is a piece of text, and every piece of text is a sequence of bytes. The codec marks a grid:
**256 rows** (one per possible byte value) × **32 columns** (one per position in the word).

```
the word "cat"   ->   c = 99,  a = 97,  t = 116

           column:    1      2      3      4    ...  32
      row  97 'a'     .    0.577    .      .         .
      row  99 'c'   0.577    .      .      .         .
      row 116 't'     .      .    0.577    .         .

flatten -> 8,192 numbers, of which exactly 3 are non-zero
```

Nothing here is learned — it is the same arithmetic on the first training step and the last. **Reading it
back** is the reverse: look down each column, take the tallest.

</details>

---

## 🧭 2. What we set out to test

Six questions, ordered so the cheap ones that could kill the idea come first.

| # | Question | What we found |
|:--|:--|:--|
| 1 | Can a grid be turned back into a word at all — and does it still work when the numbers are wrong? | ✅ **Yes, and not close.** 3,000 of 3,000, still all 3,000 with the numbers **80% wrong** → [§3](#-3-finding-one--the-word-can-be-read-back-even-from-a-badly-wrong-grid) |
| 2 | Why exactly did the instructor's method fail at the start of training? | ✅ **The "closest word" wins by luck.** No better than pure chance — and the search is only needed when *writing*, never when training → [§4](#-4-finding-two--the-old-method-fails-at-the-start-for-a-measurable-reason) |
| 3 | When a model is unsure, are the competing words spelled similarly or differently? | ❌ **Completely differently, 96.5% of the time.** The harmless case is 3.5% of text → [§5](#-5-finding-three--the-words-that-compete-are-spelled-completely-differently) |
| 4 | What does that cost, in a number comparable to something? | ❌ **About 40× the paper's whole achievement.** Only 22% of belief reaches the intended words → [§6](#-6-finding-four--what-that-costs) |
| 5 | Is there a repair, and what does it cost? | ✅ **Yes — let each letter see the ones before it.** Removes 80%, and needs 4× *fewer* numbers → [§7](#-7-finding-five--the-repair-and-why-it-is-also-smaller) |
| 6 | Could a small lookup handle the common words and leave the rest to spelling? | ✅ **Yes, and it is the best design tested.** Removes 90% → [§8](#-8-finding-six--hand-the-common-words-to-a-lookup) |
| 7 | Does a model with no output layer actually train? | ✅ **It trains, from the first step.** 15 runs → [§9](#-9-the-training-runs) |

---

## 🔍 3. Finding one — the word can be read back, even from a badly wrong grid

**What we asked.** The reading rule is "take the tallest number in each column". That obviously works on a
perfect grid. But a model's grid is never perfect — it will put 0.56 where 0.58 belongs and scatter junk where
zeros belong. The instructor's second obstacle is exactly this: *"they're very close but they're not same, so
how do we make it invertible?"*

**What we did.** Took 3,000 real words, built their grids, spoiled them with random mess of a controlled size,
and read them back. "80% mess" means what we added is 80% as large as the grid itself — roughly twenty-five
times worse than the case he worries about.

We also removed an assumption hiding in the earlier work: that experiment *told* the decoder how long the word
was. A real model does not know that. So we reserved one row to mean **"the word ends here"** and let the
decoder find it.

```
the word "mat"    m = 109, a = 97, t = 116

column 1:  row 109 is the tallest   ->  'm'
column 2:  row  97 is the tallest   ->  'a'
column 3:  row 116 is the tallest   ->  't'
column 4:  the "ends here" row wins ->  stop

result: "mat"    — no vocabulary consulted, nothing searched
```

**What came out.**

| mess added | none | 5% | 10% | 20% | 40% | 80% |
|:--|--:|--:|--:|--:|--:|--:|
| recovered exactly, of 3,000 | ✅ 100% | ✅ 100% | ✅ 100% | ✅ 100% | ✅ 100% | ✅ 100% |

```
column 1 of "mat", with 80% mess added
  the correct row ('m')             0.4992
  the tallest of the 255 wrong rows 0.0238    ->  the right answer is 21x taller
```

The mess spreads thinly across all 8,192 numbers so each cell receives a sliver, while the marks stay tall.

**What it means.** The second obstacle does not arise. It is aimed at a decoding method we are not using —
reading columns is indifferent to small errors. And the length assumption is gone, for the price of one row out
of 256.

---

## 🔍 4. Finding two — the old method fails at the start, for a measurable reason

**What we asked.** The instructor's third obstacle: at the very beginning of training the model produces
nonsense, so there is nothing to learn from. *"Initially getting these numbers when the model is random is
impossible."* Is that true of the architecture, or of his particular decoder?

**What we did.** Reproduced his method. He turns numbers into a word by **comparing them against every word in
the vocabulary and keeping the closest** — like identifying a song from a hummed snippet. We generated a random
output, as an untrained model would produce, and ran that comparison against 3,000 real words.

**What came out.**

```
trial 1   best '____________'   0.0313   = 2.83 chance widths
trial 2   best 'etched'         0.0494   = 4.47
trial 3   best 'itational'      0.0293   = 2.66

the natural wobble in this score when nothing is going on = 1/sqrt(8192) = 0.011
the largest of 3,000 random draws should be 3 to 4 wobbles above nothing — which is what it is
```

❌ **The winner is a chance winner.** Not a faint signal — no signal. Being told *"you said `ocup`, the answer
was `mat`"* teaches nothing, because `ocup` did not win for a reason.

The same comparison once the model is nearly right tells the other half:

```
with a nearly-correct output:  the right word scores 0.9995,  runner-up 0.4007
```

**What it means.** The method works beautifully once trained and cannot train without itself — a real deadlock,
but in **the decoder**, not the architecture. The search is only needed when the model is *writing*, where the
answer is genuinely unknown.

> [!IMPORTANT]
> **During training the correct word is sitting right there in the data.** We can grade each letter directly
> against it, which needs no search and works from the first step. *A search is what you do when you do not
> know the answer.*

---

## 🔍 5. Finding three — the words that compete are spelled completely differently

**What we asked.** Spelling only goes wrong when the model is torn between words spelled *differently*. Torn
between `cat` and `cot` — one letter apart — nothing goes wrong. Torn between `cat` and `dog`, the letters can
be mixed into `cog`. So in real writing, which kind of choice is it facing?

**What we did.** Ran GPT-2 over **3,048 positions** of ordinary English stories — meaning we made it predict,
3,048 separate times, and looked at what it said. It is used only as a source of realistic opinions; nothing
was trained. At each position we took the words genuinely in play (the smallest set covering 90% of its belief,
capped at eight) and counted **in how many letter positions they disagree**.

```
a real position from the run — the model has read "...After playing":

  " with" 31%   " around" 30%   " the" 12%   " a" 11%   " Spot" 8% ...

  position:    1    2    3    4    5    6    7
  " with"     ' '  'w'  'i'  't'  'h'   -    -
  " around"   ' '  'a'  'r'  'o'  'u'  'n'  'd'
              same DIFF DIFF DIFF DIFF DIFF DIFF        -> 7 slots disagree
```

**What came out.**

| | |
|--:|:--|
| **96.5%** | of positions have **two or more** disagreeing letters — the case that goes wrong |
| **3.5%** | differ in only one letter — the harmless case |
| **5.83** | disagreeing letters on average |

**And your question — is it worse for short words or long ones?** Broken down by the length of the word that
actually came next:

| length | share of text | slots disagreeing | cost | belief on non-words | mixtures that are real words |
|--:|--:|--:|--:|--:|--:|
| 1 | 16.2% | 5.4 | 2.49 | 53% | 47% |
| 3 | 10.7% | 5.1 | 2.68 | 51% | 49% |
| 5 | 17.6% | 6.0 | 3.98 | 69% | 31% |
| 7 | 5.0% | 6.9 | 5.38 | 83% | 17% |
| 11+ | 0.2% | 7.2 | 6.37 | 90% | 10% |

⚠️ **Short words cost *less* in total** — fewer letters to disagree about. **But their mistakes are
unfixable**: half the wrong spellings are themselves real words, which nothing can detect. **Long words cost
more but their mistakes are removable** — 90% gibberish, which a vocabulary check strikes out.

**The vowel rule was tested, and fails.** For three-letter entries the middle letter is a vowel only **52.2%**
of the time — a coin toss. The vocabulary is full of three-letter fragments like `ing` and `tly` that are not
words.

**What it means.** Competing words are meaning-neighbours, and meaning-neighbours disagree everywhere. The
harmless case barely exists in real language. But the split between short and long words points at a design —
[§8](#-8-finding-six--hand-the-common-words-to-a-lookup).

---

## 🔍 6. Finding four — what that costs

<details>
<summary>📏 <b>First: what "cost" means, since every number below is one</b></summary>

A model does not output a word. It outputs **a percentage for every word it knows**, adding to 100%. To score
it we care about one of those percentages: the one given to the word that actually came next. Cost is that
percentage put through a logarithm, sign flipped so lower is better.

| the model gave the true word… | cost |
|:--|--:|
| a certainty | 0.000 |
| a 50% chance | 0.693 |
| a 10% chance | 2.303 |
| a 1% chance | 4.605 |
| 0.02% — blind guessing among 4,096 words | 8.318 |

**Every 0.69 of cost means half as much credit**, wherever you start. So any gap becomes a plain multiplier:
a gap of 3.51 means `e^3.51` = **33 times less** credit for the right answer.

It is also called *loss*, *cross-entropy* or *surprise*; the unit is *nats*. **Perplexity** is the same number
made friendlier — raise `e` to the cost — and reads as *"as unsure as choosing blindly between this many
words"*.

</details>

**What we asked.** *"It sometimes invents words"* is not a result. We needed a number: when a model spells its
answer one letter at a time, where does its belief actually end up?

**What we did.** At each of the 3,048 positions, compared what the real model believed against **the closest
thing a letter-by-letter speller could possibly say** — not a badly trained one, the best any such design could
ever manage. The gap is the cost of the design itself, with training quality taken out.

**What came out.**

```
of every 100 units of belief, averaged over 3,048 positions:

  22  ████████            reach the words it meant
  15  █████               reach other real words        (confidently wrong)
  63  █████████████████   reach strings that are not words at all
```

| | |
|--:|:--|
| **3.51** | mean cost (median 3.23) |
| **0.083** | ← the published paper's **entire** headline achievement, for comparison |
| **≈ 40×** | the damage, relative to the whole gain the approach exists to deliver |

**Is it only the hard cases?** We committed in advance to what each shape would mean. It is the unfavourable
one:

| how sure the model was | share of text | cost | belief on non-words |
|:--|--:|--:|--:|
| 😶 no idea (favourite < 25%) | 11.7% | 5.37 | 83% |
| 🤔 unsure (25–50%) | 48.9% | 4.14 | 74% |
| 🙂 fairly sure (50–75%) | 23.8% | 2.97 | 58% |
| 😀 **very sure (> 75%)** | 15.6% | **0.94** | **19%** |

Even where the model is very sure, a fifth of its belief lands on gibberish — still 11× the paper's entire
gain.

**The obvious repair, and why it is not enough.** Refusing to output non-words recovers only **28%**:

```
cost with independent letters                   3.51
  saved by refusing to output non-words        -0.98      (28%)
= cost after the check                          2.52
```

Because for short words most wrong spellings *are* real words — the six of eight in `cat`/`dog`.

**What it means.** ❌ Deciding the letters independently is ruled out. Not expensive — unusable.

<details>
<summary>🧮 <b>Why the belief splits — the diagram</b></summary>

```
                     100  ("cat" or "dog", equally likely)
                      |
        slot 1: c or d ├──────────────┐
                      c 50           d 50
        slot 2: a or o ├──┐        ┌──┤
                    ca 25 co 25  da 25 do 25
        slot 3: t or g ┌┴┐ ┌┴┐    ┌┴┐  ┌┴┐
                     cat cag cot cog dat dag dot dog
                      ✓   ✗   ✗   ✗   ✗   ✗   ✗   ✓
                    12.5 each

"cat" deserved 50 and receives 12.5 — the other 75 went to words nobody meant
```

</details>

---

## 🔍 7. Finding five — the repair, and why it is also smaller

**What we asked.** Is there a version of spelling that does not fall apart?

**What we did.** Decide the letters **one at a time, left to right, each told what the earlier ones chose** —
the way a person spells a word out loud.

```
ALL AT ONCE                            IN ORDER

summary ──┬─> slot 1: 'c' or 'd'       summary ──> slot 1: 'c'
          ├─> slot 2: 'a' or 'o'                     └──> slot 2: 'a'   (knows slot 1 chose 'c')
          ├─> slot 3: 't' or 'g'                           └──> slot 3: 't'   (knows it is spelling "ca")
          └─> ...                                                └──> "ends here"

can produce "cog"                      cannot produce "cog"
```

✅ **The first letter carries the choice.** Once slot 1 commits to `c`, the model has already picked the cat
one and every later slot knows. The belief divides **once**, which was always correct.

**What came out — and it is smaller, not bigger.**

| | grows with | numbers to learn |
|:--|:--|--:|
| all at once — 15 separate answering machines | **the number of letter slots** | 15 × (128 × 257) = **493,440** |
| in order — one machine, used 15 times | **the model's width, squared** | 16,512 + 74,496 + 32,896 = **123,904** |

<details>
<summary>⚙️ <b>Why — "repeated" versus "reused"</b></summary>

**Not** about adding stages to the model. The middle is identical in both. The only question is whether the
last part exists in **fifteen copies** or in **one copy used fifteen times**.

*All at once* must produce all fifteen answers from the same 128 numbers at the same instant. Slot 1 and slot
7 must give different answers from identical input, so they cannot share — the only way to differ is to have
numbers of their own. Fifteen copies.

*In order* asks the same question fifteen times: *"given what I have written so far, what comes next?"* One
machine can answer that. What distinguishes slot 7 from slot 1 is **what it is holding in mind** — a scratch
value that exists only while the word is being written, never stored and never trained.

```
the middle hands over 128 numbers
   +--> those become the machine's starting memory
 STEP 1  updater: memory + "nothing yet" -> new memory ;  answer -> 'm' 74%
 STEP 2  updater: memory + 'm'           -> new memory ;  answer -> 'a' 81%
 STEP 3  updater: memory + 'a'           -> new memory ;  answer -> 't' 88%
 STEP 4  updater: memory + 't'           -> new memory ;  answer -> "ends here" 95%
```

**Repeated** is hiring fifteen specialists, each separately paid, all answering at once from the same briefing.
**Reused** is hiring one person who writes the word out, keeping their place. Memory traded for time —
0.69 s per training step against 0.30.

</details>

> [!NOTE]
> ⚠️ **That ordering reverses on a large model.** The two costs are equal at a width of about
> `257 × slots ÷ 3` ≈ 1,300. Ours is 128 wide; the course's is 8,096, where the in-order version would be ~3×
> *larger*. The way out is to run the machine's memory narrower than the model — at width 512 the whole design
> costs about **5.7 M** numbers against an ordinary layer's 1,061 M.

---

## 🔍 8. Finding six — hand the common words to a lookup

**What we asked.** Finding three showed short words are where the *unfixable* damage lives. So: keep a small
stored list for those, and let the speller handle everything else?

**What we did.** Selected the list by **how common a word is**, not how short. Measured how much running text
the commonest *N* words cover.

| lookup holds the N commonest words | covers | left to the speller | its size at width 8,096 |
|--:|--:|--:|--:|
| 128 | 66.0% | 34.0% | 1.0 M |
| 512 | 83.8% | 16.2% | 4.1 M |
| **1,024** | **90.8%** | **9.2%** | **8.3 M** |
| 2,048 | 95.9% | 4.1% | 16.6 M |

*(a full ordinary output layer at that width is 1,061 M)*

**How it fits with predicting one letter at a time.** It is not a second machine. The lookup is **extra options
on the menu at the first step**:

```
STEP 1 menu, in-order:  256 letters + "ends here"                     =   257 options
STEP 1 menu, hybrid:    256 letters + "ends here" + 1,024 whole words = 1,281 options
STEP 2 onward, both:    256 letters + "ends here"                     =   257 options
```

```
common word:   "She picked up the ___"
               STEP 1 -> " ball" 14%  ->  DONE.  one step, no letters, no coordination problem

rare word:     "The dog was very ___"      (answer: "mischievous")
               STEP 1 -> 'm' 31%  ->  we are spelling
               STEP 2 -> 'i'  ...  STEP 12 -> "ends here"
```

Same machine, same memory, same updater — one longer menu at step one. Every word has exactly one route
through it, so nothing is double-counted.

**What it means.** ✅ Each half of the problem goes to the mechanism that handles it best: the short common
words to the lookup where they cannot be mis-spelled at all, the long rare ones to the speller where mistakes
are the removable kind.

---

## 📊 9. The training runs

**What we asked.** Findings one to six are analysis — none shows a model learning. Does a model with no output
layer train at all, and how much does each repair actually recover?

**What we did.** Five versions differing in exactly one component each, three random starts apiece, everything
else held identical.

| Version | input layer | output layer |
|:--|:--|:--|
| **1. ordinary** | look up in a table | a score for every word |
| **2. grid input** | 🔶 built from spelling | a score for every word |
| **3. all at once** | built from spelling | 🔶 15 letters, decided together |
| **4. in order** | built from spelling | 🔶 15 letters, each seeing the earlier ones |
| **5. hybrid** | built from spelling | 🔶 1,024 whole words on the first menu, then letters |

```
4.5 M words of simple English stories · 4,096-word vocabulary covering 98.7% of the text
4 layers, 128 wide, ~2 M numbers · 1,500 steps of 32 x 128 words per run · 3 seeds per version
the middle, the data, the optimiser, the schedule and the seeds all held identical
```

**What came out.**

```
cost per word (lower is better)

1. ordinary lookup table          3.412  ████████████
2. grid input, ordinary output    4.053  ██████████████
5. hybrid: lookup + spelling      4.612  ████████████████            <- best speller
4. spelling, letters in order     5.166  ██████████████████
                                         ─────────────────────────────────────────
   blind guessing (4,096 words)   8.318  █████████████████████████████
3. spelling, all at once          9.722  ██████████████████████████████████
```

| Version | cost ↓ | spread | vs. v2 | perplexity | belief on non-words | output machinery |
|:--|--:|--:|--:|--:|--:|--:|
| 1. ordinary lookup | 3.412 | 0.042 | −0.641 | 30 | — | 524,288 |
| 2. grid input, ordinary output | 4.053 | 0.084 | — | 58 | — | 524,288 |
| 3. spelling, all at once | ❌ 9.722 | 0.047 | **+5.669** | 16,679 | 77.4% | 493,440 |
| 4. spelling, in order | 5.166 | 0.066 | +1.113 | 175 | 22.4% | **123,904** |
| **5. hybrid** | ✅ **4.612** | 0.118 | **+0.559** | 101 | **8.9%** | 254,976 |

```
letters all at once                        +5.669     the design as sketched
  letters in order                         +1.113     80% of the damage removed
  in order, plus a lookup for common words +0.559     90% of the damage removed
```

✅ **It trains.** The spelling versions start near 29 — blind guessing at every letter — and end near 5.
Nothing stalled, and no vocabulary was consulted during training at any point.

✅ **The mechanism is visible, not assumed.** Belief on non-words: 77.4% → 22.4% → 8.9%. The scores improve
because the invented words go away, which is the explanation predicted beforehand rather than invented after.

> [!IMPORTANT]
> ❌ **Version 3 is worse than random guessing.** Blind guessing across the vocabulary costs 8.318; version 3
> costs 9.722. It gives the correct word *less* credit than picking one at random would, because it spends
> most of its belief on strings that are not words.

⚠️ **The grid input came out worse than a lookup table here** (+0.641), the opposite of the published result.
Almost certainly scale — theirs is 124 M numbers on 2.5 B words, ours 2 M on 6 M. Reported as measured, and
treated as **unable to test** their claim rather than contradicting it.

---

## 🏁 10. Conclusion

The output layer **can** be removed and replaced by spelling the word out, and it **trains from the first
step** — the thing the instructor described as impossible. But only if the letters are produced **in order**.
Producing them all at once costs about forty times the entire gain the approach exists to deliver, and no
decoding trick recovers more than a quarter of it.

The best design found is not pure spelling: **a small lookup for the thousand commonest words, with spelling
for everything else.**

| Version | cost | damage removed | invented words | verdict |
|:--|--:|--:|--:|:--|
| 3. all at once | 9.722 | 0% | 77.4% | ❌ ruled out — worse than guessing |
| 4. in order | 5.166 | 80% | 22.4% | ✅ works, and the smallest |
| 5. hybrid | **4.612** | **90%** | **8.9%** | ✅ **the recommendation** |

**What the claim should be — not** *"the output layer can be deleted for free"*:

> **The output layer can be removed — but only if the letters are produced in order, and better still if the
> commonest words are kept in a small lookup.** Here is exactly what each version costs, what it saves, and
> why the version the paper sketches fails.

---

## 🔁 11. Reproducing everything

```bash
pip install -r requirements.txt
cd src
```

| command | produces | time |
|:--|:--|--:|
| `python measure_codec.py` | findings 1 and 2 | 40 s |
| `python step0_diversity.py` | findings 3 and 4 | 4 min |
| `python step0b_by_length.py` | finding 5, by word length | 6 min |
| `python bench.py` | timings and parameter counts | 1 min |
| `python train.py --steps 1500 --seeds 0 1 2` | all 15 training runs | 2.5 h |

💻 **No GPU required.** Everything here was produced on an 8-core laptop with no graphics acceleration.
Experiments 3–5 download GPT-2's weights (548 MB) once; it is used only as a source of realistic next-word
distributions and is never trained.

💾 `train.py` is **safe to stop at any point** — each version is written to `results/` the moment it finishes,
and a mid-run checkpoint is saved every 100 steps. Re-running the same command resumes where it stopped. This
was verified by killing a run mid-flight: it resumed and finished with an *identical* loss.

⏱️ A ten-minute version that already shows the main gap:

```bash
python train.py --steps 400 --seeds 0 --arms kron+parallel kron+sequential
```

### 🗂️ Layout

```
docs/working_report.html    the full write-up — 5 tabs, every term explained
src/codec.py                the byte codec, forwards and backwards
src/heads.py                the three output layers: all-at-once, in-order, hybrid
src/model.py                a small transformer with swappable input and output
src/data.py                 corpus and vocabulary construction
src/gpt2.py                 a minimal GPT-2, loaded from published weights
src/measure_codec.py        findings 1-2
src/step0_diversity.py      findings 3-4
src/step0b_by_length.py     finding 5
src/train.py                the training runs
results/*.json              every number quoted anywhere, as produced
```

---

## 🚧 12. Limitations, prior art, and how to attack this

> [!WARNING]
> The numbers are only worth what their limits allow.

| Limitation | Consequence |
|:--|:--|
| **Scale** — 2 M numbers on 6 M words; the paper's own comparison is 124 M on 2.5 B | Nothing automatically transfers |
| **The grid input came out worse than a lookup here** | Almost certainly scale. Treated as unable to test their claim, not as contradicting it |
| **Undertrained** — nothing converged; the in-order version was still improving steeply | +1.113 and +0.559 are **upper bounds**: "removes *at least* 80% / 90%" |
| **The hybrid's 90.8% coverage is measured on children's stories** with a deliberately small vocabulary | The weakest number here, and the first thing to re-check |
| **English only** — Indic scripts use 3 bytes per character, so more slots are in play | The damage should be worse there. Untested |
| **One measurement was too small to use** — a per-word score over 48 positions, spread ±2.8 | Every number quoted comes instead from the main measurement over 24,576 positions, spread under 0.12 |
| **Version 5's seed spread is 0.118**, widest of the five | Not enough to change the ranking, but it is the newest code |

### 📚 What is not new

| | |
|:--|:--|
| **The letter-by-letter output layer** | Proposed in the paper itself, §8.3 as "Hypothesis A" — with the note that it has never been tested. **This work is the first test of it**, and names an obstacle the paper does not mention |
| **Producing letters in order** | Roughly how byte-level models such as ByT5 already work. Not our invention. What is ours is measuring *why* the all-at-once version fails, and by how much |
| **Splitting the output into frequent + remainder** | Close to **adaptive softmax**. What is not standard is the remainder being a *speller*, which preserves the unlimited vocabulary |

### 🔨 How to attack this

| # | Attack | How | What it would show |
|:--|:--|:--|:--|
| 1 | The 90.8% coverage | Point the corpus at varied English, re-run `step0b_by_length.py` | Coverage will drop. If far, the hybrid's advantage shrinks |
| 2 | The candidate cap of 8 | Raise `K_MAX` in `step0_diversity.py` | Cost should go **up**. If it goes down, our measurement is wrong |
| 3 | Undertraining | `--steps 6000` on versions 2, 4, 5 | Gaps should narrow. If v5 does not close further, its advantage is smaller than claimed |
| 4 | Seed spread | `--seeds 0 1 2 3 4 5` | Whether v5's 0.118 is noise or genuine instability |
| 5 | English-only | Run findings 3–5 on Hindi or Telugu | Damage should be worse. A limitation, not a result |

> [!CAUTION]
> **What would falsify the main claim:** version 3 coming within about 1.0 of version 2 on a longer run or
> broader corpus, or versions 4 and 5 failing to separate from each other. Both are cheap to test and the
> commands are above.

---

<p align="center">
Built for ERA V5 Session 7, against the Kronecker Embeddings paper (Rohan Shravan, The School of AI).<br>
<i>The by-length analysis and the hybrid design came out of a suggestion during review — that if short words<br>
are where the unfixable damage lives, they might be worth handing to a lookup.</i>
</p>
