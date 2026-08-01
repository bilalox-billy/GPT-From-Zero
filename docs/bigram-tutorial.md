# Tutorial: Building a Bigram Language Model from Scratch

This tutorial explains the code in `src/bigram.py` in plain language.

You do **not** need prior machine learning experience. If you know a little Python (lists, loops, functions), you can follow along. Intermediate readers will also find notes marked **Going deeper** that explain *why* the design works.

By the end, you will understand:

- what a language model is
- how text becomes numbers a computer can learn from
- how we train a tiny model to predict the next character
- how that model generates new text

---

## 1. What are we building?

Imagine you are reading Shakespeare, letter by letter:

```text
H e l l o
```

After seeing `H`, what letter comes next? Maybe `e`.  
After seeing `e`, what comes next? Maybe `l`.

A **language model** learns these kinds of patterns from lots of text. Then it can guess the next character, and the next, and the next — which is how it “writes.”

The model in this file is the simplest useful version: a **bigram** model.

### What does “bigram” mean?

- **uni-gram**: look at 1 thing at a time  
- **bi-gram**: look at pairs (2 things)

In our case: given the **current character**, predict the **next character**.

Example with English letters:

| Current character | Likely next characters |
|-------------------|------------------------|
| `q`               | almost always `u`      |
| `t`               | often `h`, `e`, `o`    |
| `.`               | often space or newline |

That is the whole idea of this program.

> **Important limitation (read this early):**  
> This bigram model only looks at the *last* character when predicting. It does **not** use longer context like “the previous 8 letters.” Later models (like GPT) do. We still use a short window of characters during training for technical reasons — explained below.

---

## 2. The big picture

Here is the full journey of the program:

```text
1. Read a big text file (Tiny Shakespeare)
2. Turn characters into integers (tokenization)
3. Split into training data and validation data
4. Repeatedly:
      - grab a random batch of examples
      - ask the model to predict the next character
      - measure how wrong it is (loss)
      - nudge the model’s numbers to be a little less wrong
5. Generate new text by sampling characters one by one
```

Or as a flowchart:

```mermaid
flowchart TD
    A[Raw text file] --> B[Encode chars to integers]
    B --> C[Train / validation split]
    C --> D[Sample batches of x and y]
    D --> E[Bigram model predicts next char]
    E --> F[Compute loss]
    F --> G[Update model parameters]
    G --> D
    E --> H[Generate new text]
```

---

## 3. Tools we use (very short intro)

Near the top of the file:

```python
import torch
import torch.nn as nn
from torch.nn import functional as F
```

| Name | What it is | Why we need it |
|------|------------|----------------|
| **PyTorch (`torch`)** | A library for math on arrays (tensors) and training neural networks | Stores data and runs learning |
| **`nn`** | Neural network building blocks | We inherit from `nn.Module` to define our model |
| **`F` (functional)** | Common math helpers | Softmax and cross-entropy loss |

### What is a tensor?

A **tensor** is basically a multi-dimensional array of numbers.

- A single number: scalar  
- A list of numbers: 1D tensor → shape `(N,)`  
- A table/grid: 2D tensor → shape `(rows, cols)`  
- A stack of tables: 3D tensor → shape `(batch, time, channels)`

In this project you will mostly see shapes like:

- `(B, T)` = batch of sequences  
- `(B, T, C)` = batch of sequences, each position having scores for every character

Where:

- **B** = batch size (how many examples at once)
- **T** = time / sequence length (how many characters in a window)
- **C** = channels / vocabulary size (how many possible characters)

---

## 4. Hyperparameters: the knobs we set before training

```python
batch_size = 32
block_size = 8
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
```

Think of these as recipe settings:

| Setting | Meaning in plain English |
|---------|--------------------------|
| `batch_size = 32` | Learn from 32 random snippets at once |
| `block_size = 8` | Each snippet is 8 characters long |
| `max_iters = 3000` | Repeat the training step 3000 times |
| `eval_interval = 300` | Every 300 steps, print how well we are doing |
| `learning_rate = 1e-2` | How big each update nudge is (`0.01`) |
| `device` | Use GPU if available, otherwise CPU |
| `eval_iters = 200` | When estimating loss, average over 200 batches |

```python
torch.manual_seed(1337)
```

This makes random numbers **reproducible**. Same seed → same random choices → easier debugging and comparison.

---

## 5. Loading the dataset

```python
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
```

We load Tiny Shakespeare into one giant Python string called `text`.

Tiny example of what that string looks like:

```text
First Citizen:
Before we proceed any further, hear me speak.
```

The real file has about **1.1 million characters**.

---

## 6. Vocabulary and tokenization

Computers do not understand letters directly. They understand numbers. So we build a dictionary.

### Step A — find every unique character

```python
chars = sorted(list(set(text)))
vocab_size = len(chars)
```

- `set(text)` removes duplicates  
- `sorted(...)` puts them in a stable order  
- `vocab_size` is how many distinct characters exist (for Tiny Shakespeare, about **65**)

Example toy vocabulary:

```text
chars = [' ', '!', 'a', 'b', 'c', 'e', 'h', 'l', 'o']
vocab_size = 9
```

### Step B — map characters ↔ integers

```python
stoi = { ch:i for i,ch in enumerate(chars) }  # string to integer
itos = { i:ch for i,ch in enumerate(chars) }  # integer to string
```

Using the toy example:

```text
stoi['h'] = 6
itos[6] = 'h'
```

### Step C — encode and decode helpers

```python
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])
```

Example:

```text
encode("hello")  ->  [6, 5, 7, 7, 8]
decode([6, 5, 7, 7, 8])  ->  "hello"
```

This process — turning text into token IDs — is called **tokenization**.  
Here, one token = one character. (ChatGPT-style models usually use subword tokens, which are chunks bigger than letters but smaller than words.)

---

## 7. Train / validation split

```python
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]
```

We convert the whole book into one long list of integers, then split:

- **90% training data** — used to teach the model  
- **10% validation data** — used to check if the model generalizes

Why split?

If you only look at training loss, the model might memorize quirks of the training text and look “great,” while failing on unseen text. Validation loss is our honesty check.

```text
[========== train 90% ==========|== val 10% ==]
```

---

## 8. Making training examples with `get_batch`

This function is the heart of the data pipeline.

```python
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y
```

### Goal

Create pairs:

- **`x`**: what the model sees (input)
- **`y`**: what the model should predict (target / next characters)

### Tiny walkthrough

Suppose:

```text
data = [18, 47, 56, 57, 58, 1, 15, 47, 58]
block_size = 8
```

If a random start index is `i = 0`:

```text
x = data[0:8] = [18, 47, 56, 57, 58, 1, 15, 47]
y = data[1:9] = [47, 56, 57, 58, 1, 15, 47, 58]
```

So the supervision looks like:

| Position | Input so far (conceptually) | Target next ID |
|----------|-----------------------------|----------------|
| 0 | `18` | `47` |
| 1 | `18,47` | `56` |
| 2 | `18,47,56` | `57` |
| ... | ... | ... |

In matrix form for one sequence:

```text
x:  18  47  56  57  58   1  15  47
y:  47  56  57  58   1  15  47  58
     ^   ^   ^   ^   ^   ^   ^   ^
     each y[t] is "what should come after x[t]"
```

### Why random starting positions?

```python
ix = torch.randint(len(data) - block_size, (batch_size,))
```

We sample many random windows from the long text so training sees diverse snippets, not only the beginning of the book.

### Why `torch.stack`?

Each window is a 1D tensor of length 8.  
Stacking 32 of them gives shape `(32, 8)` = `(batch_size, block_size)`.

### Why `.to(device)`?

Move tensors to GPU/CPU so model and data live on the same device.

### Going deeper: why `block_size` if this is a bigram model?

For a pure bigram model, prediction at position `t` depends only on token `x[t]`, not on earlier tokens.  
So why feed 8 tokens?

Because:

1. it lets us compute **many prediction examples in parallel** inside one sequence
2. this batching style matches the training setup used later for transformers
3. it keeps the code structure ready for richer models that *do* use longer context

---

## 9. Measuring average loss with `estimate_loss`

```python
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
```

### What problem does this solve?

A single batch loss is noisy (one random batch might be unusually easy or hard).  
So we average loss over many batches (`eval_iters = 200`) for a more stable estimate.

### Important details

- `@torch.no_grad()`  
  Means: “don’t track gradients.” We are only measuring, not learning. This saves memory and time.

- `model.eval()` / `model.train()`  
  Switches evaluation/training modes. Not critical for this tiny model, but good practice (some layers behave differently in each mode).

---

## 10. The model itself: `BigramLanguageModel`

```python
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
```

### The one learned object: a lookup table

`nn.Embedding(vocab_size, vocab_size)` is a table with:

- **65 rows** (one per character in vocabulary)
- **65 columns** (one score per possible next character)

You can picture it like this:

```text
           next:  a    b    c   ...  z
current a      [ 0.2, -1.1, 0.4, ..., 0.1]
current b      [-0.3,  0.8, 0.0, ..., 1.2]
current c      [ ...                 ...]
...
```

If the current character is `q`, we look up the `q` row and read scores for every possible next character. Ideally, the score for `u` becomes very high.

That is literally the bigram model:

> “Given character A, here are my beliefs about character B.”

### Going deeper: why embeddings?

An embedding layer is a differentiable dictionary:  
input integer ID → output vector of learned numbers.  
During training, those numbers are updated to reduce prediction error.

---

## 11. The forward pass: predict and compute loss

```python
def forward(self, idx, targets=None):
    logits = self.token_embedding_table(idx)  # (B, T, C)

    if targets is None:
        loss = None
    else:
        B, T, C = logits.shape
        logits = logits.view(B*T, C)
        targets = targets.view(B*T)
        loss = F.cross_entropy(logits, targets)

    return logits, loss
```

### What are logits?

**Logits** are raw scores (not yet probabilities).

Example for one position, vocabulary size 4:

```text
logits = [2.0, 0.5, -1.0, 0.1]
```

Higher score ⇒ model thinks that character is more likely.

Shape:

```text
idx:     (B, T)      integers
logits:  (B, T, C)   scores for each next-character option
```

For our defaults: `(32, 8, 65)`.

### Why reshape before loss?

`F.cross_entropy` expects:

- predictions shaped `(number_of_cases, number_of_classes)`
- targets shaped `(number_of_cases,)`

So we flatten:

```text
(B, T, C) -> (B*T, C)
(B, T)    -> (B*T,)
```

Example:

```text
32 sequences * 8 positions = 256 separate next-character predictions in one batch
```

### What is cross-entropy loss?

Loss answers: **“How surprised should we be by the correct next character?”**

- If the model puts high probability on the correct character → loss is small  
- If it puts low probability on the correct character → loss is large  

Training = repeatedly reduce this surprise.

Intuition with one example:

```text
True next character: "e"
Model probabilities: a:0.05  e:0.70  i:0.10  ...
Loss: fairly small (it mostly got it)

True next character: "e"
Model probabilities: a:0.40  e:0.05  i:0.20  ...
Loss: large (it missed)
```

---

## 12. Generating text with `generate`

```python
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        logits, loss = self(idx)
        logits = logits[:, -1, :]          # only last position
        probs = F.softmax(logits, dim=-1) # scores -> probabilities
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
```

This is an autoregressive loop: predict one token, append it, repeat.

### Step by step

Start with a context, often just a newline token:

```text
idx = [0]
```

1. Run the model on current sequence  
2. Keep only the prediction for the **last** character  
3. Convert logits → probabilities with **softmax**  
4. **Sample** one character from that probability distribution  
5. Append it to the sequence  
6. Repeat

Example of one sampling step:

```text
Current last char: "t"
Predicted probs:   h:0.35  e:0.25  o:0.15  ... 
Sampled next:      "h"
New sequence ends with: "...th"
```

### Softmax in one sentence

Softmax turns any list of scores into positive numbers that sum to 1 (a probability distribution).

### Why sample instead of always picking the top character?

If we always pick the highest-probability character (greedy decoding), text becomes dull and repetitive.  
Sampling adds variety — sometimes choosing less common but still plausible next characters.

### Going deeper: bigram generation ignores long history

Even if `idx` grows to hundreds of characters, this model’s prediction still depends only on the **most recent** character (via the embedding lookup of that token).  
The earlier characters are carried along in the tensor, but they do not influence the bigram prediction.

---

## 13. Training loop: how learning actually happens

```python
model = BigramLanguageModel(vocab_size)
m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

### The learning cycle (one iteration)

```text
1. Get a batch (xb, yb)
2. Forward pass: model makes predictions and computes loss
3. zero_grad: clear old gradients
4. backward: compute how each parameter affected the loss
5. step: update parameters a little to reduce loss
```

Analogy:

- **loss** = “how wrong am I?”  
- **backward** = “which knobs should I turn, and in which direction?”  
- **optimizer.step** = “turn those knobs a small amount”

### What is AdamW?

An optimizer is the update rule.  
AdamW is a popular, robust default. You can think of it as a smarter version of “nudge parameters downhill on the loss landscape.”

### What should you see while training?

Printed lines like:

```text
step 0: train loss 4.xxxx, val loss 4.xxxx
step 300: train loss 2.xxxx, val loss 2.xxxx
...
```

At the beginning, with ~65 characters, random guessing has loss near:

\[
\ln(65) \approx 4.17
\]

So starting near ~4.1 is expected. As the model learns common letter transitions (`q→u`, `t→h`, spaces after periods, etc.), loss falls.

---

## 14. Final generation

```python
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
```

- Start from token `0` (often newline, depending on vocabulary order)
- Ask for 500 new tokens
- Convert IDs back to text with `decode`
- Print the result

The output will look vaguely Shakespearean in places, but also messy. That is expected: a bigram model is too weak to keep grammar, plot, or long-range style.

Example of the *kind* of quality to expect (illustrative, not exact):

```text
IORGLOUCETER:
Whee thave thearthend me the the
fere and of tof my,
...
```

You may notice local patterns (“th”, “the”, line breaks) but weak global coherence.

---

## 15. End-to-end mini example (all ideas together)

Suppose a toy corpus:

```text
text = "haha"
```

Vocabulary:

```text
chars = ['a', 'h']
stoi = {'a':0, 'h':1}
```

Encoded data:

```text
[1, 0, 1, 0]   # h a h a
```

One training window (`block_size = 3`) starting at index 0:

```text
x = [1, 0, 1]   # h a h
y = [0, 1, 0]   # a h a
```

The model learns roughly:

```text
h -> often a
a -> often h
```

After training, generation might oscillate:

```text
h a h a h a ...
```

That is a bigram language model in miniature.

---

## 16. Common shapes cheat sheet

Keep this nearby while reading the code:

| Variable | Typical shape | Meaning |
|----------|---------------|---------|
| `xb` / `idx` | `(B, T)` | batch of token IDs |
| `yb` / `targets` | `(B, T)` | correct next token at each position |
| `logits` (before flatten) | `(B, T, C)` | score for every vocab item |
| `logits` (for loss) | `(B*T, C)` | flattened predictions |
| `probs` in generate | `(B, C)` | next-token probabilities for last step |

With defaults:

```text
B = 32, T = 8, C = vocab_size ≈ 65
```

---

## 17. What this model can and cannot do

### It can

- learn frequent character-to-character transitions
- generate text that has local Shakespeare-ish texture
- teach the full train → evaluate → generate loop used by larger models

### It cannot

- use long context (names, topics, sentence plans)
- reliably produce correct English grammar
- remember what it said 20 characters ago in a meaningful way

That is why the next steps in a “GPT from zero” journey upgrade this from a lookup table to attention-based transformers.

---

## 18. How to run it

From the project setup you already have:

1. Make sure `input.txt` is available where the script expects it.
2. Run the script (for example):

```bash
uv run python src/bigram.py
```

or, depending on your environment:

```bash
python src/bigram.py
```

You should see loss prints every 300 steps, then a block of generated text.

---

## 19. Suggested experiments (great for learning)

Try changing one thing at a time:

1. **`max_iters`**  
   Train longer/shorter. Does loss keep improving?

2. **`learning_rate`**  
   Try `1e-3` or `1e-1`. Too large can make training unstable.

3. **`batch_size`**  
   Larger batches = stabler gradients, more memory.

4. **Generation length**  
   Change `max_new_tokens=500` to `100` or `1000`.

5. **Greedy decoding challenge**  
   Replace sampling with `torch.argmax` and compare output quality/diversity.

6. **Inspect the embedding table**  
   After training, look at the row for `q` and check whether `u` has a high score.

---

## 20. Glossary

| Term | Simple meaning |
|------|----------------|
| **Token** | A unit of text (here: one character) |
| **Vocabulary** | The set of all tokens the model knows |
| **Batch** | A group of examples processed together |
| **Context / block** | A short window of tokens |
| **Logits** | Raw prediction scores |
| **Softmax** | Convert scores into probabilities |
| **Loss** | A number measuring prediction error |
| **Gradient** | Signal for how to change parameters to reduce loss |
| **Optimizer** | Algorithm that applies those parameter updates |
| **Autoregressive** | Generate by predicting one next token at a time |
| **Bigram** | Model based on pairs: current token → next token |
| **Train / validation split** | Data for learning vs data for honest evaluation |

---

## 21. Map back to `src/bigram.py`

| Section in this tutorial | Lines / part of code |
|--------------------------|----------------------|
| Hyperparameters | top constants |
| Load text | `open('input.txt')` |
| Tokenizer | `stoi`, `itos`, `encode`, `decode` |
| Split data | `train_data`, `val_data` |
| Batching | `get_batch` |
| Evaluation | `estimate_loss` |
| Model definition | `BigramLanguageModel` |
| Training | `for iter in range(max_iters)` |
| Generation | final `generate(...)` + `decode(...)` |

---

## Final takeaway

`bigram.py` is a complete miniature language-modeling pipeline:

1. text → numbers  
2. numbers → training batches  
3. embedding table learns “what usually follows what”  
4. loss + optimizer improve those guesses  
5. sampling turns guesses into generated text  

It is intentionally simple. That simplicity is the point: once this loop feels natural, you are ready to replace the tiny lookup table with the richer machinery behind GPT-style models.
