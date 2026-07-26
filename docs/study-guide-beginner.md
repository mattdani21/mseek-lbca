# LBCA Study Guide — Track 1: Foundations

*No math beyond arithmetic. Every section ends with a pointer into this repo
and something to try. The advanced track
([study-guide-advanced.md](study-guide-advanced.md)) covers the same ground
with the real equations; sections are numbered to match.*

---

## 1. From text to tokens

A language model never sees letters or words. Text is first chopped into
**tokens** — frequent character chunks ("the", "ing", " sec") — and each token
is looked up in a fixed **vocabulary** and replaced by its ID number. A 3B
model's vocabulary has ~128,000 entries; "The secret code" might become
`[791, 6367, 2082]`.

> **See it here:** the simplest possible tokenizer lives in
> `lbca/experiments.py` — `ByteTokenizer` maps every byte of text to its own
> ID (vocabulary of 256). The test suite uses it so a tiny model can read
> English without downloading anything.
>
> **Try it:** `python3 -c "from lbca.experiments import ByteTokenizer;
> print(ByteTokenizer()('hi!').input_ids)"`

## 2. Embeddings and the residual stream

Each token ID selects a learned vector of a few thousand numbers (its
**embedding**). From here on, the model only manipulates these vectors. They
flow upward through the network on a conveyor belt called the **residual
stream**: every layer reads the current vector, computes a small *correction*,
and adds it back. Nothing is overwritten — meaning accumulates.

## 3. Attention, the intuition

How does the vector for token 500 learn about token 12? **Attention.** Each
token asks a question (its **query**), and every *earlier* token offers a
label (its **key**) and some content (its **value**). The model compares the
query against all the keys, turns the match scores into percentages, and takes
a weighted average of the values. That average is what gets added to the
residual stream.

Two details matter for everything that follows:

- **Causal masking** — "no peeking ahead." A token may only attend to tokens
  at or before its own position. A model that breaks this rule is *invalid*:
  it would be predicting the next word while looking at it.
- **Multiple heads** — attention runs many times in parallel with different
  learned questions ("who is the subject?", "what was the last number?"),
  called **heads**.

> **See it here:** the textbook version is `reference_dense_attention` in
> `tests/test_phase1_lbca.py` — twelve lines, used as the ground truth that
> the fancy version is checked against.

## 4. The transformer block

One **block** = attention (mix information *between* positions) followed by an
MLP (process each position *individually*), each wrapped with normalization
and the add-back-to-the-stream trick from section 2. A 3B model stacks ~28–36
of these blocks. At the very top, the final vector is compared against every
vocabulary entry to score *what token comes next* — and next-token prediction
is the entire training objective.

## 5. Why generation needs a KV cache

Generation is one token at a time: predict, append, repeat. Without help, each
new token would force the model to re-read the whole text from scratch — like
re-reading an entire book to write each next word.

The fix: each layer **keeps notes**. The keys and values (section 3) computed
for past tokens never change, so they are stored in a **KV cache**. A new
token computes only its own query and reads the notes. This makes generation
fast — but the notes grow with every token, *in every layer*.

> **See it here:** this repo's cache is `LBCACache` in
> `lbca/lbca_attention.py`. Its docstring explains exactly what is kept.

## 6. Why long context is expensive

Do the arithmetic for Llama-3.2-3B (28 layers, 8 KV heads, 128 numbers per
head, 2 bytes per number):

| context | KV cache size |
|---|---|
| 4K tokens | 0.4 GiB |
| 32K tokens | 3.5 GiB |
| 128K tokens | **14.0 GiB** |

At 128K, the *notes alone* are 14 GiB — before the ~6.4 GiB of model weights.
A 16 GB laptop cannot do this. That's the problem this whole repo attacks.

> **See it here:** `analytic_kv_bytes` in `lbca/eval/efficiency.py` is the
> formula behind that table.
>
> **Try it:** `python3 -c "from lbca.eval.efficiency import analytic_kv_bytes;
> print(analytic_kv_bytes(131072, 1, 0, 0, 28, 8, 128, 2) / 2**30, 'GiB')"`

## 7. LBCA in one picture

LBCA's idea in one sentence: **keep the recent past exact, and remember the
distant past as learned summaries — one summary per block of `b` tokens.**

```
tokens:    [.....block 0.....][.....block 1.....][..block 2..][ recent window ]
                  ↓ summarize        ↓ summarize    (waiting)    kept verbatim
KV cache:  [ 1 summary entry ][ 1 summary entry ]            [ W exact entries ]
```

- A small learned **scorer** looks at each token and decides how much it
  should count in its block's summary (a weighted average of the block's
  keys and values). Important tokens — a name, a number — get more weight.
- The last `W` tokens (the **local window**) stay uncompressed, so recent
  detail is perfect.
- A token may never read *its own* block's summary — that summary contains
  tokens from its future. This is the causality rule from section 3, and it
  is the single most-tested property in the repo.

With block size 64, the 14 GiB table entry above shrinks to about **0.25
GiB** — roughly 57× smaller — and the book now fits on the laptop.

> **See it here:** the summarizer is `compress_kv` and the scorer is
> `Compressor`, both in `lbca/lbca_attention.py`. The "never your own block"
> rule is enforced by `visible_blocks` and tested in
> `tests/test_phase1_lbca.py::test_causality_exact_zero_gradient`.

## 8. Why it needs (re)training

The base model never saw summaries before — swap them in cold and quality
drops. The retrofit recovers it gently, changing almost nothing:

1. The scorer starts at *exactly* "plain average" (zero-initialized), so at
   step 0 a summary is just the block's mean — the least surprising choice.
2. A **gate** blends old and new behaviour: training starts fully dense
   (gate 0) and ramps to fully compressed (gate 1), so the model is eased in.
3. Only tiny **LoRA** adapters on the attention weights and the scorer itself
   are trained — over 99% of the model stays frozen.

> **See it here:** the grafting surgery is `lbca/graft.py` (it *reuses* the
> original weights, object-for-object); the gate and training loop are
> `lbca/schedule.py` and `lbca/train.py`.

## 9. Try it yourself

```bash
pip install -r requirements.txt

# the whole experiment pipeline on a tiny model, CPU, ~2 min
python scripts/run_experiments.py --smoke --out runs/smoke

# chat with a "book" while watching the cache stay small
python -c "print('The quick brown fox. ' * 400)" > /tmp/book.txt
python scripts/demo_chat.py --smoke --file /tmp/book.txt --compare-dense
```

Then open `lbca/config.py`, change `local_window`, and re-run — watch the
cache counter and the `analytic_entries` numbers move. When you want the real
equations, continue to the [advanced track](study-guide-advanced.md).
