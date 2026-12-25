# context-deduper

Remove near-duplicate chunks from retrieved context before you prompt. A
retriever often returns the same paragraph from three documents, plus a
sentence lifted out of a longer chunk; that is paid for in tokens on every
turn and it biases the model toward whatever got repeated.

This scores chunks by word-shingle overlap, keeps one of each near-duplicate
in the original order, and reports what it dropped and how many words that
saved.

Pure Python standard library. No dependencies, no embeddings, no API calls.

## How it works

Each chunk becomes a set of overlapping 5-word shingles, after lowercasing
and stripping punctuation. Two chunks are compared with one of two scores:

- **Jaccard** (`--mode jaccard`, default): shared shingles over the union.
  Size-sensitive, so it catches rewrites and near-identical paragraphs.
- **Containment** (`--mode containment`): shared shingles over the smaller
  chunk. Catches a short chunk copied out of a long one, which Jaccard
  misses because the sizes differ.

A chunk is dropped when it shares at least one shingle with an already-kept
chunk and its best score against one is at or above the threshold. `--keep
first` (default) keeps the earlier chunk; `--keep longest` keeps the longer one
and still returns the survivors in the original order. Chunks that are empty
after normalisation are dropped and counted separately.

A chunk with nothing in common with anything kept always survives, even at
`--threshold 0.0`: there is no score to compare, and dropping unrelated
context because the number was set to zero is not something this tool should
do quietly.

## Quickstart

```python
from context_deduper import dedupe

result = dedupe(chunks, threshold=0.8, mode="jaccard", keep="first")

prompt_context = "\n\n".join(result.kept)
print(result.report())
# {'chunks_in': 7, 'chunks_out': 5, 'dropped': 2, 'words_in': 152,
#  'words_out': 122, 'words_saved': 30, 'saved_fraction': 0.197, ...}
```

## Install

The package uses a `src/` layout, so `python -m context_deduper` only works once it is on the path. From the repository root:

```bash
pip install -e .
```

## Run it

```bash
python -m context_deduper demo
python -m context_deduper --threshold 0.6 demo
python -m context_deduper --mode containment demo
python -m context_deduper run chunks.json          # JSON list of strings
python -m context_deduper run chunks.json --json
```

Default run on the built-in synthetic chunks (an exact duplicate, a
one-word paraphrase, a copied line, an unrelated chunk, and an empty one):

```
chunks in: 7  out: 5  dropped: 2
words in: 152  out: 122  saved: 30 (19.7%)
mode: jaccard  threshold: 0.8  keep: first
  dropped chunk 1: near-duplicate of chunk 0 (score 1.00)
  dropped chunk 6: empty (score 1.00)
```

Lowering the threshold also removes the paraphrase (Jaccard 0.68):

```
chunks in: 7  out: 4  dropped: 3
words in: 152  out: 92  saved: 60 (39.5%)
  dropped chunk 2: near-duplicate of chunk 0 (score 0.68)
```

Switching to containment additionally removes the copied sentence.

## Choosing a threshold

Start at 0.8 for Jaccard: it drops exact duplicates and near-identical
paragraphs and leaves paraphrases alone. Drop to 0.6 if your retriever returns
the same content reworded, and check a sample of the drops before shipping it.
Containment at 0.8 is the setting for "a sentence from this document also
appears as its own chunk".

`pairwise_overlaps(chunks)` returns every pair with a non-zero score, sorted
highest first, which is the quickest way to see where your chunks actually sit
before picking a number.

## API

- `dedupe(chunks, threshold=0.8, mode="jaccard", keep="first", shingle_size=5)`
  -> `DedupeResult` with `kept`, `kept_indices`, `dropped`, `report()`
- `DroppedChunk` — `index`, `reason`, `score`, `matched_index`, `words` (the word count that `report()` sums, so a result built by hand still adds up)
- `shingles(text, size)`, `jaccard(a, b)`, `containment(a, b)`,
  `normalize(text)`, `word_count(text)`, `pairwise_overlaps(chunks)`

## Limits, honestly

- **Lexical, not semantic.** Two chunks that say the same thing in different
  words score low and both survive; a chunk that shares boilerplate wording
  ("as described in section 3, ...") scores higher than its meaning deserves.
  There are no embeddings here, by design.
- **Word shingles only.** No stemming, no stop-word removal and no sentence
  boundaries. Any script that separates words with spaces is handled: Hindi,
  Telugu, Arabic, Cyrillic and Latin chunks all tokenise and compare correctly,
  and a chunk is never dropped for being in the wrong script. Scripts written
  without spaces (Chinese, Japanese) still need their own tokeniser.
- **Greedy, order-dependent.** Each chunk is compared with the chunks already
  kept, so `keep="first"` results depend on retrieval order. It is not a
  clustering pass and there is no guarantee of a global optimum.
- **`words_saved` counts words, not tokens.** It is a proxy: tokenisers split
  words further, so real token savings are usually somewhat higher.
- **O(n²) comparisons** against kept chunks. Fine for the tens to low hundreds
  of chunks in a prompt; not built for thousands.
- The demo chunks are synthetic text about refunds and delivery, not real
  documents.

## Tests

```bash
pip install pytest
pytest -q
```

The tests are plain `unittest` classes, so `python -m unittest discover -s
tests` works without pytest.

## License

MIT. See [LICENSE](LICENSE).
