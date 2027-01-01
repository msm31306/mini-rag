# mini-rag, explained

Plain-language notes on how this works and why, plus questions an interviewer
might ask about it.

## RAG in one paragraph

A language model only knows what was in its training data, and it will
confidently make things up when it doesn't know. Retrieval-augmented generation
(RAG) fixes part of that: before the model answers, search a trusted set of
documents for passages related to the question, paste those passages into the
prompt, and tell the model to answer only from them and to say which passage
each claim came from. Then every claim can carry a link a person can check.

## The pieces

**Chunking.** The docs are split into pieces small enough to fit several in a
prompt. Splitting by the docs' own structure (one piece per section or per
function entry) keeps each piece about one thing, which makes search results
and citations precise. A fixed-size split (every 500 characters) would cut
functions in half.

**Embeddings.** An embedding model (here bge-small, 33M parameters) turns text
into a list of 384 numbers so that texts with similar meaning end up close
together. "How do I strip a leading substring?" lands near the
`str.removeprefix` entry even though they share few words.

**Vector search (HNSW).** Comparing the question against all 14,015 chunks is
fine at this size, but does not scale. HNSW is a graph index that finds the
nearest vectors by hopping between neighbours, checking only a small part of
the data. It is approximate, so the eval also runs exact search: same scores
here, so the index lost nothing.

**BM25.** Classic keyword search: a chunk scores high when it contains the
question's rare words many times. It is good at exact names
(`asyncio.TaskGroup`) and bad at paraphrases.

**Reciprocal rank fusion (RRF).** A way to merge two ranked lists without
comparing their scores (which are on different scales): each result gets
`1 / (60 + rank)` from each list, summed. Something ranked well by both lists
wins.

**The prompt.** System prompt (rules plus one worked example), then the 5
numbered excerpts, then the question, then a one-line reminder of the rules.
The shared part goes first so the LLM server can reuse its computation across
requests (prefix caching).

**Forgetting.** Deleting a page from a RAG app means deleting it in several
places: the vector, the text, the keyword index and every backup of them. Here
the vector and the text are one encrypted record in mini-vectordb, and deleting
it destroys its key, so old backups become unreadable too. The keyword index is
rebuilt without the page. The original docs archive and the LLM server's prefix
cache are separate copies and need their own cleanup.

**The similarity gate.** If none of the 5 sources is very similar to the
question (cosine below 0.72), the question is probably not about Python, so the
app says so without calling the model at all.

**Streaming (SSE).** The server sends the sources first, then each token as it
is generated, then a timing summary, over one HTTP response
(server-sent events). The page shows text as it arrives.

## How it was measured

- 100 questions, each with the docs section that answers it and a regex the
  right answer must match. 30 for tuning, 70 held out and run once at the end,
  so the reported numbers are not tuned to the test.
- **recall@5**: share of questions where the right section is in the top 5.
- **MRR@10**: average of 1/rank of the right section (1 if first, 0.5 if
  second, 0 if not in the top 10).
- **citation precision**: share of `[n]` markers that point at a right section.
- **time to first token (TTFT)**: how long the user waits before text appears.

## Interview questions

**Why not just use a bigger model?** Accuracy was about the same with and
without retrieval for the 1.5B model, so on this question set RAG did not
buy accuracy; I did not test a bigger model, so I can't say whether it would
have. What RAG adds is a link behind each claim, and a cheap place (the
similarity check) to say "not in the docs". For documents the model never saw,
such as internal docs, the choice is between retrieval and fine-tuning, and
retrieval is the one that stays current when the docs change.

**Why hybrid search if vector search won?** It was decided on the tuning set
before the final run. On held-out data vector search was 2 questions better out
of 63, too small to act on. Switching after seeing test results would make
the test set part of tuning; the fix is more questions, then decide.

**How do you know the eval isn't biased?** It partly is: I wrote the questions
with AI help while reading the docs. Mitigations: the gold sections are checked
automatically, the regex must not match the question itself, word overlap
between each question and its gold section is measured (`eval/overlap.py`), and
the held-out split was not used for any choice.

**Why did the automatic score disagree with the hand check on 2 of 20 answers?** A regex
checks one fact, so a correct answer that phrases it differently fails, and a
wrong answer that mentions the right word passes. That is why 20 answers were
also checked by hand (`bench/results/hand_check_20.csv`).

**What does prefix caching do?** Every request starts with the same system
prompt. The LLM server keeps the attention keys and values it computed for
that prefix and reuses them, so it only has to process the new part of each
prompt. That lowers time to first token and frees compute for generating.
Here only about 250 tokens are shared, and the gain was 9 to 16% (single runs,
so partly noise). My first measurement said 2x because it re-sent identical
prompts to a server that had already cached them.

**Why does the 1.5B model refuse questions it has the answer for?** Small models
copy patterns. When the prompt showed an example refusal, the model refused
more often, including on answerable questions. Moving the "not in the docs"
decision to the similarity gate made that decision cheap and predictable, but
the gate's threshold did not transfer perfectly from the tuning set to the test
set.

**What would you do next?** A reranker (a small model that reads the question
and each candidate together) on the 30 candidates, since 6 of 17 failures were
retrieval misses. More eval questions, written by someone else, to tighten the
error bars. Then deployment and monitoring.
