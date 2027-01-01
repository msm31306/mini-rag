# mini-rag

Ask a question about the Python 3.13 docs and get a short answer that cites the
docs section it came from. The serving and search code is mine: the LLM server
is [mini-vllm](https://github.com/msm31306/mini-vllm), the vector database is
[mini-vectordb](https://github.com/msm31306/mini-vectordb), and the chunking,
keyword index, fusion, prompt and web page are in this repo. The models
(Qwen2.5 and bge-small) and PyTorch are not mine.

[![tests](https://github.com/msm31306/mini-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/msm31306/mini-rag/actions/workflows/tests.yml)

**What is in it:** hybrid search (BM25 keywords plus bge-small vectors in
mini-vectordb, merged with reciprocal rank fusion), a similarity gate that
refuses questions the docs don't cover before the model is called, answers
streamed from my own LLM server with clickable citations, and an evaluation on
70 held-out questions with retrieval, answer, gate and load numbers.

**What the evaluation found:** retrieval did not make Qwen2.5-1.5B more
accurate (46/63 correct with it, 45/63 without). What it added is citations,
45% of which point at the right docs section, and the gate, which turned away
4 of 7 off-topic questions. Of the 3 that got past it, the model refused 1 and
made up answers to 2. With retrieval it also refused 7 answerable questions
instead of 1.

![The UI answering a question](docs/img/demo.gif)

## How a question is answered

```
browser ──SSE── mini-rag :8200 ──HTTP── mini-vectordb :8100   (HNSW, cosine, 384-d)
                   │  ├─ embedder: bge-small-en-v1.5, in process
                   │  ├─ BM25 keyword index: own code, in process
                   │  └─ chunk text: stored encrypted in mini-vectordb, next to its vector
                   └──HTTP/SSE── mini-vllm :8000  (Qwen2.5-1.5B-Instruct)
```

1. Embed the question with bge-small (with the query prefix its model card asks for).
2. Take 30 candidates from vector search in mini-vectordb and 30 from BM25 over the same chunks.
3. Merge the two lists with reciprocal rank fusion (k=60), drop duplicate sections, keep 5.
4. If none of the 5 sources has a cosine similarity of at least 0.72 to the question (sources found only by BM25 count as no match), answer "The Python docs I searched don't cover this." without calling the model.
5. Otherwise send the 5 sources to the browser, build the prompt (system prompt, numbered excerpts, question), and stream the answer from mini-vllm.

The three services talk over HTTP. mini-rag is a client of the other two, not a fork of them.

### Forgetting a page

`POST /api/forget` deletes a page, a section or single chunks for good: text, vector, graph links and keyword index.

```bash
RAG_FORGET_TOKEN=choose-a-long-secret ./run.sh
curl -X POST localhost:8200/api/forget -H 'Authorization: Bearer choose-a-long-secret' \
  -H 'content-type: application/json' -d '{"url": "library/functools.html"}'
```

It is off until you set the token. The text used to live in a SQLite file, where
a deleted row stays readable in the file. Now it is stored in mini-vectordb with
its vector, under one key per chunk, and forgetting destroys that key. An old
backup of the index then no longer opens the chunk
([how that works](https://github.com/msm31306/mini-vectordb/blob/main/docs/DELETION.md)).
The ids are remembered in `data/forgotten.json`, so running `ingest.py` again on the same docs
does not bring the chunks back.

Tried on the full index (14,015 chunks, M3): forgetting `library/functools.html` removed its
27 chunks in 0.66 s, and no search mode returned the page after that. In a copy of the data folder
made before the delete, opened with the current keys, none of the 27 could be read and the other
13,988 could.

It does not reach everything:

- The model can still answer about the page, from other pages and its own training. In that test it
  answered all 3 questions about `functools` without citing the page, and one answer was wrong.
- The docs archive you downloaded still contains the page. Delete it there too.
- mini-vllm's prefix cache can hold parts of old prompts until it is restarted.
- The keys are in `data/vectordb-keys`. A copy of that folder from before the
  delete still opens the chunk, so leave it out of backups. If you lose it, run `ingest.py` again.

### Ingestion

The official Python 3.13.18 HTML docs archive, split by document structure:
one chunk per section or API entry (`<dt id=...>`), with the heading path
prepended (`functools > lru_cache`). Long entries are split at paragraph
boundaries (code blocks only at line boundaries) to stay at or under 350 Qwen
tokens and 512 bge tokens. Areas indexed: tutorial, library (including the new
`builtins/` folder), reference, howto, faq, glossary. Not indexed: c-api,
whatsnew, extending, distributing.

| | |
|---|---|
| chunks | 14,015 (library 12,163, howto 729, reference 473, tutorial 258, faq 232, glossary 160) |
| size, Qwen tokens | p50 90, p95 339 |
| time on the M3 | chunking 45 s, embedding 165 s (MPS), indexing 5 s |

Re-running `ingest.py` drops and recreates the collection, so a chunker change cannot leave stale vectors behind.

## Results

All numbers are from a MacBook Air M3 (24 GB, fanless), with the embedder, the
LLM, the vector DB and the load generator on the same machine. Every number
below maps to a file in `bench/results/` (see [Where each number comes from](#where-each-number-comes-from)).

### The eval set

100 questions in `eval/questions.jsonl`: 35 API lookups, 30 concept questions,
25 how-to questions and 10 off-topic questions (pandas, Django and so on). Each
has the docs section(s) that answer it and a short regex the correct answer
must match. 30 questions were used for every tuning choice; the 70 held-out
questions were run once at the end.

How the questions were made matters: I drafted them with AI help while reading
the docs, so some may echo the docs' wording, which helps keyword search.
`eval/overlap.py` measures that, and the answer is: a lot. For the median
question, every content word also appears in its gold section, and 67% of
questions share at least 80% of their words with it. That favors keyword
search, which still came last, but it means these numbers are probably better
than on questions from real users who don't know the docs' vocabulary. A lint step checks that
every gold section exists and that the regex does not already match the
question.

The questions were written before any tuning, but this repo was created after
the work, so its history can't show that. Later fixes changed gold links (after
the `builtins/` move below), not questions, except one (q067) that was
reworded because its regex matched the question text.

### Retrieval (63 held-out in-scope questions)

| method | recall@5 | MRR@10 |
|---|---|---|
| BM25 (keywords) | 0.73 | 0.545 |
| vector (HNSW) | **0.87** | **0.729** |
| vector, exact search | 0.87 | 0.729 |
| hybrid (RRF of both) | 0.84 | 0.690 |

![recall@5 by question type](bench/results/retrieval.png)

- Exact search gives the same numbers as HNSW, so the index loses nothing here; every miss is the embedding's.
- Hybrid was picked on the 30 tuning questions (recall@5 there: hybrid 1.00, vector 0.96, BM25 0.85) and stays the default. On held-out data plain vector search found the right section for 2 more questions out of 63, too small a gap to act on.
- The query prefix bge recommends changed one question: vector recall@5 is 0.87 with it and 0.86 without. For hybrid it made no difference (0.84 both ways).
- Retrieval takes about 8 ms at the median and 9 ms at p95 for hybrid (BM25 alone is under 1 ms), measured inside mini-rag. Next to a 1.3 s time to first token it doesn't matter.

### Answers (70 held-out questions: 63 in scope, 7 off-topic)

| | correct (of 63) | citation precision | cited the right section when it was retrieved | off-topic refused (of 7) | in-scope refused (of 63) | cut off at 512 tokens |
|---|---|---|---|---|---|---|
| 1.5B, no retrieval | 45 | 0 (never cites) | n/a | 0 | 1 | 1 |
| 1.5B + RAG | 46 | 0.45 | 35 of 53 | 5 | 7 | 0 |
| 0.5B + RAG | 46 | 0.42 | 31 of 53 | 4 | 1 | 4 |

![answers chart](bench/results/answers.png)

"Correct" means the answer matches the question's regex. Some regexes are
loose (for example `set|sort|fromkeys`, matched anywhere and case-insensitive),
so the score is lenient for every config alike. I checked a random sample of
20 1.5B + RAG answers by hand ([`hand_check_20.csv`](bench/results/hand_check_20.csv)):
the automatic score agreed with me on 18. It missed one correct answer (q050,
the regex wanted a different phrasing) and passed one arguable answer (q026,
which describes its sources instead of answering).

What the 1.5B + RAG failures are made of (17 questions):
- 6: the right section was not in the top 5.
- 6: the regex was wrong or too strict, or the answer was wrong with the right sources.
- 3: the model refused even though the right section was in front of it.
- 2: the model answered with only citation markers and no sentence.

Compared to no retrieval, RAG fixed 12 questions and broke 11, which is why the
totals barely move. The gain is in the other columns: citations a reader can
click and check, and the gate's refusals on off-topic questions.

The 0.72 similarity gate was calibrated on the tuning questions, where it
refused 3 of 3 off-topic questions and 1 in-scope question. On held-out data
it let 3 of 7 off-topic questions through (similarity 0.727, 0.740 and 0.770)
and blocked one in-scope question (0.704). The 0.5B model handled the ones that
got through worse: it mostly pasted the excerpts back instead of answering, and
for one (q092, a PostgreSQL question) it cited a docs page that does not exist,
`library/postgresql.html`. The gap between "in the docs" and "not in the
docs" is narrow for bge-small, so a single threshold is a blunt tool.

Time to first token at one user: 1.28 s median with RAG, measured through
mini-rag (embedding, search, then the model reads the 5 excerpts). Without RAG
it is 61 ms, but that run talked to mini-vllm directly, so the two are not
measured the same way.

### Under load: mini-vllm prefix caching on vs off

Closed loop: each user asks 4 held-out questions back to back, 1.5B model,
fp16 on MPS (fp16, bf16 and fp32 all matched Hugging Face's output, so I kept
the fastest), 2 GB KV cache. Every run starts a fresh mini-vllm, and on/off runs
alternate so throttling on the fanless M3 hits both (`bench/load_matrix.sh`).
TTFT is time to first token.

| users | tokens/s on / off | TTFT p50 on / off | TTFT p95 on / off |
|---|---|---|---|
| 1 | 13.0 / 13.1 | 1.29 / 1.50 s | 2.53 / 1.63 s |
| 4 | 24.5 / 21.2 | 1.61 / 1.95 s | 5.00 / 5.80 s |
| 8 | 26.7 / 23.2 | 1.65 / 1.92 s | 10.5 / 12.5 s |
| 16 | 25.8 / 23.6 | 2.88 / 3.46 s | 20.8 / 21.3 s |

![load chart](bench/results/load.png)

Only the system prompt (about 250 tokens) is shared between requests; the 5
excerpts and the question differ every time. So prefix caching saves a small
part of each prompt, and the measured gain is small too: 9 to 16% more
tokens/s and a 0.3 to 0.6 s lower median TTFT from 4 users up. Each cell is a
single run of 4 to 63 requests, so differences this size may be noise. Throughput stops
growing after about 8 users on this machine.

## Things I found

- **Python 3.13.18 moved the built-in functions and types pages** from
  `library/` to a new `builtins/` folder. My first ingest silently dropped
  them, and the eval lint flagged 26 problems, from that move and from anchor
  aliases (a section can have several ids; a gold link has to resolve whichever
  one the question uses).
- **A small model ignores rules but copies examples.** The first prompt (rules
  only) got citations in 2 of 30 tuning answers. One worked example with
  citations fixed that. A second example showing a refusal made the model
  refuse answerable questions, so it was removed and the refusal moved to the
  similarity gate in front of the model.
- **My first load test was wrong, and flattering.** It reused one mini-vllm
  for all concurrency levels and every level started again at question 1, so
  the prefix cache already held whole prompts from the previous level. That
  run showed prefix caching doubling throughput at 16 users (46 vs 22
  tokens/s), and median time to first token falling from 1.22 s at 1 user to
  0.60 s at 8 users, which more load should never do. A repeat at 8 users gave
  25.3 tokens/s instead of 42.1. With a fresh server per run the gain is 9 to
  16%. The old numbers are kept in
  `bench/results/load_v1_repeated_questions.csv`.
- **Hybrid search did not beat vector search** on this data. The Python docs
  are full of exact names, which is the usual argument for BM25, but bge-small
  handles `functools.lru_cache` style names well enough (25 of 25 API lookups
  in the top 5).
- **RAG did not make the 1.5B model more accurate.** It already knows most
  of the standard library. Retrieval fixed 12 answers and broke 11. What it
  added is citations (45% pointing at the right section) and the similarity
  check, which turned away 4 of the 5 off-topic questions that were refused.
- **Qwen2.5 needed 3 changes in mini-vllm** (q/k/v bias, a set of stop tokens,
  a max context setting). With greedy decoding its output matches Hugging
  Face token for token for 0.5B and 1.5B in fp32, fp16 and bf16 on 5 test
  prompts.

## The web page

One HTML file, one CSS file, one small JS file, no framework or build step.
The look follows the classic docs.python.org pages. Under each answer the
numbered sources show where each one ranked in vector and keyword search, and
the exact text the model was given. `/` focuses the box, Enter asks, Esc
stops. Stopping closes the stream, and mini-vllm drops the request: after a
client hung up 3 s in, its `/stats` showed 30 tokens generated, then no running
requests and no KV blocks in use.

| empty | answer | 375 px |
|---|---|---|
| ![](docs/img/empty.png) | ![](docs/img/answer.png) | ![](docs/img/mobile.png) |

## Run it

Needs Python 3.11+, about 6 GB of disk for the docs, models and index, and
[mini-vllm](https://github.com/msm31306/mini-vllm) (commit 9362710 or later, which
added Qwen2 support) and
[mini-vectordb](https://github.com/msm31306/mini-vectordb) cloned next to this
repo as `../mini-vllm` and `../mini-vectordb`, each with its own `.venv` (see
their READMEs). Other locations: set `MINI_VLLM` and `MINI_VECTORDB`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# the docs archive. This URL serves the newest 3.13.x; the results above used
# 3.13.18 (its sha256 is in bench/results/ingest.json)
mkdir -p data && curl -Lo data/python-3.13-docs-html.zip \
  https://docs.python.org/3.13/archives/python-3.13-docs-html.zip

# start mini-vectordb, then build the index (about 4 minutes on an M3)
(cd ../mini-vectordb && MVDB_DATA=$PWD/../mini-rag/data/vectordb .venv/bin/uvicorn minivectordb.server:app --port 8100) &
HF_HOME=.cache/hf .venv/bin/python ingest.py --docs data/python-3.13-docs-html.zip
kill %1

# upgrading from a version that had data/chunks.sqlite: run the two ingest steps above again

# start all three services, then open http://127.0.0.1:8200
./run.sh
```

Eval (with `./run.sh` running):

```bash
.venv/bin/python -m eval.lint                         # gold sections exist, regexes are sane
.venv/bin/python -m eval.overlap                      # question vs gold wording
.venv/bin/python -m eval.calibrate                    # similarity threshold, tuning split only
.venv/bin/python -m eval.retrieval --split test
.venv/bin/python -m eval.answers --config rag_1.5b --split test
.venv/bin/python -m eval.answers --config norag_1.5b --split test --no-rag
.venv/bin/python -m eval.check_links                  # needs internet
.venv/bin/pip install -r bench/requirements.txt && .venv/bin/python bench/plot.py
```

The load test needs mini-vectordb and mini-rag running but not mini-vllm,
because it restarts mini-vllm for every run:

```bash
bench/load_matrix.sh
```

Tests (no network, no model downloads): `.venv/bin/pytest -q`.

Settings are environment variables with the `RAG_` prefix (see `rag/config.py`),
for example `RAG_MIN_SIMILARITY=0` turns the gate off.

Source links go to `docs.python.org/3.13/`, which always serves the newest
3.13.x, not the 3.13.18 that was indexed. Anchors rarely change within a minor
version; `eval.check_links` catches it when they do.

## Where each number comes from

| claim | file |
|---|---|
| retrieval table and chart | `bench/results/retrieval_test.csv` |
| answers table and chart | `bench/results/answers_{norag_1.5b,rag_1.5b,rag_0.5b}_test.summary.json` and the matching `.jsonl` |
| load table and chart | `bench/results/load.csv` (labels `prefix_on`, `prefix_off`) |
| ingest numbers | `bench/results/ingest.json` |
| question/gold overlap | `bench/results/overlap.csv` |
| hand check of 20 answers | `bench/results/hand_check_20.csv` |
| every source link resolves on docs.python.org (11,993 links, 386 pages, 0 missing, checked 2026-12-06) | `python -m eval.check_links` |
| Qwen2 matches Hugging Face | mini-vllm `bench/results/qwen_check_*` |

## Not in this version

Multi-turn chat, a reranker, auth, deployment. The next project adds
deployment and observability.
