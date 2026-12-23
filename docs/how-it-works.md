# How it works

This guide explains each idea, where it lives in the code, and what an interviewer is likely to ask
about it. Read the code next to it. A good order is `blocks.py`, `scheduler.py`, `model.py`,
`engine.py`.

## The path of one request

1. `api.py` receives JSON, applies the chat template and turns the text into token ids.
2. `worker.py` passes the request to the engine thread through a queue.
3. `scheduler.py` decides, at every step, which tokens of which requests to compute.
4. `engine.py` packs those tokens into a rectangle and calls `model.py`.
5. `sampling.py` picks each request's next token.
6. `text.py` turns tokens into text, and `api.py` streams it to the client.

Steps 3 to 6 repeat until the request is finished.

## 1. The KV cache

A transformer predicts one token at a time. To predict the next one, attention compares the newest
token's *query* with the *keys* of all earlier tokens and mixes their *values*. Keys and values of
old tokens never change, because a token only looks backwards. So we compute them once and store
them.

Without a cache, generating token 500 means running all 500 tokens again. With it, we run one.

This splits the work into two phases:

- **Prefill** runs the whole prompt at once. It is limited by how fast the GPU can compute.
- **Decode** runs one token per request. It is usually limited by memory speed, because every step
  reads all the weights to produce a single token per request.

That is why batching matters. Decoding 32 requests together reads the weights once instead of 32
times.

**How big is it?** For Qwen3-0.6B, each token stores 2 (K and V) × 28 layers × 8 heads × 128 numbers
× 2 bytes = 114,688 bytes, or 112 KiB. A 2,000-token chat needs about 230 MB. The cache often
limits how many users fit, not the model.

## 2. Paging (`blocks.py`, `KVCache` in `model.py`)

The simple design reserves the maximum length for every request. If the limit is 4,096 tokens and a
request uses 200, about 95% of its memory is wasted.

Instead, the cache is cut into blocks of 16 tokens, and each request keeps a list of the blocks it
owns. This is how virtual memory works: the list is a page table. A request wastes at most 15 tokens
of space, and its blocks do not need to be next to each other. The idea comes from the
[PagedAttention paper](https://arxiv.org/abs/2309.06180) behind vLLM.

To find token `t`: block `table[t // 16]`, row `t % 16`.

**The cost.** PyTorch's attention needs keys in one continuous tensor, so `KVCache.update` copies
each request's blocks into one on every step. vLLM avoids the copy with kernels that read through
the block table.

**Block 0 is special.** Requests in a batch have different lengths, so short rows are padded.
Padding still produces keys and values, which must go somewhere harmless. They all go to block 0,
and the attention mask makes sure nobody uses it.

## 3. Prefix caching (`BlockManager.match`)

Many requests start the same way, for example with one long system prompt. Their first blocks hold
the same numbers, so they can share them.

Each full block gets a name: a hash of its tokens *and the name of the block before it*. The chain
matters. A cached value depends on all earlier tokens, so equal tokens after different beginnings
are not equal blocks.

Three details:

- **Reference counts.** A block returns to the free list only when no request uses it.
- **Free does not mean empty.** A free block keeps its contents until it is reused, so a later
  request can still find it. The least recently used block is reused first.
- **The last token is never matched.** It has to go through the model, since its output predicts the
  next token.

**A bug worth telling.** The first version looked up the cache when a request entered the batch.
With a burst of requests, all of them entered before the first had computed anything, so nothing was
shared. The fix was to admit a request only on the step that starts its prompt. See
`Scheduler._admit` and `test_burst_with_a_shared_prefix_computes_it_once`.

## 4. Continuous batching (`scheduler.py`)

Static batching runs a group of requests until the longest one ends. A request that needed 10 tokens
keeps its seat while another writes 500, and new arrivals wait outside.

Continuous batching decides again at every step. A finished request leaves at once and a waiting one
takes its place. The idea comes from the
[Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu).

The scheduler has a single rule. Each request knows how many of its tokens are in the cache
(`num_computed`), and the rest still have to run:

| Situation | Tokens left to run |
|---|---|
| New prompt | all of them |
| Prompt with a cached prefix | all after the prefix |
| Generating | one, the token just sampled |
| Restarted after preemption | the prompt plus everything it had generated |

So prefill, decode, cache hits and recovery all follow from one number.

## 5. Chunked prefill (`prefill_budget`)

A long prompt can take many times longer than one decode step. If it ran in one go, every stream
would freeze until it finished. So each step first gives every generating request its one token, then
spends at most 512 tokens on prompts.

It is a trade-off. A small budget keeps streams smooth but makes new requests wait longer for their
first token. A large one does the opposite.

## 6. Preemption (`Scheduler._reserve`)

Requests are admitted when their prompt fits, but nobody knows how long the answers will be. Memory
can run out halfway.

Then the newest request gives up its blocks and returns to the front of the queue. Its text so far
is kept. When it gets in again, its tokens are recomputed as if they were a prompt, and prefix
caching often makes that cheap.

**Why the newest?** The oldest request always moves forward, so something always finishes and the
system cannot get stuck. The newest has usually done the least work.

**Why not reserve the maximum in advance?** Most answers stop early, so most of that memory would
sit unused.

## 7. The model (`model.py`)

- **One mask rule.** A query at position `p` may see cache row `s` only if `s <= p`. That hides the
  future, the padding and leftovers from old requests, all with one comparison.
- **Grouped-query attention without copies.** Qwen3 has 16 query heads but 8 key/value heads, so
  each pair of query heads shares one. The usual code repeats K and V to match. Here, paired queries
  are placed as extra rows, so the cache is not duplicated. The result is the same.
- **Logits only where needed.** The final layer maps to 151,936 vocabulary entries. It runs only on
  the last token of each request, not on the whole prompt.

## 8. Sampling (`sampling.py`)

Divide the logits by the temperature, keep the `top_k` best, keep the smallest group that reaches
`top_p`, then draw one. Each request has its own random generator, so a seed gives the same draws
whatever else is in the batch.

## 9. Streaming text (`text.py`)

A Telugu letter or an emoji can span several tokens, so tokens cannot be decoded one at a time. The
detokenizer waits until a character is complete. It also holds back text that might be the start of
a stop string, so half of one is never shown.

**Another bug worth telling.** A test for client disconnects failed because no text arrived until
the request had finished. The model was producing bytes that never form a character, and the
detokenizer waited forever. A character is at most 4 bytes, so waiting now has a limit.

## Questions to practise

**Why is the first token slow and the rest fast?**
The first needs the whole prompt to be processed. After that, each step runs one token.

**What do TTFT and ITL mean?**
Time to first token, and inter-token latency: the gap between tokens. Larger batches raise total
throughput but usually raise ITL as well.

**Why run prefill and decode as two forward passes?**
In one rectangle, each one-token row would be padded to the length of the longest prompt chunk,
which is mostly wasted work. vLLM packs tokens into one flat list instead, which its custom kernels
allow.

**Greedy decoding is deterministic. Why can the GPU output change with batch size?**
In 16-bit, sums are rounded, and the order of operations depends on the batch shape. If two tokens
are nearly tied, the winner can flip, and the text differs from there on. `bench/agreement.py`
measures this, and also how often Transformers disagrees with itself.

**Where is the bottleneck?**
Measure before answering. The candidates are the cache copy, Python overhead between small GPU
operations, and waiting for the GPU to send back each token before planning the next step.

**What would you build next?**
Remove the cache copy, then plan the next step while the GPU is still working on the current one.

**Why not just use vLLM?**
For real use, do. Building this shows what vLLM is doing and why each part exists.

## Try it yourself

Changing code is the best way to be ready for questions:

1. Start the server with `--prefill-budget 64`, then with `4096`. Send a long prompt while another
   request streams.
2. In `Scheduler._reserve`, preempt the oldest request instead of the newest. Which test fails, and
   why?
3. In `BlockManager.key`, leave out `parent`. Which test catches it?
4. Add a `min_p` sampling option, with a test.
