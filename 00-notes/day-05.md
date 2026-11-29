# Day 5 Notes: KV cache size and Mixture of Experts

## 1. The KV-cache formula
bytes per token = 2 x layers x KV heads x head size x bytes per number
(2 = one K and one V. fp16 = 2 bytes.)
Cache for one user = bytes per token x number of tokens.

Worked examples:
- Llama-2-7B (no GQA): 2 x 32 x 32 x 128 x 2 = 524,288 B = 0.5 MB/token. 4k tokens = 2.1 GB per user.
- Llama-3-8B (GQA, 8 KV heads): 2 x 32 x 8 x 128 x 2 = 131,072 B = 128 KB/token. 4k tokens = 0.54 GB per user. 4x smaller than Llama-2-7B (32/8).
- Qwen2.5-0.5B: 12 KB/token (matches my Day 4 estimate).

## 2. Real model results (from config.json, fp16)

| Model | Layers | KV heads | Head size | KB/token | 4k context | 32k context | GQA saves |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | 24 | 2 | 64 | 12 | 0.05 GB | 0.40 GB | 7x |
| Qwen2.5-1.5B | 28 | 2 | 128 | 28 | 0.12 GB | 0.94 GB | 6x |
| Qwen2.5-7B | 28 | 4 | 128 | 56 | 0.23 GB | 1.88 GB | 7x |
| Mistral-7B | 32 | 8 | 128 | 128 | 0.54 GB | 4.29 GB | 4x |
| Mixtral-8x7B | 32 | 8 | 128 | 128 | 0.54 GB | 4.29 GB | 4x |

## 3. How many users fit on my T4? (14.5 GB VRAM, 1.5 GB working space, ideal memory-only numbers)

| Model, context | Cache per user | Free for cache | Max users | 1 user | Max users, total |
| --- | --- | --- | --- | --- | --- |
| Qwen 0.5B, 4k | 50 MB | 12.0 GB | 238 | 244 tok/s | 4,694 tok/s |
| Qwen 1.5B, 4k | 117 MB | 9.9 GB | 84 | 80 tok/s | 1,659 tok/s |
| Qwen 1.5B, 32k | 940 MB | 9.9 GB | 10 | 63 tok/s | 205 tok/s |

What I learned:
- Longer context means far fewer users: 84 users at 4k became 10 users at 32k.
- Total speed grows with users but much less than the user count: 84 users gave only about 21x total speed, and 10 users at 32k gave only about 3x.
- Per user, speed falls to about 20 tokens/s when the GPU is full. Reason: if the whole free VRAM is full of caches, each step reads about 12 GB, which takes about 50 ms at 256 GB/s. So 1 token every 50 ms per user.
- These are ideal memory-only numbers. Real numbers are lower because of overhead (Day 4).
- A 7B model in fp16 (14 GB) does NOT fit on one T4 with cache (14.5 - 14 - 1.5 = -1 GB). Fixes: quantize the weights (about 4 GB in 4-bit, Phase 3), or split across my 2 T4s (Phase 4).

## 4. Questions and answers

**Q1. Write the KV-cache formula and compute it for Llama-3-8B.**
bytes per token = 2 x layers x KV heads x head size x bytes per number.
Llama-3-8B: 2 x 32 x 8 x 128 x 2 = 131,072 bytes = 128 KB per token.
For a 4,096-token chat that is about 0.54 GB per user. For 32k tokens about 4.3 GB per user.

**Q2. Why do weights get cheaper per user as users increase, but the KV cache does not?**
The weights are the same for everyone. They are read from VRAM once per step and used for every user in the batch, so the cost per user is (weights / number of users) and shrinks as users grow. The KV cache is different: it holds each user's own conversation. Every step must read each user's own cache, and nobody else can share it. So cache memory and cache traffic grow in a straight line with users. That is why batching helps less and less once caches get big (Cell 2: 84 users gave only about 21x total speed).

**Q3. What is GQA and what does it buy you?**
GQA (grouped-query attention) lets many query heads share a small number of K/V heads instead of every head having its own. The KV cache shrinks by the ratio (query heads / KV heads): Mistral 4x, Qwen 7B 7x, Qwen 0.5B 7x. Quality loss is small. What I get: a much smaller cache, so more users or longer context fit in the same VRAM, and less cache data to read each step, so faster decoding.

**Q4. Total vs active parameters in an MoE. Why does the memory advantage shrink as the batch grows?**
In an MoE the feed-forward part is split into many experts (Mixtral: 8 per layer). A router picks the top 2 for each token. Total parameters = all experts together (Mixtral 46.7B, 93 GB in fp16). Active parameters = what one token actually uses (Mixtral 12.9B). So per token, MoE does the calculating work of a smaller model but must store the memory of a big model.
Advantage shrinks with batch: with 1 user only 2 of 8 experts are read (25.8 GB per step). With many users, different tokens choose different experts, so almost every expert is used by someone. My simulation: batch 1 touches 2 of 8, batch 8 touches 7.2, batch 16 touches 7.9, batch 32 touches 8. From batch 16 onward the weights read per step (about 93 GB) equal a dense 47B model.

## 5. MoE results

| Batch | Experts touched (of 8) | Weights read per step | Ideal time at 256 GB/s |
| --- | --- | --- | --- |
| 1 | 2.0 | 25.8 GB | 101 ms |
| 2 | 3.5 | 42.5 GB | 166 ms |
| 4 | 5.5 | 64.8 GB | 253 ms |
| 8 | 7.2 | 83.9 GB | 328 ms |
| 16 | 7.9 | 92.6 GB | 362 ms |
| 32 | 8.0 | 93.4 GB | 365 ms |

- Formula for experts touched with uniform routing: E x (1 - (1 - k/E)^B). For E=8, k=2, B=2: 8 x (1 - 0.75^2) = 3.5.
- Memory per token: batch 1 costs 25.8 GB per token, batch 32 costs 93.4/32 = about 2.9 GB per token. Batching still helps a lot, because the expert weights are shared among the tokens that chose them.
- MoE vs dense 47B: at batch 1, MoE reads 3.6x less (25.8 vs 93 GB). At batch 16 and above they read the same.
- Real routers are not uniform (some experts are more popular), so real numbers touch somewhat fewer experts than my simulation.
- Mixtral (93 GB) does not fit on one T4. That is why big MoE models spread experts over many GPUs (expert parallelism, Phase 4).

## 6. Important points to remember
1. Cache per user = 2 x layers x KV heads x head size x bytes x tokens. Memorize the pieces.
2. Weights are shared across users. The KV cache is not shared. Never confuse the two.
3. VRAM left for cache = total VRAM - weights - working space. Users that fit = that / (cache per user).
4. Context length multiplies cache size directly: 8x longer context = 8x bigger cache.
5. GQA cuts the cache by (query heads / KV heads). It is why modern models can serve long chats.
6. Weights and cache fight for the same VRAM. Quantizing weights frees room for cache and users.
7. With a full GPU, step time is about (VRAM contents) / memory speed. Per-user speed falls to about 20 tokens/s on a T4.
8. Ideal numbers ignore overhead. Real engines get lower numbers unless overhead is fixed (Day 4).
9. MoE: more memory stored (total), less calculating per token (active). Memory traffic only stays low at small batches.
10. Interview line: "Decode is memory-bound. The weights are shared, but the KV cache scales with users and context, so VRAM and memory bandwidth, not compute, decide how many users one GPU can serve."

## 7. One-line memory trick
Weights are the shared textbook. The KV cache is each student's personal notebook. A bigger class means more notebooks to carry, and long chats make each notebook heavier.