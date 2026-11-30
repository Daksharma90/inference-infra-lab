# Day 6 Notes: Serving basics (metrics, queueing, batching)

## 1. The words every inference engineer uses

| Word | Meaning | Feels like |
| --- | --- | --- |
| TTFT (time to first token) | Time from sending the request to the first token | "How long until it starts answering?" |
| ITL / TPOT (inter-token latency, time per output token) | Gap between tokens after the first | "How smooth is the typing?" |
| E2E latency | Total time from send to last token | "How long for the full answer?" |
| Throughput | Total tokens per second across ALL users | "How much work the server does" |
| Concurrency | Number of requests in flight at once | "How crowded is the server?" |
| p50 / p95 / p99 | The value that 50% / 95% / 99% of requests beat | "How bad is it for unlucky users?" |

- Why percentiles: averages hide pain. 95 users at 1 s and 5 users at 30 s looks fine on average, but p99 is awful. Servers are judged on p95 and p99.
- TPOT = (total time - TTFT) / (tokens - 1).

## 2. The central trade-off
- Bigger batches -> higher throughput (weights are shared, a decode step is nearly the same cost for 1 or many users).
- But more crowding -> each user may wait longer (TTFT and latency get worse).
- Every serving decision (batch size, queue limits, scheduling) balances throughput against latency.

## 3. Key ideas

**Queueing.** If the server serves one request at a time ("serial"), request #10 waits for #1 to #9 even though the GPU is fully busy. TTFT grows with the line length. Throughput stays flat.

**Static vs continuous batching.**
- Static: collect N requests, run them together, wait until ALL finish. Short requests sit idle waiting for long ones.
- Continuous: at every decode step, new requests can join and finished ones can leave. The GPU stays full. This is what vLLM does.

**Decode vs prefill when batching.**
- Decode is memory-bound: one step reads the weights once for everyone, so adding users is almost free.
- Prefill is compute-bound: its cost grows with the number of tokens, so a burst of new requests is NOT free. Everyone else waits during that prefill. Real engines soften this with chunked prefill (Phase 2).

**Three systems facts.**
1. Waiting is not working. While a request waits for the GPU, the CPU is free. async code lets one Python process hold hundreds of waiting connections.
2. Streaming: the server sends each token as soon as it is ready (chunked HTTP or server-sent events). TTFT is when the first chunk arrives.
3. Python limit (GIL): one process runs one piece of Python at a time. Fine for waiting, but heavy CPU work (tokenizing big inputs) can block everything, so real servers split work across processes.

## 4. The toy server lab (not run yet; expected from the maths)
Design: fake LLM server that copies my T4 numbers. Prefill 0.16 s per request (compute-bound, scales with the number of newcomers). Decode step 32 ms plus 1 ms per user (memory-bound, nearly flat). 20 tokens per request. Two modes: serial (one at a time) and batched (toy continuous batching).

Expected, serial mode:
- One request takes about 0.8 s (0.16 + 20 x 0.032).
- Throughput stays flat at about 25 tokens/s at any concurrency (20 tokens / 0.8 s).
- The i-th request in the line has TTFT about i x 0.8 s. At concurrency 32 the last waits about 25 s.

Expected, batched mode (rough):
- Concurrency 8: about 2 s in total, about 75 tokens/s.
- Concurrency 32: about 6 s in total, about 100 tokens/s (about 4x serial).
- TTFT still grows with load, because prefill costs 0.16 s per newcomer, so a burst of 31 newcomers is about 5 s of prefill before the next decode step.

(To replace with measured numbers: run `fake_server.py` with MODE=serial then MODE=batched, and `load_test.py` each time.)

## 5. Questions and answers

**Q1. Why does serial throughput stay flat while TTFT grows?**
Only one request uses the GPU at a time, and each takes the same time (about 0.8 s), so tokens per second never changes (about 25). The others are just waiting in line, so TTFT for the last one grows with the line length (about 25 s for 32 requests).

**Q2. Why does batched throughput rise?**
The decode step is memory-bound. It reads the weights once, and that single read serves every active user. A step costs about 33 to 40 ms whether it carries 1 user or 30, so total tokens per second grows almost in line with the number of users. Weights are shared; that is the Day 3 and Day 5 lesson.

**Q3. Why does batched TTFT still go up with concurrency?**
Prefill is compute-bound, so its cost grows with the number of new requests. When many arrive together, the engine spends (0.16 s x newcomers) on prefill before the next decode step, so everyone waits, including users already generating. This is why real engines split prefill into chunks and mix it with decode.

**Q4. Definitions in my own words.**
- TTFT: how long until the first token shows up.
- ITL: the time between tokens after the first one.
- Throughput: total tokens per second the whole server produces across all users.
- p95: the time that 95% of requests were faster than. It shows how bad it is for the unlucky 5%.

## 6. Week-1 self-check (model answers)
1. SM and VRAM: an SM is one "cooking station" with cores, tensor cores, registers and shared memory (T4: 40 SMs). VRAM is the far-away warehouse: big (about 15 GB) but slow compared with registers, shared memory and L2, and everything must travel through it.
2. Arithmetic intensity = calculations / bytes moved. T4 ridge point is about 80 calculations per byte. Below it the job is memory-bound, above it compute-bound.
3. Decode reads all weights for one token of work per user (intensity about 1), so memory-bound. Prefill reads the weights once for many tokens (intensity about 1,000), so compute-bound.
4. KV cache per token = 2 x layers x KV heads x head size x bytes. Times tokens, times users.
5. Batching helps because the weights are read once and shared by everyone, so a step costs about the same for more users. It is limited by VRAM (each user's KV cache is private and grows with context), the KV traffic each step, and the latency users will tolerate.

## 7. Week-1 summary (Phase 0 done)
- Day 1: GPU anatomy and memory ladder, my T4 numbers (20 TFLOP/s, 243-256 GB/s, ridge about 80).
- Day 2: first CUDA kernel, launch shape matters (390x), always check correctness.
- Day 3: roofline, intensity, why LLM decode is memory-bound.
- Day 4: prefill vs decode, KV cache, decode used only 12% of memory speed (overhead).
- Day 5: KV cache maths, GQA, how many users fit, MoE total vs active parameters.
- Day 6: serving metrics, queueing, static vs continuous batching.

## 8. Important points to remember
1. Judge a server by TTFT, ITL, throughput and p95/p99, never by averages alone.
2. Throughput vs latency is the core trade-off. Batching raises throughput and can raise latency.
3. Decode batching is cheap (memory-bound). Prefill batching is not (compute-bound).
4. Continuous batching lets requests join and leave at every step. This is the idea behind vLLM.
5. Serial serving gives flat throughput and growing queues.
6. Interview line: "Decode is memory-bound, so batching users shares one weight read, which raises throughput. Prefill is compute-bound, so bursts of new requests delay everyone. Good schedulers balance the two."

## 9. One-line memory trick
A bus, not a taxi: a taxi (serial) takes one passenger per trip; a bus (batching) carries everyone for nearly the same fuel. But boarding (prefill) takes time per passenger, so a crowd at the stop delays the bus.