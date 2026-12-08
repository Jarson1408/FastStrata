# Optimization log: strata-poly on this PC

Every change made to speed up `strata-poly` on this laptop, with what it gave, measured here. Newest step last.
Each step says what was measured, how, and against what. Numbers from a session that made a change are marked as
that session's; numbers measured in this log's own runs are not marked. The scripts it names (`test_scripts/`) are the
working repository's and are not part of the published source.

## The machine and the model

- AMD Ryzen 7 5800H (Zen 3, 8 cores / 16 threads, AVX2, 16 MB L3), 64 GB DDR4-3200 dual channel.
- NVIDIA RTX 3060 Laptop GPU, 6 GB GDDR6 (336 GB/s), PCIe 3.0 **x8** (`nvidia-smi`: width 8 of 16), Windows 11
  Pro (WDDM), CUDA 13.0.
- Qwen3.6-35B-A3B UD-Q4_K_M (22.7 GB), the daily config `strata-qwen36-ud-q4_k_m.json`: `--max-context 147456
  --kv-q8 --prompt-batch 512 --tail-skip 6` and the expert profile of the pack. 10,496 routed experts of about
  1.8 MiB; 962 of them fit in VRAM at a start.

## How it is measured

- `test_scripts/run_serve.py LABEL PROMPT MAX_NEW [flags]`: the engine on its own in `--serve` mode, one prompt,
  greedy, a fresh copy of the expert profile every run. `ENGINE=<path>` runs another build with the same flags.
- Prompts: `test_scripts/prompt-code-2k.ids` (1,976 tokens: a question about `cpu_experts.cpp`, 300 tokens written),
  `test_scripts/prompt-engine-37k.ids` (37,433 tokens: `engine.cpp` and `BACKENDS.md`, 250 written),
  `test_scripts/prompt-short-46.ids` (46 tokens, for profiles).
- Old and new builds run in turns (A, B, A, B), nothing else on the GPU.
- Two figures for decoding: tokens/s, and **ms a window**, the decode time divided by the windows of guessed tokens
  (generated - 1 - guesses right). Tokens/s moves with how many guesses come out right, so it differs from answer
  to answer. Ms a window is steadier, but it also grows when the windows are longer, so the two are read together.
- Answers are not the same from run to run even with one build: with `--tail-skip 6` which experts are skipped
  depends on what the cache holds, and the cache moves with the timing of its uploads.
- Profiles: Nsight Systems 2025.3.2 (`nsys profile -t cuda --cuda-graph-trace=node`).
- What a setting costs in answers: `test_scripts/quality.py`, every setting writing the same reference answers
  (step 6).

## 0. Where the time went before any change (2026-10-18)

Daily config with 8 CPU threads (step 1; the 16-thread runs are there), 1,976-token prompt, 300 tokens:

| What was changed for the run | tok/s | ms a window | Experts from VRAM |
| --- | ---: | ---: | ---: |
| nothing (8 threads, see step 1) | 63.7 to 68.8 | 30.7 to 35.2 | 57% |
| no guesses (`--no-draft`) | 55.9 | 18.4 | 61% |
| cache frozen as loaded (`--expert-swaps 0`) | 63.5 | 35.7 | 31% |
| every expert on the CPU (`--no-gpu-experts`) | 55.2 | 36.1 | 0% |
| no tail skip (`--tail-skip 0`) | 57.4 | 37.7 | 50% |

- The expert cache in VRAM is worth little here: 0% from VRAM wrote 55 tok/s, 57% wrote 68.
- Profile, 46-token prompt and 400 tokens, 8 threads: the card was busy 57% of the decode. The engine's own thread
  spent 4.26 s of the 6.28 s inside CUDA calls: 100,352 kernel launches at 13 us, 27,745 graph launches at 39 us,
  0.9 s waiting on events, 0.7 s on streams, 1,440 graphs recorded. 82k kernels went outside graphs, nearly all
  of them the experts held in VRAM.
- Profile after the 37k prompt: the attention's three kernels took 27% of the decode (value sum 440 us a call,
  scores 215, softmax 179). The value sum read the cache at about 46 GB/s of the card's 336.
- Reading the 37k prompt: 793 tok/s with `--prompt-batch 512` (962 experts in VRAM at the start), 935 with 1024
  (840) and 1,040 with 2048 (601). The number of CPU threads does not change it.
- The expert profile: the 841 most used experts serve 25.6% of the uses, 2,000 serve 45%.

## 1. `--threads 8` (2026-10-18, all three configs)

The engine's default is every logical CPU, 16 here.

| Prompt | 16 threads | 8 threads | Other counts |
| --- | --- | --- | --- |
| 1,976 tokens, tok/s | 46.7 (file cache cold), 49.8, 60.0, 61.4 | 63.7, 66.3, 67.8, 68.0, 68.2, 68.8 | 12: 67.5; 15: 66.0, 67.2; 6: 61.2 |
| 1,976 tokens, ms a window | 51.3, 44.5, 36.7, 33.8 | 30.7 to 35.2 | |
| 37,433 tokens, tok/s | 42.6, 41.7 | 46.3, 46.7 | |

- Only all 16 is slow; 8, 12 and 15 are alike. The engine's own thread, which hands the card its work, then has no
  CPU to itself.
- No change to the arithmetic.
- One round of runs during another session's compile was slower for every count (8 threads 59.1, 15 threads 35.6)
  and is not in the table.

## 2. Conversation cache: 8 slots and 12 GiB (2026-10-18, Qwen3.6)

Was 4 slots and 8 GiB. Not measured for speed. The reason: the log showed a conversation pushed out with 4 parked,
a 120k-token conversation parks in 1.2-1.7 GB, and reading 150k tokens again takes about 270 s.

## 3. `--attn-split` (2026-10-18, commits 4945ab29 and 3999332c)

An answer's attention as one pass over the caches on the tensor cores, blocks of 512 rows, then a join.

| Prompt | Old: tok/s, ms a window | `--attn-split`: tok/s, ms a window |
| --- | --- | --- |
| 37,433 tokens | 46.1, 48.5; 43.6, 42.1 | **60.2, 61.7; 34.8, 34.5** |
| 1,976 tokens | 69.6, 68.1; 28.5, 29.3 | 69.2, 71.5; 32.2, 30.7 (more guesses right, longer windows) |

- 8 threads in both builds. The session that wrote it measured, with 128-token answers: 2k 72.7 -> 75.4 tok/s, 37k
  55.2 -> 72.9, 100k 34.4 -> 60.4; one call of the attention at 37k 649 -> 167 us; its share of the decode at 37k
  24.5% -> 6.6%.
- Answers: the products take halves, so the most likely token can change where two tokens are nearly tied. The
  37k answer was the same for its first 62 tokens. Forced to one answer, the session found the top token changed at
  4 of 256 steps, each a near tie; the old kernels with windows of 1 against windows of 8 change it at 8 of 256.
  `poly_attend_split_test` passes.
- Through the server (`serve/server.py --config`, as the Gateway starts it), a short chat: 72.2 and 74.7 tok/s,
  where AGENTS.md had 40-55 for 2026-10-17.

## 4. `--graph-experts` (2026-10-18, commits d91a0cd2 and e36ccc21)

Each layer of an answer is one CUDA graph, the experts in VRAM included: their kernels read the list of experts from
VRAM, the card waits on a word in pinned memory for the host's list and for the CPU's experts, and the host spins on
a word the card writes instead of waiting on an event. The host routes as before, so the sums are the old ones bit
for bit.

| Prompt | Old (`--attn-split --threads 8`): tok/s; ms a window | `--graph-experts` added |
| --- | --- | --- |
| 1,976 tokens | 72.1, 70.0; 32.1, 31.2 | 74.9, 70.9; **28.1, 28.7** |
| 37,433 tokens | 58.3, 62.7; 35.9, 34.5 | 64.6, 64.5; **32.9, 32.7** |

- About 10% less time a window at 2k and 7% at 37k. The session that wrote it measured 34.3 -> 30.7 ms at 2k,
  41.4 -> 39.4 at 37k and 45.1 -> 44.8 at 100k.
- Its profile (400 tokens after a short prompt): kernel launches 85k -> 14.7k, the engine's thread inside CUDA
  calls 3.9 s -> 1.5 s, event waits 1.1 s -> 5 ms, the answer 5.8 s -> 5.1 s.
- **What it does not change:** the card's own work. The same kernels compute the same values, so the GPU is not
  less loaded; it waits less between kernels, and its utilization in `nvidia-smi` should go up rather than down
  (not measured). The CPU is not freed either: the engine's thread spins on the card's word where it used to wait
  in the driver.
- `poly_expert_list_test` passes. Through the server, a short chat: 69.0 and 79.5 tok/s.

## 5. `--elastic-prefill 1024` (2026-10-19, merge c43c5714 of commits c3619a55, 065abee8, 337610cb, cb1019b6)

A prompt read of 1,024 tokens or more goes in wider calls: the expert cache lends its least valued experts for the
read, the wider batch's buffers are mapped in VMM, and after the read the same experts are uploaded again. The
batch is no wider than the stretch between two checkpoints of the conversation cache, 2,048 with its default, so
the daily config reads in calls of 2,048 where it read in 512. Near the end of the context the VRAM free is too
little and it falls back to 512 by itself.

Old: `--threads 8 --attn-split --graph-experts` (step 4); new: the same with `--elastic-prefill 1024`.

| Prompt | Reading, old | Reading, new | Writing after it, ms a window: old -> new |
| --- | --- | --- | --- |
| 1,976 tokens | 5.4, 5.4 s (363 tok/s) | **3.6, 3.6 s (542 tok/s), x1.49** | 29.2, 29.2 -> 28.5, 28.3 |
| 37,433 tokens | 46.8, 47.1 s (800, 795 tok/s) | **36.0, 36.1 s (1,040, 1,038 tok/s), x1.30** | 34.9, 32.6 -> 33.2, 32.5 |
| 139,056 tokens (`test_scripts/make_prompt.py 139000`), one run each | 264.1 s (526 tok/s) | **245.7 s (566 tok/s), x1.07** | 42.2 -> 44.6 (48.8 -> 49.4 tok/s) |

- Writing is unchanged. At 139k the first 65,536 tokens went in calls of 2,048 (the cache lent 832 MiB, 529 -> 70
  experts, in 48 ms and had them back in 166 ms), the rest in calls of 512. 148 MiB of VRAM were free at the end
  in both builds, so the 144k context still fits.
- The session that wrote it measured 2k 5.49 -> 3.66 s, 37k 46.7 -> 36.0 s, 100k 165.7 -> 139.5 s. Reads in calls of
  4,096 need `--prompt-cache 0` (no checkpoints, so a conversation is read again from its start), which is not
  worth it for agents.
- Answers: a read in calls of b gives what `--prompt-batch b` gives; with an expert cache the sums differ as between
  batch sizes. `poly_attend_split_test` and `poly_expert_list_test` still pass after the merge.
- Through the server: a 10.5k-token prompt read in calls of 2,048, first token after 11.0 s, written at 55 tok/s; a
  short chat at 73 tok/s.
- Side effect fixed: the session's test runs had added 10.1M uses (1.2%) to the pack's expert profile; 13 of the
  962 experts the cache starts with had changed. The profile was put back to a copy from 2026-10-18 22:58, before
  the session; the file with the test runs' counts is `expert-profile.txt.bak-20261019-elastic-tests`. A check
  through the server with the daily config writes to that profile too (a few hundred tokens' worth here).

## 6. What the lossy knobs cost, and two new ones (2026-10-19, branch `poly/lossy-knobs`; measured by the session that wrote them)

Steps 1 to 5 leave every expert in. The daily config's `--tail-skip 6` leaves some out, and what that costs had not
been measured. This step builds a yardstick, measures the tail skip
with it, and adds two knobs to hold against it: a cut by the router's weight (`--weight-cut P`) and Expert Deferral
(`--defer-experts K`). No default and no config was changed.

**The new knobs** (commit e0051bf0; both opt-in, `Engine::moe()` and `Engine::turn_run()` in `src/poly/engine.cpp`):

- `--weight-cut P`, in place of the tail skip: a token keeps its first two experts and those in VRAM, then those
  outside VRAM in the router's order until what it keeps holds P of its eight experts' weight, and does without the
  rest; its weights are scaled to their sum again. An expert one token of a window keeps is computed for all that
  chose it (the CPU reads it once for all of them). On the `--graph-experts` path the cut runs before the card reads
  the cached experts' weights.
- `--defer-experts K` (Expert Deferral, KTransformers, SOSP 2025), with `--graph-experts`: a layer's experts outside
  VRAM that every token of the window ranks at place K or later are computed after the host has told the card that
  the layer's other CPU experts are done, while the card runs the end of the layer and the next layer up to its
  router, and the next layer adds their sum to the residual at its end. Not the last layer's. Prompt batches are not
  touched (they go through `moe_rows()`); the prompt's last token, which goes in alone, is. Without `--graph-experts`
  the engine says so and defers nothing. With `--tail-skip N` the skip comes first: `--tail-skip 6 --defer-experts 5`
  leaves out places 7 and 8 and defers places 5 and 6.

Without either flag the build gives the base build's (kv-q8 at 96ae9168) top-20 probabilities byte for byte
(`--tail-skip 0`, the cache pinned with `--expert-swaps 0 --vram-reserve-mib 1024`, the five prompts below, two runs
of each build), and with `--tail-skip 6 --window 1` those of this branch's first build, whose tail skip is the base
build's. In each check one run of the 20 differed from its own build's other run (in the first check a run of the
base build): the same happens without any change.

**The yardstick** (`test_scripts/quality.py`, commit 9a1421e7). Five agent-style requests that
`test_scripts/quality_prompts.py` makes from this repository's files, in Qwen3.6's chat template with thinking off:
a change to `cpu_experts.cpp` answered with code (3,749 tokens), an OpenCode-like agent turn answered with an `edit`
tool call in Qwen3.6's format (2,460), an explanation of `guesses.hpp` (1,985), a short article from
`HOW_IT_WORKS.md` (1,716) and a pytest file for `serve/winjob.py` (1,342). The reference writes a greedy answer of
300 tokens to each with the daily config's flags and no lossy knob (`--tail-skip 0`). A setting then writes the same
answers (`--follow`) and prints its 20 most likely tokens at every step (`--top-probs 20`): 1,500 steps a run.

- Top-1 changed: the steps at which the setting's most likely token is not the reference's; in brackets, how many of
  them the reference gave 60% or more. Every other change is at a near tie.
- KL: KL(reference || setting) over the reference's 20 tokens of a step, both renormalized over them; the mean over
  the steps and the 99th percentile.
- PPL: the perplexity of the reference answers under the setting (the reference itself: 1.1887).
- Same text: the tokens/s of writing those answers, the setting run between two runs of the reference's flags (r, s1,
  r, s2, ..., r). Every setting writes the same tokens and gets about as many guesses right, so this is the steadiest
  speed figure here: 25 runs of the reference's flags wrote 55.8 to 63.0 tok/s, 60.1 on average, 2.7% apart (one
  standard deviation). One run a setting, two for `--tail-skip 6` (with `--defer-experts 7`, which then has nothing
  left to defer: x1.14) and for `--tail-skip 6 --defer-experts 6` and `5` (x1.19 and x1.19, x1.24 and x1.24).
- The floor: the reference's flags again. Two runs of one build differ because what the expert cache holds, and so
  which experts the card computes and which the CPU, moves with the timing of its uploads.

Speed of the answers each setting writes itself: `test_scripts/speed_rounds.py`, `test_scripts/run_serve.py` with
the 1,976-token prompt (300 tokens written) and the 37,433-token one (250), each setting next to a run of the
reference, two rounds in alternating order. Every run: RTX 3060 Laptop 6 GB, Ryzen 7 5800H, Qwen3.6-35B-A3B UD-Q4_K_M,
`--kv-q8 --max-context 147456 --prompt-batch 512 --threads 8 --attn-split --graph-experts --elastic-prefill 1024`
and the setting's flags, a fresh copy of the expert profile each run.

| Setting | Top-1 changed | Mean KL | KL p99 | PPL | Same text | 2k: tok/s (ref) | 37k: tok/s (ref) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none, again (the floor, 25 runs) | 1.10% (0) | 0.0013 | 0.018 | 1.1903 | x1 | | |
| `--tail-skip 7` | 1.67% (0) | 0.0035 | 0.042 | 1.1887 | x1.05 | 66.8 (65.5) | 62.6 (54.7) |
| **`--tail-skip 6`** (today) | 1.60% (1) | 0.0060 | 0.067 | 1.1933 | **x1.15** | 75.0 (68.3) | 66.4 (52.7) |
| `--tail-skip 5` | 2.63% (2) | 0.0102 | 0.121 | 1.1991 | x1.20 | 79.9 (66.4) | 69.2 (54.5) |
| `--weight-cut 0.95` | 1.23% (0) | 0.0016 | 0.020 | 1.1898 | x1.02 | 67.2 (66.5) | 51.5 (55.4) |
| `--weight-cut 0.9` | 2.27% (1) | 0.0061 | 0.066 | 1.1958 | x1.09 | 72.0 (65.2) | 58.0 (52.5) |
| `--weight-cut 0.85` | 3.07% (4) | 0.0105 | 0.130 | 1.2051 | x1.14 | 72.0 (66.8) | 64.5 (55.6) |
| `--defer-experts 7` | 1.87% (0) | 0.0033 | 0.039 | 1.1924 | x1.11 | 70.6 (65.5) | 60.5 (56.2) |
| `--defer-experts 5` | 2.87% (0) | 0.0074 | 0.089 | 1.1970 | x1.07 | 73.7 (67.9) | 66.3 (55.1) |
| `--tail-skip 7 --defer-experts 6` (1 run) | 2.27% (0) | 0.0063 | 0.076 | 1.1945 | x1.15 | 73.6 (65.4) | 64.2 (56.4) |
| `--tail-skip 6 --defer-experts 6` | 2.20% (0) | 0.0079 | 0.083 | 1.1956 | x1.19 | 78.2 (64.7) | 66.2 (56.0) |
| `--tail-skip 7 --defer-experts 5` (1 run) | 2.40% (0) | 0.0083 | 0.105 | 1.1983 | x1.17 | 73.3 (65.8) | 66.4 (56.3) |
| **`--tail-skip 6 --defer-experts 5`** | 2.43% (0) | 0.0095 | 0.093 | 1.1987 | **x1.24** | **80.9 (66.2)** | **69.9 (54.8)** |

Two runs (3,000 steps) a setting unless marked. The same runs as time a window (ref next to it), which also shrinks
when fewer guesses come out right: at 2k 28.3 (33.4), 29.5 (33.5), 27.9 (32.8), 32.0 (33.3), 29.2 (33.0), 24.2
(32.5), 27.5 (32.8), 28.1 (33.8), 27.9 (33.8), 28.6 (33.1), 24.0 (33.5), 27.6 (34.1) ms in the table's order; at 37k
35.1 (36.3), 31.8 (39.1), 29.9 (37.0), 39.5 (37.4), 35.4 (38.5), 33.6 (37.2), 33.2 (37.2), 33.2 (36.8), 30.8 (37.1),
30.1 (36.8), 29.6 (37.0), 30.2 (36.7). The reference itself wrote 64.5 to 69.1 tok/s at 2k and 52.5 to 57.9 at 37k.

What the numbers say:

- **Every change of the top token in the floor, the tail skips and the deferrals is at a near tie.** Of 37,500 floor
  steps 1.1% change, all where the reference gave its token less than 60%. `--tail-skip 6` changes one token the
  reference held at 60% or more in 3,000 steps, `--tail-skip 5` two, `--weight-cut 0.85` four; the deferrals none.
- **Today's `--tail-skip 6` costs a mean KL of 0.0060**, 4.6 times the floor, for x1.15 on the same text. The other
  engine's tail skip measured 0.0058 on an RTX 3060 12 GB and did not move HumanEval (76 and 78 of 82 against 78;
  `docs/DETAILS.md`, route tail skip).
- **The cut by the router's weight is slower than the tail skip at the same cost:** x1.09 against x1.15 at a KL of
  0.006, x1.14 against x1.20 at 0.010, and it changes more tokens the reference was sure of. For the same KL it leaves
  out fewer experts (about 0.80 against 1.22 a token and layer at 0.006; the counts include the draft block's), so
  an expert it leaves out costs the answers more than one the tail skip leaves out. Without the renormalization (a
  test build, one run) `--weight-cut 0.9` had a KL of 0.0052 and x1.10, and changed two tokens the reference held at
  60% or more: no better.
- **Deferral is faster than leaving out at the same cost when it defers little:** `--defer-experts 7` (places 7 and
  8, 1.1 experts a token and layer) x1.11 at a KL of 0.0033, where `--tail-skip 7` gives x1.05 at 0.0035. Deferring
  places 5 to 8 (2.3 a token and layer) gives less (x1.07) at twice the KL: what the CPU computes late must be done
  before the host routes the next layer, and the card's part between the two (the end of a layer and the next one up
  to its router) is short; more deferred work than fits there only moves the wait.
- **On top of the tail skip it adds speed:** `--tail-skip 6 --defer-experts 5` x1.24 on the same text, the fastest
  of all there, and the most tokens/s after 2k and after 37k (`--tail-skip 5` close behind, 79.9 and 69.2), at a KL
  of 0.0095 with no changed token the reference held at 60% or more.

**Recommendation.** If the bar is the cost the other engine measured as not moving HumanEval (a KL of about 0.006),
today's `--tail-skip 6` is already the fastest setting that meets it (`--tail-skip 7 --defer-experts 6` is as fast
and costs the same). The most speed for answers whose top token changes only at near ties is **`--tail-skip 6
--defer-experts 5`**: on the same text 8% faster than today (x1.24 against x1.15), 80.9 against 75.0 tok/s after
2k and 69.9 against 66.4 after 37k, for a KL of 0.0095 against 0.0060, a top-1 change at 2.4% of the steps against
1.6%, all at near ties, and a perplexity of the reference answers of 1.1987 against 1.1933. It is less than
`--tail-skip 5` costs (0.0102, two confident changes) and faster. To try it, add `"--defer-experts", "5"` to the
args of `strata-qwen36-ud-q4_k_m.json` and run a build of this branch. `--weight-cut` is not worth using here.

Found and fixed on the way: the first build's deferral read the tail skip's experts in the wrong order when both
were on (KL 0.0227 for `--tail-skip 6 --defer-experts 5`); `turn_run()`'s tail skip now keeps the experts' numbers
and places in step with them (the same experts in the same order, so the same sums), and the combinations were
measured again, quality and speed. Not measured: a task benchmark (HumanEval, a tool-call success rate) on this
engine, sampled answers (temperature above 0), thinking on, contexts past 37k, answers longer than 300 tokens.
Not built: HIP and SYCL (no toolchain here); the deferral is CUDA only, as `--graph-experts` is.

**Checked again after the merge (2026-10-19, kv-q8 at 2942d948 built in `build-poly`), and the decision.**
`poly_attend_split_test` and `poly_expert_list_test` pass. The same yardstick, a reference written with this build
(`test_scripts/quality.py ref`), then one or two runs (1,500 steps each) of each setting:

| Setting | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL | tok/s writing the same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none, again (the floor) | 0.40% | 0 | 0.00087 | 0.015 | 1.1747 | 60.4 |
| `--tail-skip 6` (today), two runs | 1.53%, 1.60% | 0, 0 | 0.00616, 0.00615 | 0.078, 0.077 | 1.1794, 1.1795 | 69.3, 69.5 |
| `--tail-skip 6 --defer-experts 6` | 1.87% | 0 | 0.00776 | 0.096 | 1.1807 | 71.4 |
| `--tail-skip 6 --defer-experts 5`, two runs | 2.07%, 2.07% | **2, 1** | 0.00850, 0.00838 | 0.107, 0.117 | 1.1792, 1.1804 | 72.8, 73.0 |

- `--defer-experts 5` was 5% faster than today on the same text here (the session measured 8%), and in 3,000 steps
  it changed 3 tokens the reference held at 60% or more, where today's setting changed none (the session saw none
  for it either).
- **Not deployed.** In an answer of code a changed confident token is a wrong name or bracket, and 5% does not pay
  for it without a task benchmark that says it is harmless. Today's `--tail-skip 6` stays: as the session found, it
  is the fastest setting at the cost the other engine measured as not moving HumanEval. `--defer-experts 6` (+3%,
  no confident change in 1,500 steps, KL 0.0078) is not worth it either.
- `engine-poly\strata-poly-kvq8.exe` is still the build of step 5: the knobs are off unless named, and the session
  found this build's top-20 byte for byte the step-5 build's without them, so there is nothing to install for now.

## 7. Drafts from every conversation the engine has seen: `--suffix-drafts` (2026-10-19, branch `poly/suffix-drafts`; measured by the session that wrote it)

Steps 1 to 5 made a window of guessed tokens cheaper. This step is about the guesses. The engine has two sources: the
model's draft block (up to 3 tokens, each from the one before) and `--lookup 3` (on by default), which guesses up to 7
tokens from an earlier repeat of the last 3 or more tokens inside the conversation it holds, among the four latest
places a trigram was seen. An agent repeats itself across conversations too: a subagent quotes what the main agent
wrote, a second session gets the same task, tool calls look alike. `--suffix-drafts MIB` (SuffixDecoding, Oliaro et
al., NeurIPS 2025, arXiv 2411.04975) guesses from every prompt and answer since the engine started instead. Opt-in;
no default and no config was changed.

**What it does** (commit on `poly/suffix-drafts`: `src/poly/suffix_index.hpp`, `src/poly/main.cpp`, an overload of
`DraftPolicy::choose()` in `src/spec/draft_policy.cpp`):

- The text is a ring of tokens, sequences one after another with a mark between them; when it is full the oldest
  text goes. For K = 24, 8 and 3, every place is chained to the place before it that ended with the same K tokens
  (hash chains, as an LZ77 matcher keeps them). A draft starts at the longest K whose last K tokens were seen before;
  up to 64 places of its chain, the newest first, are compared backwards token by token, up to 64 tokens, and those
  that match furthest are kept: the occurrences of the deepest suffix-tree node the sequence ends in.
- What followed them is voted on a token at a time: the token most of them have next is the draft's, its share of
  them is the chance it is right, and the places with another token drop out. The draft ends where the product of
  the shares falls under 0.3, where the places run out, or after as many tokens as the match is long (the paper's
  limit with its factor 1). The engine's window is a single chain, so the best branch is taken, not a tree.
- A prompt's tokens are indexed only from where it leaves the longest of the last 16 sequences seen that starts like
  it, after a lead of 64 tokens a match may run back into: a conversation's next turn adds its new tokens only. The
  answer's tokens go in as they are written. `--suffix-corpus FILE` adds files (token ids, a sequence a line;
  `tools/suffix_corpus.py` makes one from text files).
- The draft takes the place of the lookup's in the round as it was: the window is 8 tokens for a match of 8 or more,
  else 4, and the policy picks the lookup's window or the draft block's by the expected tokens a millisecond with
  each window size's measured time. The new overload of `choose()` takes the draft's shares as well: the rate the
  policy has seen for the match length is multiplied by them, so a draft whose places disagree is cut short or left
  for the block's window. The old `choose()` is the new one with no shares, the same arithmetic.
- Memory: 40 bytes a token of the ring, so `--suffix-drafts 256` makes one of 4,194,304 tokens in 160 MiB of RAM,
  plus the 16 sequences remembered (4 bytes a token, under 1 MiB in the benchmark). Time on the engine's thread:
  1.1, 1.0 and 1.3 us a lookup on average in the three runs below, 3.6 us the most for one answer's lookups.
  `poly_suffix_index_test` (26 checks: the vote, the deepest match over ten more frequent shorter ones, no draft
  across a sequence's end, a prompt's earlier turns not indexed again, a full ring forgetting its oldest text, a
  30-token match found behind 10,000 newer places of its trigram) times 4.0M tokens of code-like text: 0.17 us to
  index a token, 0.71 us for a draft and a token.

**The benchmark** (`test_scripts/agent_bench.py`). Four conversations in Qwen3.6's chat template with thinking off,
one after the other in one engine, as a server sends them:

- *edit*: an OpenCode-like agent (the tools of `test_scripts/quality_prompts.py`) asked to move the code that builds
  the engine's environment into a function `cuda_env()` in `test_scripts/run_serve.py` and `speed_rounds.py`, a file
  at a time: read, edit, read again; then a two-line summary; then the same in `quality.py`. 15 answers, the prompt
  growing from 823 to 14,268 tokens. The agent's first edit of `run_serve.py` failed (two matches) and it read the
  file again and retried, as agents do.
- *review*: another conversation, a subagent asked to read the three files and quote each `cuda_env()`. 2 answers.
- *redo*: the edit conversation's task again in a new conversation, on the files as they were (a retry after a reset,
  or a second session with the same task). 14 answers; the model took another path from its 8th answer on.
- *chat*: four questions about bicycles, no system prompt, no tools, no files: the control. 4 answers.

The files are the repository's at d59f1ae0. The tools are simulated (read gives the file's numbered lines, edit
replaces `oldString` when it is in the file once, grep searches the commit, bash answers "(no output)"). `make` let
the engine write every answer greedily with the daily flags and ran the tool calls it made; the answers were parsed
into text and tool calls by `serve/frontend.py` and the messages rendered with `frontend.ChatTemplate`, as the server
does; it keeps them in `test_scripts/agent-session.json`. `run` replays the 35 assistant turns' prompts in order with
GEN lines (`turn_at` as `serve/server.py` sends it), so every setting reads the same prompts and writes its own
answers. Old: the daily flags (`--max-context 147456 --kv-q8 --prompt-batch 512 --tail-skip 6 --attn-split --threads 8
--graph-experts --elastic-prefill 1024 --conversation-cache-mib 12288 --conversation-cache-slots 8`); new: the same
and `--suffix-drafts 256`; one build (this branch's; without the flag it is the old build, see below), three runs
each in turns (old, new; new, old; old, new), a fresh engine and a fresh copy of the expert profile each run.

| Conversation | Tokens written a run, old / new | Old: tok/s (each run) | New: tok/s (each run) | ms a window, old -> new | Guesses right a window, old -> new | Suffix drafts' windows, right / guessed (a run) |
| --- | --- | --- | --- | --- | --- | --- |
| edit | 2,195 / 2,119 | 89.0 (87.2, 88.1, 91.8) | 90.2 (89.8, 91.2, 89.6) | 43.1 -> 43.9 | 2.84 -> 2.97 | 202, 741 / 898 |
| review | 637 / 648 | 86.0 (86.2, 85.1, 86.6) | 87.0 (86.3, 90.1, 84.7) | 39.0 -> 40.0 | 2.36 -> 2.49 | 47, 178 / 209 |
| redo | 1,934 / 1,688 | 88.9 (88.9, 88.5, 89.4) | **99.3 (98.1, 102.2, 97.8)** | 42.6 -> 48.0 | 2.79 -> 3.78 | 286, 1,136 / 1,202 |
| chat | 988 / 1,003 | 74.0 (74.4, 72.6, 74.9) | 74.9 (74.2, 74.5, 76.0) | 27.1 -> 26.3 | 1.00 -> 0.97 | 5, 1 / 15 |
| all 35 answers | 5,753 / 5,458 | 85.6 (85.1, 84.7, 87.1) | **89.0 (87.9, 90.2, 88.7)** | 38.0 -> 38.4 | 2.26 -> 2.42 | 541, 2,056 / 2,323 |

- The runs write different text where a near tie falls the other way (with `--tail-skip 6` which experts are left
  out moves with the cache's timing): of 35 answers, 18.7 (old) and 20.3 (new) a run were the recorded ones, and the
  new runs wrote fewer tokens in *redo*. On the 13 answers that all six runs wrote as recorded (1,293 tokens):
  92.7 tok/s (91.5, 91.6, 94.9) -> 96.2 (95.7, 97.9, 95.0); of them *redo*'s 5 (275 tokens) 91.6 -> 106.1 and
  *edit*'s 7 (903 tokens) 93.4 -> 94.1.
- An earlier recording of the same session without *redo* (20 answers, three runs each in turns): 83.3 tok/s (83.7,
  82.5, 83.8) -> 83.8 (83.2, 84.0, 84.2); *edit* 88.6 -> 89.2, *review* 85.0 -> 88.0, *chat* 73.6 -> 73.2.
- Sampled answers (`--sample`: temperature 0.7, top-p 0.8, top-k 20, a seed a turn, the same in every run), two runs
  each in turns: all 79.4 tok/s (78.4, 80.4) -> 81.3 (83.2, 79.3); *edit* 82.9 -> 81.9, *review* 77.2 -> 79.8, *redo*
  83.0 -> 89.1 (93.2, 85.0), *chat* 67.2 -> 68.5: the same picture as greedy, the gain smaller and less steady.
- Where the guesses come from, without the model: `src/poly/suffix_replay.cpp` gives each source the prompts of a
  run and the answers it wrote (`agent_bench.py export`) and counts the answer tokens a draft of the window's length
  had right. The first old run's answers: *edit* 68% of the tokens with the lookup and 69% with the index, *review*
  47% and 59%, *redo* 67% and 84%, *chat* 4% and 4%.

**Lossless in practice.** `test_scripts/quality.py` with this build: a reference (no flag, `--tail-skip 0`), then
each setting following its answers, 1,500 steps a run:

| Setting | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL | tok/s writing the same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none, again (the floor), two runs | 1.07%, 0.80% | 0, 0 | 0.00134, 0.00109 | 0.023, 0.014 | 1.1906, 1.1911 | 57.8, 59.2 |
| `--suffix-drafts 256`, two runs | 0.60%, 0.53% | 0, 0 | 0.00129, 0.00126 | 0.019, 0.019 | 1.1898, 1.1905 | 58.9, 58.9 |

The flag moves the probabilities no more than a second run without it does. On these single prompts there is no
earlier conversation to guess from, and the speed is the floor's. **The default path:** without the flag this build gives the top-20 probabilities of the base build (kv-q8 at
d59f1ae0, built in the same folder) byte for byte, at all 1,500 steps of two runs of each build (`--tail-skip 0
--expert-swaps 0 --vram-reserve-mib 1024`, as in step 6).

What the numbers say:

- **Within one conversation the index adds little:** the lookup already sees everything the agent read and wrote in
  it, the file it copies from and its own earlier calls. *edit* gains 1%, inside the spread from run to run.
- **Across conversations it pays:** the conversation given the same task again was written 12% faster (16% on the
  same text), the subagent's review 1 to 3%. *redo*'s windows are fuller (3.78 guesses right a window against 2.79)
  and take longer (48.0 against 42.6 ms).
- **Why not more: a window's tokens cost about as much as they give here.** In one run of a build that printed the
  policy's every round (lines not committed), the rounds whose guesses were all right took, by the window's tokens:
  2 tokens 27.7 ms (72 tok/s), 3 34.5 ms (87), 4 44.5 ms (90), 5 48.4 ms (103), 8 about 80 ms (100, three rounds);
  the policy's own estimates were about 46 ms for 4 and 85 ms for 8. Each token of a window brings its own experts,
  most of them on the CPU (step 0). So drafts that are always right give at most about 100 tok/s on this PC, against
  90 for the draft block's windows of 4 when its 3 guesses are right, which on *redo*'s text they mostly were: of the
  74 rounds of *redo* in that run where the policy took the block's window over the index's draft, 69 had all their
  guesses right. *redo* came at 99.
- **No loss where there is nothing to repeat:** the chat came at 74.9 against 74.0 tok/s; the index's drafts went into
  5 windows a run, 1 of their 15 guesses right. A lookup costs about 1 us against a window's 26 to 48 ms.

**Recommendation.** It is lossless in practice and costs 160 MiB of RAM, so it can stay on: it gains where an agent
repeats an earlier conversation (a retry, a second session on the same task, subagents) and loses nothing measurable
elsewhere. To use it, add `"--suffix-drafts", "256"` to the args of `strata-qwen36-ud-q4_k_m.json` and run a build of
this branch. Not deployed by this session.

Not measured: thinking on, conversations longer than 15k tokens, a session long enough to fill the ring (the eviction
is only unit-tested), through `serve/server.py` and the Gateway (the engine on its own, as the server drives it),
`--suffix-corpus` for speed (a smoke test: three source files, 6,531 tokens, loaded and guessed from), windows longer
than 8 tokens, other models. Not built: HIP and SYCL (the index and the flag are host code in `main.cpp`).

**Checked again after the merge, and switched on (2026-10-19, kv-q8 fast-forwarded to 21e092e1, built in
`build-poly`).**

- Tests: `poly_suffix_index_test` (26 checks), `draft_policy_test` and `poly_guesses_test` (7 checks) pass, built in
  `build-poly-tests` with `STRATA_BUILD_TESTS` and `STRATA_BUILD_CONVERSATION_TESTS` on; `poly_attend_split_test`
  and `poly_expert_list_test` pass.
- The agent benchmark, one run of the installed step-5 engine between two of this build with `--suffix-drafts 256`
  (tok/s over the run's answers):

  | Conversation | Old | New, two runs |
  | --- | ---: | --- |
  | all 35 answers | 85.9 | 87.2, 90.6 |
  | edit | 88.7 | 86.3, 89.9 |
  | review | 84.8 | 84.8, 87.0 |
  | redo (the task again in a new conversation) | 90.1 | **97.9, 106.7** |
  | chat | 74.9 | 74.4, 73.4 |

- Lossless: `test_scripts/quality.py` with the flag, 1,500 steps: top-1 changed 0.13% (the floor 0.40%), none the
  reference held at 60% or more, mean KL 0.00090 (the floor 0.00087), PPL 1.1757 (1.1747).
- Installed over `engine-poly\strata-poly-kvq8.exe` (the step-5 build kept as `*.bak-20261019-suffixdrafts`, as is
  the config) and `--suffix-drafts 256` added to `strata-qwen36-ud-q4_k_m.json`.
- Through the server (`serve/server.py` with a copy of the config whose expert profile is a copy, so the pack's file
  was not written: its time stayed 08:45): the same request to rewrite `test_scripts/run_serve.py` with a new
  function, sent twice in two conversations, greedy, 600 tokens: 99.0 tok/s the first time, 107.3 the second; the
  index's drafts went into 62 and 69 windows with 429 of 431 and 452 of 469 guesses right.

## 8. The CPU's experts at the speed of the RAM: `--cpu-multi` (2026-10-19, branch `claude/cpu-experts-repack`; measured by the session that wrote it)

After step 7, 89% of the experts an answer meets after a 139k prompt are computed on the CPU, and the card spends 36%
of its time waiting for them (the profile under "Where it stands"). This step measures how fast the CPU reads those
experts against what the RAM gives, and makes the reading faster without changing a result. Opt-in; no default and
no config was changed.

**How it was measured.**

- `poly_cpu_experts_bench MODEL.gguf` (new, `src/poly/cpu_experts_bench.cpp`, no card): a plain read of memory by 8
  threads, each its own part, with 32-byte loads, of a 2 GiB buffer of the process's own and of the 18.7 GiB of
  routed experts in the mapped GGUF; then `cpu_experts()` over windows of 1 to 8 tokens, every MoE layer in turn as an
  answer goes, eight experts a token drawn by the pack's expert profile: the distinct experts' bytes over the time.
- In the engine, `STRATA_CPU_STATS=1` (new) prints at exit, for the calls of up to 16 tokens (an answer's): the
  calls, the distinct experts and their bytes (gate, up and down: 1.81 MiB an expert) and the time in `cpu_experts()`
  from the engine thread's call to its return, also by phase. An expert two tokens of a call use counts once.
- Everything else as in the steps before: `test_scripts/run_serve.py` with the daily flags `--threads 8 --attn-split
  --graph-experts --elastic-prefill 1024 --suffix-drafts 256`, a fresh copy of the expert profile each run, old and
  new in turns. Old: kv-q8 at db6035dc built in this branch's folder (the engine code of the installed step-7
  build).

**What the RAM gives, and what the experts got.**

| What was read, 8 threads | GB/s |
| --- | ---: |
| Plain read, own buffer, 4 KB pages | 42.2 (37.1 in a first run right after a build) |
| The same, prefetching 512 / 2,048 / 8,192 bytes ahead | 43.2 / 41.8 / 41.1 |
| Plain read of the routed experts in the mapped GGUF | 42.1 (first run 36.4); 42.9 prefetching 2 KB ahead |
| 16 threads: own buffer; the experts in the file | 40.6; 40.1 |
| 2 MB pages (after a restart, a slower day of the machine: 4 KB pages in the same runs 38.3-38.6) | 35.9, 37.0, 38.3; see the end of this step |
| `cpu_experts()` in the bench, windows of 1 / 2 / 4 / 8 tokens | 37.6-39.9 / 38.1-39.2 / 33.6-33.8 / 29.9-30.4 |
| In the engine, writing after the 1,976-token prompt (6 runs) | 32.3, 34.6, 34.8, 35.1, 35.2, 35.3 |
| In the engine, writing after the 139,056-token prompt (2 runs) | 34.1, 35.2 |

- The engine's figures are this build's without the flag: the old code with the counters (the base build has none).
- The ceiling here is 42 to 43 GB/s (DDR4-3200, dual channel: 51.2 in theory). While an answer was written the
  experts got 32 to 35 GB/s, 75 to 84% of it. After 139k they took 4.98 s of the 8.11 s of writing 400 tokens: gate
  and up 2.78 s (about 38 GB/s, at the ceiling already), the down products 2.09 s (31 GB/s), the activations' and
  hidden values' quantizers 0.11 s; 12,811 calls of 6.9 distinct experts on average, 1.15 uses each.
- In the bench the old path loses most where a window's tokens share experts (30 GB/s for 8 tokens): ggml's
  `vec_dot` is called a row and a token at a time, so an expert two tokens use has each of its rows unpacked twice;
  and a down task took 16 rows of every expert of the call, short pieces of many places.

**What `--cpu-multi` does** (commit 3ba85edf: `src/poly/cpu_kernels_avx2.cpp`, `multi_products()` in
`src/poly/cpu_experts.cpp`, `src/poly/main.cpp`):

- ggml-cpu's AVX2 dot products of Q4_K, Q5_K and Q6_K against Q8_K, with the loop over the tokens inside the loop
  over the blocks: an expert's row is read and its nibbles, high bits and 6-bit scales unpacked once for every token
  of the call that uses the expert (8 at a time), and each token then runs ggml's integer chain and float operations
  in ggml's order, so its result is ggml's to the bit. One call goes over all of a task's rows.
- The down products in tasks of 64 rows (was 16). The SwiGLU and each token's sum are the old path's expressions in
  its order. The CPU is checked for AVX2, FMA and F16C at the start; other types and older CPUs take the old path.
- No extra RAM: buffers of a few hundred KB a thread.

| `cpu_experts()` in the bench, three rounds in turns | 1 token | 2 tokens | 4 tokens | 8 tokens |
| --- | ---: | ---: | ---: | ---: |
| old | 37.6-39.9 GB/s | 38.1-39.2 | 33.6-33.8 | 29.9-30.4 |
| `--cpu-multi` | **41.4-42.4 GB/s** | **42.3-43.0** | **42.1-42.9** | **39.9-40.6** |

Down tasks of 16, 32, 48, 64, 96, 128 and 256 rows gave 41.9-42.2, 42.0-42.7, 42.6-43.0, 42.2-42.4, 41.9-42.9, about
40 and 38.4-38.7 GB/s at 1 to 4 tokens (fewer tasks than several a thread leave threads idle at the end); gate/up
tasks of 16 or 64 rows instead of 32 were no better; software prefetch 1 to 8 KB ahead of the rows changed nothing
(39.3 to 40.8 GB/s with none and with 1, 2, 4 and 8 KB, down tasks of 128 rows) and was left out.

**Answers: the same bits.**

- `poly_cpu_kernels_test` (new, no model): `kq::rows()` against ggml's `vec_dot` on random Q4_K, Q5_K and Q6_K rows for
  1 to 8 tokens (3,822 products), and `cpu_experts()` with and without the flag on random experts of the model's
  shapes, 1 to 13 tokens sharing experts, the SwiGLU's limit reached and not, and GELU (524,288 values): every value
  the same bits. `poly_cpu_experts_bench --check` on the model's own experts: 0 of 12,595,200 values differ.
- In the engine, `test_scripts/quality.py`, with the expert cache fixed (`--tail-skip 0 --expert-swaps 0
  --vram-reserve-mib 1024`, as in step 6): the old build, this build without the flag and this build with
  `--cpu-multi`, two runs each, give the same top-20 probabilities byte for byte at all 1,500 steps (one run of the
  old build differed from its own other run on one prompt). With swaps off at the default reserve (`--expert-swaps
  0`), without and with the flag: byte for byte the same too.
- With swaps on (the daily case) the expert cache's contents follow the timing of its uploads, and the card and the CPU
  compute an expert with different arithmetic (Q8_1 against Q8_K inputs), so runs differ (the floor). A faster CPU
  moves that timing:

| Setting, reference written without the flag | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL | tok/s writing the same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none, again (the floor), three runs | 0.80%, 0.93%, 1.00% | 0, 0, 0 | 0.00130, 0.00114, 0.00123 | 0.018, 0.015, 0.021 | 1.1973, 1.1971, 1.1977 | 62.7, 62.8, 63.8 |
| `--threads 6`, two runs; `--threads 12` (other timing, the same bits) | 0.67%, 1.00%; 0.80% | 0, 0; 0 | 0.00107, 0.00109; 0.00105 | 0.019, 0.015; 0.014 | 1.1970, 1.1975; 1.1965 | 60.8, 61.2; 63.9 |
| **`--cpu-multi`**, three runs | 0.87%, 1.27%, 1.00% | **2, 1, 2** | 0.00138, 0.00111, 0.00130 | 0.016, 0.014, 0.017 | 1.1955, 1.1969, 1.1982 | **66.2, 65.3, 65.6** |

| Setting, reference written with `--cpu-multi` | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL | tok/s writing the same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--cpu-multi`, again (its floor), three runs | 0.13%, 0.40%, 0.53% | 0, 0, 0 | 0.00046, 0.00049, 0.00106 | 0.007, 0.008, 0.017 | 1.1863, 1.1857, 1.1862 | 66.9, 67.2, 66.2 |
| without the flag, three runs | 0.60%, 0.73%, 0.60% | 0, 0, 0 | 0.00111, 0.00112, 0.00119 | 0.018, 0.017, 0.016 | 1.1859, 1.1860, 1.1857 | 63.9, 62.5, 64.1 |

- All five changes the first table counts as confident are at the same two steps of one answer (the explanation of
  `guesses.hpp`, steps 202 and 203: the reference 67.6% and 66.3%, the runs 43.5 to 47.3% and 38.6 to 41.2%). In
  the second yardstick, written with the flag, step 202 is a near tie (its reference took the other token at about
  50%) and nothing changes a confident token either way. With the cache fixed or the swaps off the two paths give the
  same bits. So the change comes from which experts the card holds at that step, which the faster CPU moves the same
  way each run, not from the arithmetic; by the yardstick's letter it is not at the floor, and it is on one prompt.
- On the same text (the yardstick's forced answers, 1,342 to 3,749-token prompts, `--tail-skip 0`) `--cpu-multi`
  wrote 65.3 to 67.2 tok/s (66.2 on average, 6 runs) where the old path wrote 62.5 to 64.1 (63.3): x1.046.

**Speed.** Old (kv-q8 at db6035dc) and new (this branch) in turns, the daily flags, `STRATA_CPU_STATS=1` for the new
build:

| Prompt | Old: tok/s; ms a window | This build without the flag | `--cpu-multi` | CPU experts: GB/s, s a run (without -> with the flag) |
| --- | --- | --- | --- | --- |
| 1,976 tokens, 300 written, three rounds | 74.4, 73.0, 76.3 (74.6); 30.2, 28.2, 29.9 (29.4) | 74.4, 76.5, 76.0; 28.1, 29.8, 30.5 | **78.0, 78.9, 77.8 (78.2); 28.4, 28.1, 28.2 (28.2)** | 35.2, 35.3, 34.6 -> 36.8, 36.6, 36.9; 1.92 -> 1.71 s |
| 139,056 tokens, 400 written, four rounds | 52.2, 52.7, 51.4, 52.0 (52.1); 43.2, 42.8, 44.7, 46.5 (44.3) | 50.6; 45.3 (one run) | 54.3, 47.6, 49.7, 51.3 (50.7); 41.7, 42.8, 46.2, 44.9 (43.9) | 35.2 -> 41.8, 35.5, 36.9, 37.5; 4.72 -> 3.93, 4.76, 4.74, 4.51 s |

The agent benchmark (`test_scripts/agent_bench.py rounds 2`, step 7's four conversations, prompts up to 14,268
tokens), this build with `--suffix-drafts 256` without and with `--cpu-multi`, two runs each in turns:

| Conversation | tok/s without (each run) | with `--cpu-multi` | ms a window | Guesses right a window |
| --- | --- | --- | ---: | ---: |
| edit (15 answers) | 84.6 (83.1, 86.1) | 87.1 (87.2, 87.0) | 43.2 -> 46.3 | 2.65 -> 3.04 |
| review (2) | 81.8 (78.5, 85.2) | 83.9 (85.8, 82.1) | 39.7 -> 42.8 | 2.25 -> 2.59 |
| redo (14) | 97.0 (95.9, 98.0) | 103.1 (103.8, 102.4) | 61.8 -> 59.9 | 4.98 -> 5.17 |
| chat (4) | 68.6 (67.7, 69.5) | **71.9 (72.1, 71.7)** | **28.7 -> 26.8** | 0.97 -> 0.93 |
| all 35 answers | 84.2 (82.3, 86.2) | **87.3 (87.8, 86.8)** | 41.4 -> 41.5 | 2.49 -> 2.63 |

The chat is the cleanest of the four: its guesses are as often right either way, and its windows took 7% less time.
In the agent's conversations more guesses came out right with the flag (longer windows, so more time a window), which
is the answers' text moving, not the flag.

- **After 2k: x1.05** (78.2 against 74.6 tok/s, 4% less time a window), steady over three rounds; the CPU's experts
  read 5% faster (36.6 to 36.9 against 34.6 to 35.3 GB/s).
- **After 139k: no gain that shows above the spread** (50.7 against 52.1 tok/s, 43.9 against 44.3 ms a window; one
  run each way wrote other text with more or fewer guesses right). The CPU's experts read faster (35.5 to 41.8 GB/s;
  40.6 in a run of an earlier build of the branch; against 34.1 and 35.2) and took 22.3 to 27.3 ms a window against
  27.1 and 28.6, 45.7 to 53.8 us a distinct expert against 54.3 and 56.1. Many windows there go through the layers in
  two halves (the engine times both ways and takes the faster: 60 to 72 CPU calls a window for 41 layers, the fastest
  run having the fewest), and a call has 1.2 uses an expert on average: little to share, and the wider down tasks are
  what is left.

**Tried and not kept.**

- *The next layer's experts read into the caches while the card runs that layer's head* (the CPU is idle about 40% of
  an answer's time). A layer's experts are known only from its router, so they were guessed from the same layer's
  last turns (a weight of 0.7 a turn). From a log of the routing: with 8 guesses a layer the guess held 24% of the
  CPU's experts after 2k (5.85 a layer and window) and 27% after 139k (11.2), 38% of the guesses right; the last
  turn's set alone held 22% and 34%. The workers read the guesses in 64 KB pieces and stopped at the card's flag for
  the next router. At 37k, two rounds: ms a window 30.2, 30.4 without, 29.8, 30.3 with 6 guesses, 31.0, 30.8 with 10;
  the CPU's time an expert 50.9, 55.6 / 49.4, 52.8 / 50.6, 53.7 us: inside the spread. The bound, in the bench: with
  all of a call's experts in the caches beforehand a window of 1 token took 11.2 ms against 15.5 (3 of its 8 experts:
  12.7). A guess from the next layer's router on this layer's input might do better; not tried. Not committed (the
  patch is in the session's scratchpad).
- *A repacked copy of the experts for the CPU, rows interleaved for AVX2 as ik_llama.cpp's `-rtr`, in 2 MB pages:*
  not built into the engine. `--cpu-multi` already reads at the plain read's speed with 4 KB pages in the bench (42-43
  GB/s at 1 to 4 tokens), so a layout made for the arithmetic has nothing left to win; only larger pages could raise
  the ceiling, and they did not (below). A plain copy of all the experts (18.68 GiB, made in 1.2 s) in the bench's own 4 KB pages read as fast
  as the mapped file (`--copy normal`, two rounds in turns, windows of 1, 2 and 4 tokens: 35.1 to 38.6 against 34.8 to
  38.4 GB/s, a slower and noisier hour of the machine than the runs above; the same bits by `--check`). A copy would
  take another 18.7 GiB of the 59.9 GB Windows sees (44.3 GB free by Windows' count with no engine running; the
  engine's own RAM and up to 12 GiB of parked conversations come out of that, and the GGUF's 22.7 GB in the file
  cache would be pushed out), and 2 MB pages cannot be paged out.

**2 MB pages (2026-10-19, after a restart).** The user gave their account the "Lock pages in memory"
right, in effect after signing in again. `poly_cpu_experts_bench` asks for the privilege (AdjustTokenPrivileges) and
for 2 MB pages (VirtualAlloc with MEM_LARGE_PAGES), falls back to 4 KB pages when either fails and says which pages
it got and why (before the restart it said "in 4 KB pages, as the large ones were not had: the account does not hold
SeLockMemoryPrivilege"). After the restart, nothing else running, 47.6 GB free, the card idle; every large copy said
"in 2048 KB pages" (18.68 GiB, allocated and copied in 1.1 to 1.2 s):

| Run, 8 threads | 4 KB pages | 2 MB pages |
| --- | --- | --- |
| Plain read of a 2 GiB buffer, the two in the same run, three runs | 38.6, 38.5, 38.3 GB/s | 35.9, 37.0, 38.3 GB/s |
| `--multi --copy normal` / `--copy large`, three rounds in turns, windows of 1 / 2 / 4 / 8 tokens | 31.9-38.4 / 37.3-38.2 / 33.5-38.4 / 36.7-37.6 GB/s | 30.1-38.9 / 31.1-38.8 / 33.7-38.7 / 31.5-38.0 GB/s |
| The best of the three rounds | 38.4 / 38.2 / 38.4 / 37.6 | 38.9 / 38.8 / 38.7 / 38.0 |

- `--copy large --check`: 0 of 12,595,200 values differ from the plain path's.
- **2 MB pages do not read measurably faster here.** The best rounds are 0.8 to 1.6% apart, and each kind had rounds
  that fell to 30-33 GB/s (the hour after a restart, Windows busy beside it); the plain read was no faster either, so
  the 4 KB pages' address translation is not what holds these reads back. So no engine option for
  the CPU's experts in 2 MB pages was built: it would lock 18.7 GiB that cannot be paged out, for nothing measurable.
  The whole machine read 38-39 GB/s on this day, against 42-43 in the runs above.

**Not measured or not covered:** the server and the Gateway (the engine on its own, as before); thinking on;
`--cpu-share`'s CPU experts in a prompt batch (they go through the same code; these runs' prompts went through the
card); other CPUs (Intel, AVX-512, other cache sizes) and other models' K-quant experts; Linux and GCC (the files
take `-mavx2 -mfma -mf16c` there; not built here), HIP and SYCL (host code only, not built). The I-quant, Q4_0, Q8_0
and MXFP4 experts of other packs take the old path.

**Recommendation.** Its arithmetic is the old path's to the bit and it takes no RAM, so it can be switched on: 4 to
5% more after short and medium prompts (2k, the yardstick's same text, the agent benchmark); after a long one the
CPU's part is faster but the answer is not measurably so. What it moves in the answers is what a cache filled at
another pace moves, with the one place in the yardstick noted above. The remaining gap in the engine is a call's
fixed costs (four hand-offs to the workers a layer and window; after 139k a call took 344 to 378 us on average for
12 to 15 MB, which a plain read moves in 288 to 364 us) and the halves' calls with one use an expert. To use it, add
`"--cpu-multi"` to the args of `strata-qwen36-ud-q4_k_m.json` and run a build of this branch. Not deployed by this
session.

**Checked again after the merge, and switched on (2026-10-19, kv-q8 fast-forwarded to 7d9924fd, built in
`build-poly`).**

- Tests: `poly_cpu_kernels_test` ("ok"), `poly_workers_test` (4,000 checks), `poly_attend_split_test` and
  `poly_expert_list_test` pass.
- `test_scripts/run_serve.py` after the 1,976-token prompt, the installed step-7 engine and this build with
  `--cpu-multi` in turns, three rounds, the daily flags: 75.8, 74.1, 67.2 against 75.9, 75.5, 69.7 tok/s (72.4 against
  73.7 on average); ms a window 30.6, 30.6, 31.1 against 30.5, 29.1, 32.0.
- The agent benchmark, new, old, new: all 35 answers 92.0 and 87.5 against 88.8 tok/s; edit 92.8 and 91.9 against
  90.0, review 88.2 and 85.9 against 85.5, redo 112.9 and 94.1 against 100.1 (other text in each run), chat 70.7 and
  71.3 against 72.9.
- `test_scripts/quality.py` with the flag, 1,500 steps: top-1 changed 0.60% (the floor 0.40%), none the reference
  held at 60% or more, mean KL 0.00113 (0.00087), PPL 1.1756 (1.1747).
- **Here the gain is 1 to 2% and inside the spread** (the session measured 4 to 5%). Switched on all the same: the
  arithmetic is the old path's to the bit, it takes no RAM, and no measurement here put it below the old path on
  average. Installed over `engine-poly\strata-poly-kvq8.exe` (the step-7 build and config kept as
  `*.bak-20261019-cpumulti`) and `--cpu-multi` added to `strata-qwen36-ud-q4_k_m.json`.
- Through the server (`test_scripts/out/qwen-server-check.json`, a copy of the profile: the pack's file stayed at
  08:45): a short code answer 74.0 and 80.5 tok/s, a 600-token file rewrite 95.4. The first answer after a cold start
  of the PC came at 27.3 tok/s with its first token after 7.4 s: the model's file was not in the file cache yet, and
  the experts came from the SSD while the engine's mapper read them (the engine loaded in 9.9 s).
- 2 MB pages stay out (above): no faster here. The "Lock pages in memory" right stays granted to the account; it does
  nothing until a program asks for locked memory, and the engine asks for none.

## 9. The attention cache in 4 bits, for a card too small for the context: `--kv-q4` (2026-10-20, branch `poly/kv-q4`; measured by the session that wrote it)

Steps 1 to 8 made writing faster on this card. This step is for a card too small for the context its user needs (a
4 GB gaming card, or this laptop past 144K): an attention cache of fewer bytes a token, so that the context fits
where `--kv-q8` does not. It rounds the cache, so it changes answers; it is not offered for speed (the lossy knobs
for speed were turned down in step 6), and the question here is what it costs for the context it buys. Opt-in; no
default and no config was changed.

**What it does** (commit efc0ace5: `src/poly/kernels.cu`, `include/strata/poly/kernels.hpp`, `src/poly/qwen35.cpp/.hpp`,
`src/poly/engine.cpp/.hpp`, `src/poly/main.cpp`; Qwen3.5 / 3.6 only, as `--kv-q8`):

- `--kv-q4`: the values in Q4_0, as ggml's `quantize_row_q4_0` makes it (an fp16 scale a 32 values: the value farthest
  from zero over -8; a 4-bit code, min(15, trunc(x / scale + 8.5)), read back as (code - 8) * scale), and the keys in
  Q8_0 as `--kv-q8` has them. `--kv-q4-keys q4`: the keys in Q4_0 too. The two layouts the brief named: KIVI and
  KVQuant found the keys the more sensitive half.
- Bytes a token for Qwen3.6, whose 10 attention layers and draft block have 2 KV heads of 256 values each (11 x 2
  rows of 512 values):

  | Cache | Bytes a token | Of fp16's |
  | --- | ---: | ---: |
  | fp16 (no flag) | 22,528 | 100% |
  | `--kv-q8` | 11,968 | 53% |
  | `--kv-q4` (keys Q8_0, values Q4_0) | 9,152 | 41% |
  | `--kv-q4-keys q4` (keys and values Q4_0) | 6,336 | 28% |

  (The brief put both in Q4_0 at about 9.4 KB; it is 6.2 KB, 4.5 bits a value.)
- A row is its codes, eight to a 32-bit word in the order 0, 2, 4, 6, 1, 3, 5, 7, then its scales: `(word >> 4j) &
  0x000F000F` OR 0x6400 is the pair of values 2j and 2j + 1 as two halves of 1024 + code, so that `--attn-split`'s
  reader (`Q4Rows::halves16()`) turns 16 codes into the products' halves with a shift, a mask, a subtraction and a
  product each pair. A code goes into those products as (code - 8) * scale rounded to a half, as a Q8_0 code does with
  `--kv-q8`; the other kernels sum floats of the exact values.
- Every attention path the daily config uses reads it: an answer's attention (the old kernels and `--attn-split`), a
  prompt batch's (`attend_batch_q4()`: a block of rows to fp16 before cuBLAS's products, as `--kv-q8`'s),
  `--elastic-prefill`'s wider reads (the same batch path), the draft block (one more attention layer) and parked
  conversations (`save_card_rows()` / `load_card_rows()` go cache by cache, since the keys' and the values' rows now
  differ in size). The kernels take the keys' and the values' reader as two types; with one type they are the same
  code as before.
- `--tokens @FILE` and `--follow @FILE`: the ids from a file, for the yardstick's long prompts (below).

**Checks.**

- `poly_kv_q4_test` (new, needs a card; build target of the same name): `store_q4()` against ggml's Q4_0 on the host,
  code for code and scale for scale, on 4,800 blocks with awkward ones among them (zeros, a tie of + and - at the
  largest, one far value): 0 differ, and the values read back are 8.2% off their floats (RMS).
  Then `attend_q4()` (the old kernels and split) and `attend_batch_q4()` for both layouts, in Qwen3.6's shape (16
  heads of 256, 2 groups, 20,000 rows) and one of 128-value heads, against the same attention in doubles over the
  values the rows give back: the old kernels within 1.4e-6, split and the batch within 2.5e-3 of results up to 3.1, a
  token alone in split the same bits as among 2 or 7 others. `poly_attend_split_test` still passes.
- One call of the attention (`poly_kv_q4_test --time`), the position on the card as an answer's recorded layers run:

  | Position, tokens | `--kv-q8` split | `--kv-q4` split | `--kv-q4-keys q4` split |
  | --- | ---: | ---: | ---: |
  | 37,433, 1 | 167 us (244 GB/s) | 138 us (226 GB/s) | 113 us (192 GB/s) |
  | 37,433, 4 | 257 us | 216 us | 206 us |
  | 139,056, 1 | 550 us (275 GB/s) | 453 us (256 GB/s) | 356 us (225 GB/s) |
  | 139,056, 4 | 795 us | 763 us | 717 us |
  | 139,056, 8 | 1,538 us | 1,443 us | 1,442 us |

  One token reads the smaller cache faster (17 to 35% less time); with 4 and 8 tokens a window the kernel's products
  take more of the time than the cache, and the gain is 4 to 20%.
- **The default path** (no `--kv-q4`): this build against the installed step-8 engine (kv-q8 at 7d9924fd, the same
  engine source as this branch's base), `test_scripts/quality.py ref` with the expert cache pinned (`--tail-skip 0
  --expert-swaps 0 --vram-reserve-mib 1024`), with `--kv-q8` and with the fp16 cache, two runs of each build: the
  second runs of the two builds gave the same top-20 probabilities byte for byte at all 1,500 steps, with either cache.
  The first runs differed from them on some prompts, from step 7 to 30 on, and each build's first run differed from
  its own second run at the same steps: the runs' timing, not the change.
- Parked conversations (a script of the session's, the engine on its own): conversation A (the explanation prompt,
  1,985 tokens, 64 written), then B (1,342 tokens), which parks A, then A's prompt with 199 more tokens after it, which
  restores A's 1,984 rows and checkpoint from the conversation cache and reads the rest; against a second engine that
  kept A live and was given the same follow-up. With `--window 1`, the expert cache pinned and `--cpu-share 0` (with
  the CPU's share of a prompt batch set by timing, two runs of the live sequence wrote different follow-ups, 40 of 64
  tokens the same, and the installed engine's parked and live ones differed as well): the same 64 tokens with
  `--kv-q8`, `--kv-q4` and `--kv-q4-keys q4` (A parked in 87.4, 82.4 and 77.3 MB).

**The yardstick at long contexts.** `test_scripts/quality.py --long` (new): the reference is the fp16 cache, and a
setting follows the reference's greedy answers (`--follow`) and prints its top 20 at every step, as in step 6. Three
prompts, 500 steps each: `prompt-code-2k.ids` (1,976 tokens), `prompt-engine-37k.ids` (37,433) and `make_prompt.py
100000` (100,056). They are longer than a command line holds, so the engine reads them from files (`--tokens @FILE`,
`--follow @FILE`). Every setting runs with `--max-context 147456 --attn-split --threads 8 --graph-experts --tail-skip
0` and `--no-draft --prompt-batch 256 --elastic-prefill 0`: with the draft block's rows and batches of 512, the fp16
cache did not fit the card at 100K (no expert was left, and Windows put the card's memory in system RAM: the first
try was stopped after 13 minutes); without them it read 100K at 518 tok/s, with no expert left in VRAM. The draft
block only guesses, so the model's probabilities are the same sums without it, and the width of the prompt's calls,
which moves them, is 256 for every setting. While these runs went, the engine's GPU memory in system RAM (Windows'
GPU Process Memory counters) stayed at its pinned buffers' 1.3 to 1.8 GB. Two runs of each setting, the settings in
turns:

| Setting | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL of the reference answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 again (the floor) | 0.60% | 0 | 0.00057 | 0.012 | 1.2507 (the reference: 1.2497) |
| `--kv-q8` | 2.13%, 2.33% | 0, 0 | 0.00363, 0.00380 | 0.041, 0.042 | 1.2538, 1.2544 |
| `--kv-q4` | 3.27%, 3.27% | **4, 3** | 0.00783, 0.00791 | 0.094, 0.096 | 1.2558, 1.2561 |
| `--kv-q4-keys q4` | 4.20%, 4.00% | **4, 3** | 0.01271, 0.01212 | 0.135, 0.116 | 1.2641, 1.2636 |

By the prompt's length (the two runs' mean; top-1 changed, of them 60% or more, mean KL):

| Setting | 1,976 tokens | 37,433 tokens | 100,056 tokens |
| --- | --- | --- | --- |
| fp16 again | 0.0%, 0, 0.00015 | 1.8%, 0, 0.00155 | 0.0%, 0, 0.00000 |
| `--kv-q8` | 2.6%, 0, 0.00379 | 2.2%, 0, 0.00359 | 1.9%, 0, 0.00377 |
| `--kv-q4` | 3.3%, 2, 0.00792 | 3.5%, 1.5, 0.00811 | 3.0%, 0, 0.00760 |
| `--kv-q4-keys q4` | 4.2%, 1, 0.01234 | 3.7%, 2, 0.01189 | 4.4%, 0.5, 0.01303 |

At 100K the floor is 0: no expert is left in VRAM there, so every expert runs on the CPU in every run, and two runs
give the same bits.

The same on the five agent prompts of step 6 (1,342 to 3,749 tokens, 300 steps each), with the daily flags of
`quality.py` (the draft block, batches of 512, `--elastic-prefill 1024`), a reference of their own with the fp16
cache, one run a setting:

| Setting | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 again (the floor) | 0.67% | 0 | 0.00074 | 0.012 | 1.1662 (the reference: 1.1656) |
| `--kv-q8` | 1.20% | 1 | 0.00246 | 0.029 | 1.1691 |
| `--kv-q4` | 1.87% | 1 | 0.00399 | 0.046 | 1.1700 |
| `--kv-q4-keys q4` | 2.73% | 3 | 0.00899 | 0.106 | 1.1758 |

**The tokens the reference was sure of**, every one in the 4,500 steps of each setting (the reference's probability
-> the setting's top token and its probability):

- `--kv-q8`: once, in the explanation of `guesses.hpp`: `` ` >` `` 68% -> `` ` >=` `` 77%.
- `--kv-q4`: 8 times. Prose about the code: `.` 62% -> ` to` 56%; `` ` ` `` 62% -> ` a` 60% (both runs, the 2K
  prompt); ` pointer` 62% -> ` is` 50%; ` are` 61% -> ` will` 55% and 58% (37K); in the explanation of `guesses.hpp`
  `` ` /` `` 68% -> `` ` *` `` 49% (an operator in a formula).
- `--kv-q4-keys q4`: 10 times. `` `, `` 65% -> `` `) `` 53% (both runs); ` iter` 65% -> ` first` 48%; ` pointer` 62% ->
  ` is` 56% and 54%; ` Expert` 65% -> ` Adaptive` 48% (100K); `in` 63% -> `out` 50% (a name in code); in the
  explanation of `guesses.hpp` ` used` 60% -> ` asked` 44%, `` ` /` `` 68% -> `` ` *` `` **81%**, `` ` >` `` 68% ->
  `` ` >=` `` 56%.

What the numbers say:

- **`--kv-q8` is not free either**, which had not been measured: against the fp16 cache it moves the probabilities 3
  to 7 times as far as a second fp16 run (a mean KL of 0.0025 to 0.0038), about half as far as step 6's `--tail-skip 6`
  (0.0060), and it changed one confident token in 4,500 steps.
- **`--kv-q4` moves them 1.6 to 2.1 times as far as `--kv-q8`** (0.0040 to 0.0079) and changed 8 confident tokens in
  4,500 steps, 0.18%; **`--kv-q4-keys q4` 3.3 to 3.7 times** (0.0090 to 0.0127), and changed 10. Every confident change
  of the long prompts was at 61 to 65% in the reference; one of the agent prompts' was a token the 4-bit keys were 81%
  sure of instead, `*` for `/` in a formula.
- **The cost does not grow with the context**: the same at 2K, 37K and 100K for each format. A longer context has
  more rows to average over, and the rounding's errors do not add up across them here.
- **Here the keys are about as sensitive as the values**: values 8 -> 4 bits (`--kv-q8` -> `--kv-q4`) add 0.0042 of KL
  for 2,816 bytes a token, keys 8 -> 4 bits (`--kv-q4` -> `--kv-q4-keys q4`) 0.0045 for the same bytes; per byte saved
  the two layouts cost the same. So both are kept: `--kv-q4` (keys in Q8_0) costs a half to two thirds of what
  `--kv-q4-keys q4` costs and fits 1.31 times `--kv-q8`'s context, `--kv-q4-keys q4` 1.89 times. Qwen3.6 norms each key
  head (`attn_k_norm`) before the rotary embedding, which may be why its keys are not the outliers KIVI and KVQuant
  found elsewhere (not measured).

**Speed** (`test_scripts/run_serve.py`, the daily flags `--threads 8 --attn-split --graph-experts --elastic-prefill
1024 --suffix-drafts 256 --cpu-multi`, `--max-context 147456 --prompt-batch 512 --tail-skip 6`, the three caches in
turns, two rounds in reversed order):

| Prompt | `--kv-q8`: tok/s; ms a window | `--kv-q4` | `--kv-q4-keys q4` |
| --- | --- | --- | --- |
| 37,433 tokens, 250 written | 61.4, 64.8; 35.9, 33.1 | 66.4, 61.1; 32.9, 33.1 | 58.8, 61.9; 33.4, 34.7 |
| 139,056 tokens, 400 written | 46.6, 46.5; 50.0, 47.1 | **51.4, 53.2; 41.7, 41.0** | **55.1, 56.8; 38.1, 38.4** |

Reading the 37K prompt took 36.6 to 37.3 s with each; the 139K one 250.9 and 247.7 s with `--kv-q8`, 235.3 and 234.6
with `--kv-q4`, 227.6 and 226.6 with `--kv-q4-keys q4`.

- **After 37K: no change** beyond the spread. An answer's windows had 2.0 to 2.3 tokens on average here, and with
  more than one token the attention's time is its products' more than the cache's bytes (the kernel table above); the
  expert cache gave 50 to 53% of the experts with each.
- **After 139K: x1.12 and x1.20** (tokens/s; ms a window 48.6 -> 41.4 and 38.3). Not the attention: the expert cache.
  With `--kv-q8` the cache of 139K tokens leaves the card 12% of the experts an answer meets (12.3% and 11.7%), with
  `--kv-q4` 30% (29.8, 30.8), with `--kv-q4-keys q4` 42% (42.5, 42.1): the smaller caches leave 0.4 and 0.8 GB more VRAM
  to the experts. The prompt is read 6 and 9% faster for the same reason.
- That is a speed bought with the answers, which this PC turned down in step 6; it is noted, not proposed.

**How long a context fits the 6 GB card** (`test_scripts/fit_run.py`, new: a prompt that fills the context, 256 tokens
written after it, then the experts the expert cache still held; the daily flags):

| Cache, context | Prompt | Read in | Writing after it | Experts in VRAM after it (at the start) |
| --- | ---: | ---: | ---: | ---: |
| fp16, 72K (`--max-context 73728`) | 73,184 tokens | 106.0 s | 47.8 tok/s, 46.0 ms a window | 141 (964) |
| `--kv-q8`, 144K (147,456: the daily config) | 146,912 | 269.5 s | 43.1 tok/s, 50.6 ms | 35 (962) |
| `--kv-q4`, 184K (188,416) | 187,872 | 393.8 s | 47.0 tok/s, 45.6 ms | 105 (977) |
| `--kv-q4-keys q4`, 256K (262,144: all the model was trained for) | 261,600 | 702.7 s | 43.9 tok/s, 45.0 ms | 140 (985) |

The GPU memory in system RAM stayed at the pinned buffers' 1.76 to 1.81 GB in all four: nothing was paged out. As the
bytes a token go, `--kv-q4` would keep `--kv-q8`'s 35 experts at about 200K, and `--kv-q4-keys q4` holds the model's
whole context with more to spare than `--kv-q8` has at 144K. The 184K and 256K prompts take 6.6 and 11.7 minutes to
read the first time (a conversation that goes on is read from its last checkpoint).

**The 4 GB card, simulated.** `test_scripts/vram_hold.py` (new) holds VRAM in a second process with `cudaMalloc`
through the CUDA runtime of the `.venv` (ctypes), in pieces of 64 MiB each written once and checked against the card's
free VRAM, so that what it holds is VRAM, not system RAM; it stops short where less is free than a piece and 128 MiB,
rather than let the driver put the rest in system RAM. It frees what it holds on Ctrl+C, Ctrl+Break and at the end of
`--seconds N`, and the driver frees a process's VRAM when it ends in any way. `--card MIB` holds what makes the card
that size.

With 2,048 MiB held, CUDA reported 3,082 MiB free of 6,143 to the engine (5,130 without: Windows' desktop and the
driver take about 1 GB of this laptop's card before any program does), about what a 4 GB card leaves free once the
desktop runs on it. Qwen3.6 UD-Q4_K_M, the daily flags, a prompt that fills the context and 256 tokens written:

| Context, cache | Loaded with | Prompt read | Writing | GPU memory in system RAM |
| --- | --- | ---: | ---: | ---: |
| 32K, `--kv-q4` | no expert in VRAM (the dense weights only) | 39.5 s | 55.4 tok/s, 39.3 ms a window | 1,442 MB (the pinned buffers) |
| 32K, `--kv-q4-keys q4` | the same | 39.2 s | 53.5 tok/s, 39.4 ms | 1,378 MB |
| 32K, `--kv-q8` | the same | 39.2 s | 50.0 tok/s, 39.9 ms | 1,442 MB |
| 32K, fp16 | the same | | stopped: "graph experts: the card gave up waiting for the host" | |
| 64K, `--kv-q4` | the same | 91.5 s | 31.0 tok/s, 58.0 ms | 1,884 MB |
| 64K, `--kv-q8` | the same | 93.1 s | 19.1 tok/s, 99.9 ms | 2,058 MB |

- **It works as a 4 GB card**: the engine sized itself to what was free, read every prompt in calls of 512 (the wider
  calls of `--elastic-prefill` found no VRAM to borrow), and left 0 MiB free at the end of each run.
- **At 32K the 8-bit cache fits as well** (one run each, 10% apart in writing speed, where two runs of one cache were 5
  to 8% apart at 37K on the whole card). So a 4 GB card does not need `--kv-q4` at 32K; setup's estimate, which says
  such a card holds 8K with `--kv-q8` and nothing longer, is too low here and is to be fitted from the 4 GB
  measurements.
- **At 64K neither fits**: the GPU memory in system RAM grew by 0.4 GB (`--kv-q4`) and 0.6 GB (`--kv-q8`), Windows
  paging the card's memory, and writing slowed to 31.0 and 19.1 tok/s. The 4-bit cache was slowed less.
- Ctrl+Break freed the 2,048 MiB at once (5,130 MiB free again, exit code 0), and so did ending the holder's process.
  The holder took no system RAM beyond its Python process.
- Not run here: the UD-Q3_K_M preset (its file is in `D:\FastStrata-data\models\qwen36-UD-Q3_K_M\` for the session
  that measures the 4 GB card), contexts between 32K and 64K, a second run of each.

**Setup** (`poly_kv_plan()`, the place marked `FASTSTRATA KV-Q4`): the cache of the most bits that fits the context
asked for by setup's estimate: fp16, then `--kv-q8`, then `--kv-q8 --prompt-batch 512`, then `--kv-q4` (with batches
of 512), then `--kv-q4-keys q4`. Where it takes a 4-bit cache it says so, with what it costs from the tables above,
and asks (`--yes` takes it; no keeps `--kv-q8` and the warning that the context does not fit). The 8-bit cache's
question now says what it costs too. The estimate is the one `--kv-q8` was fitted with (the VRAM a preset takes beside
its experts, measured on an RTX 5090, and the rows past 32K at the cache's size), so it gives this laptop UD-Q4_K_M
`--kv-q4` past 146K up to 170K, and `--kv-q4-keys q4` up to 207K. It is conservative for the 4-bit caches: by the
fit runs above a token takes about its cache's bytes in VRAM on this card (the experts given up were within 6% of the
cache's bytes in all four), where the estimate counts 4 KB more a token, fitted so that `--kv-q8` stops at 144K; so
from 171K to about 195K it offers `--kv-q4-keys q4` where `--kv-q4` fitted (184K with 105 experts left). A 4 GB card
gets `--kv-q8 --prompt-batch 512` at 8K and nothing that fits by the estimate at 16K or more, where it offers the 4-bit
cache with the warning, while the simulation above ran 32K with `--kv-q8`. The estimate is to be fitted again from a
4 GB card's measurements, and with them the 4-bit caches' slope. New cases in
`tools/test_setup_speedups.py`: the laptop past 144K, a 4 GB card, an 8 GB card that never needs it, an AMD card that
does not get it, the bytes each cache saves; all of `tools/test_setup_*.py` pass.

**Recommendation.**

- **Which layout:** both are kept, and they cost the same per byte saved. **`--kv-q4` (keys in Q8_0)** is the one to
  take first: it costs 1.6 to 2.1 times what `--kv-q8` costs and fits 1.31 times its context. `--kv-q4-keys q4` costs
  3.3 to 3.7 times `--kv-q8` and fits 1.89 times its context; it is for where `--kv-q4` does not fit.
- **On this laptop (6 GB):** keep `--kv-q8` at 144K, as the daily config has it. `--kv-q4` is worth its cost only for a
  context of 145K to about 195K (184K measured, with 105 experts left in VRAM), `--kv-q4-keys q4` only past that (the
  model's whole 256K measured, 140 experts left). It also writes 12 to 20% faster after 139K, but that is speed bought
  with the answers.
- **On a 4 GB card:** at 32K the 8-bit cache fitted the simulated card as well, so the 4-bit cache is not needed
  there; whether it buys anything between 32K and 64K (where neither fitted) is for the 4 GB measurements. On cards of
  8 GB and more: not needed (setup's estimate fits `--kv-q8` to 256K on 8 GB).
- **Plainly, what it costs:** against the 16-bit cache, `--kv-q4` changed a token that cache was 60% or more sure of
  8 times in 4,500 steps of answers, about once in 560 tokens written; `--kv-q8` once in 4,500. Every such change on
  the long prompts was at 61 to 65%, but one of the agent prompts' was an operator in a formula (`*` for `/`), and with
  `--kv-q4-keys q4` a name in code (`out` for `in`). For someone who turns down settings that change confident
  tokens, it is a setting to take only when the context does not fit otherwise; setup gives it only then, and says so.
- Also new here: **`--kv-q8` itself is lossy** by the same yardstick, half of `--tail-skip 6`'s KL (0.0025 to 0.0038
  against 0.0060) and one confident change in 4,500 steps. The daily config needs it for 144K; at 72K or less the
  16-bit cache fits this card.

Not measured: a task benchmark (HumanEval, a tool call's success) with either layout; thinking on; sampled answers;
contexts past 100K in the yardstick (the fp16 reference does not fit the card there); Ornith 1.5; a real 4 GB card.
Not built: HIP and SYCL. The readers are in the file the HIP build compiles too (the split kernel is CUDA only), and
`store_q4()` takes the scale's value from a warp's ballot, whose width on AMD's 64-lane waves was not checked.

## 10. The four FastStrata presets, old against new, and a 4 GB card (2026-10-20, branch `claude/faststrata-numbers`; measured by the session that wrote it)

FastStrata keeps four presets of the strata-poly engine: Qwen3.6-35B-A3B UD-Q4_K_M and UD-Q3_K_M, and Ornith 1.5
APEX-I-QUALITY and APEX-I-COMPACT. This step measures each of them on the engine this log started from and on today's,
in turns, and the cost in answers of each smaller file against its larger sibling, and runs them on a simulated 4 GB
card. No engine, no config and no expert profile was changed.

**The two engines.**

- *Old*, "PolyStrata with the Q8 cache added": the user's build of 2026-10-17, from before step 1 (kept as
  `engine-poly\strata-poly-kvq8.exe.bak-20261018-attnsplit`, run from a copy named `.exe`), with its daily flags of
  then: `--max-context 147456 --kv-q8 --prompt-batch 512 --tail-skip 6 --conversation-cache-mib 8192` and the default
  threads (16, every logical CPU).
- *New*, FastStrata: `build-poly\strata-poly.exe`, built from kv-q8 at 150beb0b (steps 1 to 9), with today's daily
  flags: `--max-context 147456 --kv-q8 --prompt-batch 512 --tail-skip 6 --threads 8 --attn-split --graph-experts
  --elastic-prefill 1024 --suffix-drafts 256 --cpu-multi`.
- Ornith 1.5 runs without `--tail-skip` on both: its tail skip was never measured, and setup gives Ornith none.

**How it was measured.** `test_scripts/faststrata_runs.py` (new) runs everything and logs every run to
`test_scripts/out/faststrata/runs.jsonl`:

- `speed`: `test_scripts/run_serve.py` with the 1,976-token prompt (300 tokens written) and the 37,433-token one (250
  written), two rounds, the second in the reverse order of the first (2k old, 2k new, 37k old, 37k new, then back).
  `long`: the 139,056-token prompt of `test_scripts/make_prompt.py 139000`, 400 tokens written, one run each.
  `agent`: `test_scripts/agent_bench.py` (step 7's four conversations, 35 answers), old then new, and a second round
  new then old. The new engine's agent runs add the benchmark's conversation cache (`--conversation-cache-mib 12288
  --conversation-cache-slots 8`, as the user's config has), the old engine's its own `--conversation-cache-mib 8192`.
- `run_serve.py`, `fit_run.py` (`TAIL_SKIP`, 0 for no flag), `quality.py` and `agent_bench.py` (`MODEL`, `PROFILE`,
  `BASE_FLAGS` for the old build's own flags) were extended for this; every run copies the pack's expert profile
  (Qwen3.6's for both Qwen3.6 files, Ornith's for both Ornith files: the routing does not depend on the quantization).
- Before a preset's runs its file was read once into the file cache (5 to 19 s), so no run read its experts from the
  SSD. No other strata-poly ran during any run (checked before and after each one; the Gateway did not start one).
  The user's desktop ran beside: the Claude app, Task Manager and Teams took about 0.4 of a CPU core at rest, and
  44 to 49 GB of the 64.3 GB of RAM (59.9 GiB) were available with no engine running.
- **The prompts mean the same to Ornith:** its pack's `vocab.json`, `merges.txt` and `token_type.json` are Qwen3.6's
  byte for byte, with the same pre-tokenizer (`qwen35`); its chat template differs from the Qwen3.6 pack's in how it
  checks roles and writes tool arguments, but renders all 35 prompts of the agent benchmark to the same ids, and the
  2k and 37k prompts decode and encode back to the same ids with its tokenizer.

**The four files, and what FastStrata's options reach in them.**

| Preset | File | Routed experts: gate and up / down, layers | Other weights | Experts in VRAM at a start (6 GB) | `--cpu-multi` | `--graph-experts` |
| --- | ---: | --- | --- | ---: | ---: | --- |
| Qwen3.6 UD-Q4_K_M | 22.7 GB | Q4_K / Q5_K 38, Q4_K / Q6_K 3 | Q8_0 | 962 (1.7 GiB) | 41 of 41 layers | yes |
| Qwen3.6 UD-Q3_K_M | 17.1 GB | IQ3_XXS / IQ4_XS 37, IQ3_XXS / Q6_K 2, IQ4_XS / Q6_K 1, Q3_K / Q4_K 1 | Q8_0 | 1,341 (1.7 GiB) | 0 of 41 | **no** |
| Ornith 1.5 APEX-I-QUALITY | 23.7 GB | Q6_K 10, Q5_K 10, IQ4_XS 20, Q8_0 1 | Q6_K, Q8_0 | 1,080 (1.9 GiB) | 20 of 41 | yes |
| Ornith 1.5 APEX-I-COMPACT | 17.4 GB | Q3_K 30, Q4_K 10, Q8_0 1 | Q4_K, Q6_K | 1,823 (2.4 GiB) | 10 of 41 | yes |

- `--cpu-multi` (step 8) has kernels for Q4_K, Q5_K and Q6_K; a layer whose experts are in another type takes the old
  path, the same bits either way. `--graph-experts` (step 4) needs every layer's experts in a type its list kernel
  reads (Q4_0, Q5_0, Q8_0, IQ4_NL, Q2_K to Q6_K, IQ4_XS). UD-Q3_K_M's IQ3_XXS is not one of them, so on that file the
  engine says `--graph-experts: this card or model does not take it; the layers run as without it`.
- So the Q3 preset gets steps 1, 3, 5 and 7 (8 threads, `--attn-split`, `--elastic-prefill`, `--suffix-drafts`), not
  steps 4 and 8. Both Ornith files have the draft block (`nextn_predict_layers` 1), as Qwen3.6's do.

**Writing and reading.** tok/s and ms a window as in the steps before (each run in brackets); reading is the prompt's
time as the engine reports it.

| Preset | Prompt | Old: tok/s; ms a window | New: tok/s; ms a window | Writing | Reading, old -> new |
| --- | --- | --- | --- | ---: | --- |
| Qwen3.6 UD-Q4_K_M | 1,976 tokens | 56.4 (52.5, 60.3); 38.0 | **71.8** (70.1, 73.4); 31.5 | x1.27 | 5.5 -> 3.7 s (x1.50) |
| | 37,433 tokens | 41.9 (42.1, 41.6); 47.8 | **66.9** (65.6, 68.2); 32.5 | x1.60 | 47.2 -> 36.4 s (x1.30) |
| | 139,056 tokens, one run | 24.7; 79.1 | **48.8**; 46.2 | x1.98 | 265.1 -> 248.2 s (x1.07) |
| Qwen3.6 UD-Q3_K_M | 1,976 tokens | 58.8 (57.8, 59.8); 35.4 | **66.2** (66.2, 66.3); 31.5 | x1.13 | 4.2 -> 2.8 s (x1.52) |
| | 37,433 tokens | 37.0 (31.8, 42.3); 54.1 | **58.6** (57.9, 59.4); 37.6 | x1.58 | 45.7 -> 34.8 s (x1.31) |
| | 139,056 tokens, one run | 26.4; 74.7 | **45.6**; 44.9 | x1.73 | 258.8 -> 241.2 s (x1.07) |
| Ornith 1.5 APEX-I-QUALITY | 1,976 tokens | 45.8 (44.1, 47.5); 31.0 | **51.0** (51.2, 50.9); 27.8 | x1.11 | 5.6 -> 4.1 s (x1.37) |
| | 37,433 tokens | 28.9 (31.1, 26.7); 50.5 | **39.6** (45.4, 33.8); 33.8 | x1.37 | 47.7 -> 36.7 s (x1.30) |
| | 139,056 tokens, one run | 21.5; 51.9 | **36.8**; 39.3 | x1.71 | 269.2 -> 236.9 s (x1.14) |
| Ornith 1.5 APEX-I-COMPACT | 1,976 tokens | 60.8 (58.4, 63.2); 29.0 | **63.1** (63.4, 62.9); 24.8 | x1.04 | 4.2 -> 2.8 s (x1.50) |
| | 37,433 tokens | 41.8 (42.6, 41.0); 28.4 | **56.2** (55.7, 56.7); 21.4 | x1.34 | 46.5 -> 35.2 s (x1.32) |
| | 139,056 tokens, one run | 24.6; 57.7 | **43.6**; 37.3 | x1.77 | 268.6 -> 224.6 s (x1.20) |

**The same text, the steadiest figure after short prompts.** Each engine with its daily flags wrote the reference
answers of the quality runs below (`faststrata_runs.py same`: `quality.py` with `--follow`; the five agent prompts of
1,342 to 3,749 tokens, 300 tokens each; the Qwen3.6 files follow UD-Q4_K_M's answers, the Ornith files
APEX-I-QUALITY's), two rounds in turns. Every run writes the same tokens and its guesses can come out right as
often, so the text no longer moves the speed:

| Preset | Old: tok/s, two runs | New: tok/s, two runs | New / old | Top-1 changed against the reference, old; new | Mean KL, old; new |
| --- | --- | --- | ---: | --- | --- |
| Qwen3.6 UD-Q4_K_M | 62.2, 62.3 | **72.1, 73.6** | **x1.17** | 1.73%, 2.13%; 1.40%, 1.47% | 0.0072, 0.0071; 0.0057, 0.0054 |
| Qwen3.6 UD-Q3_K_M | 67.4, 67.2 | **69.8, 68.9** | **x1.03** | 4.47%, 4.73%; 4.27%, 3.87% | 0.0234, 0.0236; 0.0238, 0.0236 |
| Ornith 1.5 APEX-I-QUALITY | 47.0, 45.7 | **52.2, 52.6** | **x1.13** | 2.80%, 3.33%; 1.44%, 1.82% | 0.0207, 0.0196; 0.0085, 0.0092 |
| Ornith 1.5 APEX-I-COMPACT | 57.8, 57.9 | **64.0, 63.2** | **x1.10** | 8.03%, 7.95%; 8.03%, 8.26% | 0.0866, 0.0884; 0.0895, 0.0904 |

- After short prompts FastStrata writes the same text x1.03 (Qwen3.6 UD-Q3_K_M) to x1.17 (UD-Q4_K_M) faster; the
  greedy 2k runs above, each engine writing its own text, gave x1.04 to x1.27.
- The new engine's answers are no further from the reference than the old one's: for Qwen3.6 UD-Q4_K_M a KL of 0.0055
  against 0.0071 (both with `--tail-skip 6`). The reference was written by the new engine, so the old one's figures
  also hold the two builds' other arithmetic (prompts read in calls of 512 against 2,048, the attention's products in
  halves with `--attn-split`); for APEX-I-QUALITY that is all of the difference (no tail skip in either), 0.020 against
  the new engine's 0.009, which is Ornith's floor (below).

What the numbers say:

- **The longer the prompt, the more FastStrata gives**, for every preset: writing x1.04 to x1.27 after 2k, x1.34 to
  x1.60 after 37k, x1.71 to x1.98 after 139k, where the old engine wrote 21.5 to 26.4 tok/s with each file. Reading
  is x1.30 to x1.32 faster at 37k for every preset (calls of 2,048 tokens, step 5) and x1.07 to x1.20 at 139k.
- **Qwen3.6 UD-Q4_K_M gains the most after short prompts** (x1.27 after 2k), being the one file that every step
  reaches. UD-Q3_K_M gains x1.13 there: no `--cpu-multi` and no `--graph-experts` on its IQ3_XXS experts.
- **On FastStrata the Q3 file is not faster than the Q4 one**, although 1,341 of its experts fit in VRAM against 962:
  66.2 against 71.8 tok/s after 2k, 58.6 against 66.9 after 37k, 45.6 against 48.8 after 139k. Its IQ3_XXS experts
  get neither step 4 nor step 8, and the CPU takes longer for each of them: on the yardstick's five prompts below, with
  7 to 9 points more of its experts served from VRAM (41 to 63% against 34 to 54%), its CPU experts took as long or
  longer a token (0.7 to 1.5 ms against 0.6 to 1.5, the engine's own count). It reads prompts faster (2.8 against 3.7 s
  at 2k, 34.8 against 36.4 at 37k). Q3 is for a PC with less RAM, not for speed.
- **Ornith's draft block is right less often**: 0.1 to 0.65 guesses right a window against 0.96 to 1.26 for Qwen3.6, and
  its tokens/s move a lot with the text (the old engine's two 2k runs of APEX-I-COMPACT got 69 and 166 guesses right in
  300 tokens). Its windows are mostly of one token, so its gain is the windows' time: 31.0 -> 27.8 ms (APEX-I-QUALITY)
  and 29.0 -> 24.8 ms (APEX-I-COMPACT) after 2k, 50.5 -> 33.8 and 28.4 -> 21.4 after 37k.
- One run at 139k each way: a second run of the same build moves by several percent (step 8 had 47.6 to 54.3 tok/s
  for one build there).

**The agent benchmark** (step 7's `test_scripts/agent_bench.py`: an OpenCode-like editing session of 15 answers with
prompts growing to 14,268 tokens, a review subagent of 2, the same task again in a new conversation, 14, and a chat of
4 as the control; one engine for all 35 answers, as a server sends them). Two rounds, old then new and new then old;
tok/s over a conversation's answers, the mean of the two runs:

| Preset | All 35 answers (each run) | edit | review | redo: the task again in a new conversation | chat: the control | Prompts read, s a run |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6 UD-Q4_K_M | 62.4 (63.1, 61.7) -> **82.8** (81.0, 84.6), **x1.33** | 62.6 -> 83.7 | 62.5 -> 82.8 | 65.3 -> **93.6**, x1.43 | 57.0 -> 68.2 | 120.0 -> 96.6 |
| Qwen3.6 UD-Q3_K_M | 68.4 (74.1, 62.8) -> **81.2** (85.8, 76.5), **x1.19** | 69.3 -> 80.8 | 62.8 -> 79.8 | 72.8 -> **91.5**, x1.26 | 63.3 -> 67.2 | 110.0 -> 87.2 |
| Ornith 1.5 APEX-I-QUALITY | 47.0 (50.7, 43.2) -> **61.8** (63.8, 59.7), **x1.32** | 48.0 -> 59.7 | 44.0 -> 56.2 | 47.9 -> **73.6**, x1.54 | 45.2 -> 53.0 | 128.9 -> 103.1 |
| Ornith 1.5 APEX-I-COMPACT | 60.4 (63.2, 57.6) -> **76.1** (78.5, 73.7), **x1.26** | 61.0 -> 74.6 | 58.5 -> 70.4 | 63.5 -> **89.4**, x1.41 | 55.8 -> 64.8 | 107.8 -> 85.0 |

- **x1.19 to x1.33 over the whole session**, and x1.26 to x1.54 where a new conversation repeats an earlier one's task:
  there the new engine's `--suffix-drafts` guesses from the first conversation, which the old engine's lookup cannot
  see across conversations (in *redo* the new engine's windows had 2.7 to 5.4 right guesses, the old one's 1.5 to 3.2).
- The chat, which has nothing to repeat, gains x1.06 to x1.20, the windows' time.
- The second round was slower than the first for both engines with three of the four files (Qwen3.6 UD-Q3_K_M: old 74.1
  -> 62.8, new 85.8 -> 76.5): runs of the whole session move 4 to 15% with the machine's state, which is why the two
  engines ran next to each other in each round. The new engine's figures for UD-Q4_K_M, 81.0 and 84.6, are 3 to 12%
  under step 7's and step 8's checks of nearly the same build and flags (87.2 to 92.0), on other days.
- The session was recorded with Qwen3.6 UD-Q4_K_M (step 7); the prompts are the same for every file, but the other
  files write other answers (Qwen3.6 UD-Q3_K_M 11 to 13 of the 35 as recorded, Ornith 4 to 6, UD-Q4_K_M 17 to 22), so
  each file is measured on its own text, and the files are not compared with each other here.

**What the smaller files cost in answers** (`test_scripts/quality.py`, step 6's yardstick: the five agent prompts, 300
steps each). The reference is the larger file with FastStrata's flags and no lossy knob (`--tail-skip 0 --suffix-drafts
256 --cpu-multi`), the smaller file follows its answers with the same flags; with `--tail-skip 6` too it is the preset as
it runs. The Ornith reference's answer to the tool prompt ended after 120 tokens, so Ornith has 1,320 steps a run.

| Qwen3.6, reference UD-Q4_K_M (PPL 1.1745) | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL | tok/s writing the same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_M again (the floor), two runs | 0.47%, 0.67% | 0, 0 | 0.00134, 0.00085 | 0.025, 0.016 | 1.1758, 1.1762 | 64.3, 64.4 |
| UD-Q4_K_M `--tail-skip 6` (the Q4 preset), one run | 1.40% | 0 | 0.00573 | 0.070 | 1.1797 | 73.1 |
| **UD-Q3_K_M**, two runs | 4.00%, 4.13% | **5, 5** | **0.02038, 0.02022** | 0.237, 0.221 | 1.1977, 1.1975 | 61.5, 63.3 |
| UD-Q3_K_M `--tail-skip 6` (the Q3 preset), two runs | 4.40%, 4.20% | 7, 5 | 0.02433, 0.02340 | 0.304, 0.304 | 1.2004, 1.1999 | 69.7, 69.9 |

| Ornith 1.5, reference APEX-I-QUALITY (PPL 1.1613) | Top-1 changed | Of them where the reference had 60% or more | Mean KL | KL p99 | PPL | tok/s writing the same text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| APEX-I-QUALITY again (the floor), two runs | 2.27%, 1.74% | 1, 4 | 0.01072, 0.00969 | 0.194, 0.192 | 1.1774, 1.1695 | 52.6, 52.3 |
| **APEX-I-COMPACT**, two runs | 7.73%, 7.65% | **26, 27** | **0.08646, 0.08879** | 1.037, 1.070 | 1.2768, 1.2790 | 63.9, 63.9 |

The tokens the reference was sure of (its probability -> the smaller file's top token and its probability):

- UD-Q3_K_M, the same five in both runs: a line break `\n` 74% -> `\n\n` 56% (the text before the tool call); ` tokens`
  74% -> ` of` 53% (the explanation); ` fast` 82% -> ` solid` 43% and 53%, `,` 63% -> `.` 52% and `,` 63% -> ` with` 47%
  and 43% (the article). With `--tail-skip 6` also, in both runs, one in code: `if (!b.exception` then `)` 61% -> `.load` 29%.
- APEX-I-COMPACT, 26 and 27, nearly all the same in both runs; among them code: `if (!b.err` then `)` 88% ->
  `.load` 34% and `.exchange` 38%; in the pytest file `fake_ctypes.c` then `_int` 70% -> `_w` 61%, `fake_ctypes` then
  `.c` 73% -> `.Win` 58%, `fake_ctypes_module` then `.Struct` 86% -> `.w` 54% and 78%, `fake_wintypes` then `.L` 63%
  -> `.H` 63%; in the explanation `tokens[` then `0` 63% -> `1` 68%; in prose ` too` 96% -> ` less` 81% and ` small`
  98% -> ` little` 51% and 65%.

What the numbers say:

- **UD-Q3_K_M costs a mean KL of 0.020** against UD-Q4_K_M: 3.5 times what the Q4 preset's own tail skip costs
  (0.0057), 15 to 24 times the floor, and more than step 9's 4-bit keys and values (0.009 to 0.013). It changed 5
  tokens the Q4 file was 60% or more sure of in 1,500 steps, once in 300 tokens, the same five in both runs and all in
  prose or punctuation; the perplexity of the Q4 file's answers rises 2.0%. With the tail skip, as the preset runs,
  0.024 and one changed token in code.
- **APEX-I-COMPACT costs 4.3 times as much as UD-Q3_K_M**: a mean KL of 0.087 against APEX-I-QUALITY, 26 or 27 sure
  tokens changed in 1,320 steps (once in 50 tokens), several of them names in code, and the perplexity up 10%. It puts
  the attention's and the shared expert's weights in Q4_K as well, where UD-Q3_K_M keeps them in Q8_0 (the table of
  files above).
- **Ornith's floor is nine times Qwen3.6's** (a KL of 0.010 against 0.0011, with 1 and 4 sure changes, one of a line
  break at 94%): two runs of the same file move its answers more. The yardstick tells less apart for Ornith.
- On the same text the smaller Qwen3.6 file is not faster (61.5 and 63.3 against 64.3 and 64.4 tok/s without the tail
  skip, 69.7 and 69.9 against 73.1 with it); APEX-I-COMPACT is x1.22 faster than APEX-I-QUALITY (63.9 against 52.3 and
  52.6).

**A 4 GB card, simulated** (`faststrata_runs.py fit`: `test_scripts/vram_hold.py --card 4096`, then step 9's
`fit_run.py` for each run, a prompt that fills the context and 256 tokens written). The holder took 2,047 MiB of VRAM
(VRAM only: it checks each piece against the card's free VRAM) and left the engine 3,082 MiB free of 6,143, as in
step 9; it gave them back at the end (5,130 MiB free again). GPU memory in system RAM: Windows' GPU Process Memory
counters (Shared Usage) of the engine, the most of the samples every 10 s; the engine's pinned buffers are in it.

| Preset, engine | Context, cache | Experts in VRAM at the start, after the answer | Prompt read in | Writing: tok/s; ms a window | GPU memory in system RAM, most |
| --- | --- | --- | ---: | --- | ---: |
| Qwen3.6 UD-Q3_K_M, FastStrata | 16K, `--kv-q8` | 0, 0 | 17.8 s (15,840 tokens) | 54.9; 37.2 | 1,250 MB |
| | 16K, `--kv-q4` | 0, 0 | 17.8 s | 56.0; 35.6 | 1,250 MB |
| | 32K, `--kv-q8`, two runs | 0, 0 | 37.3, 37.5 s (32,224 tokens) | 39.6; 54.1 and 49.8; 40.0 | 1,378 MB |
| | 32K, `--kv-q4`, two runs | 0, 0 | 37.5, 37.3 s | 48.0; 40.6 and 48.4; 39.3 | 1,378 MB |
| | 48K, `--kv-q8` | 0, 0 | 60.5 s (48,608 tokens) | 42.0; 42.4 | 1,592 MB |
| | 48K, `--kv-q4` | 0, 0 | 60.2 s | 47.9; 39.8 | 1,506 MB |
| Qwen3.6 UD-Q3_K_M, old | 32K, `--kv-q8` | 0, 0 | 39.1 s | 35.3; 57.8 | 1,436 MB |
| Qwen3.6 UD-Q4_K_M, FastStrata | 32K, `--kv-q8`, two runs | 0, 0 | first run: stopped after 293 s, "graph experts: the card gave up waiting for the host"; second: 39.3 s | 55.0; 37.4 | 1,378 MB |
| | 32K, `--kv-q8`, without `--graph-experts` | 0, 0 | 39.2 s | 53.5; 40.7 | 1,378 MB |
| Ornith 1.5 APEX-I-COMPACT, FastStrata | 32K, `--kv-q8` | 398, 146 | 39.7 s | 47.8; 32.4 | 1,634 MB |

- **Every run fitted the simulated card, and nothing was paged to system RAM.** UD-Q3_K_M leaves no room for one
  expert beside its dense weights, the draft block and the caches in the 3,082 MiB free, even at 16K, nor does
  UD-Q4_K_M at 32K (both keep those weights in Q8_0): every routed expert runs on the CPU, and `--elastic-prefill` finds no VRAM to lend ("a wider batch takes 510 MiB or more, and 0
  MiB are free"; calls of 512). APEX-I-COMPACT's dense weights are smaller (Q4_K) and leave it 398 experts at the start,
  146 after the 32K prompt. The GPU memory in system RAM stayed at 1,250 to 1,634 MB and grew with the context: these
  are the engine's pinned buffers, which on the whole card with the same 48K prompt took 1,686 MB (UD-Q3_K_M,
  `--kv-q8`, 981 of 1,341 experts left in VRAM, 52.9 tok/s). In step 9 the card's memory did go to system RAM at 64K,
  and there the figure grew 0.4 to 0.6 GB above the pinned buffers and writing fell to 19 and 31 tok/s.
- **`--kv-q8` fits 48K on a 4 GB card**, so `--kv-q4` is not needed up to there. The two caches wrote alike at 16K and
  32K (32K: 39.6 and 49.8 against 48.0 and 48.4 tok/s, two runs of one cache 26% apart); at 48K 42.0 against 47.9, one
  run each. Contexts past 48K were not run on the simulated card (step 9: 64K pages with UD-Q4_K_M).
- **Old -> new at 32K with UD-Q3_K_M: 35.3 -> 44.7 tok/s** (39.6 and 49.8), x1.27; the prompt in 39.1 -> 37.4 s.
- **On a 4 GB card UD-Q4_K_M writes faster than UD-Q3_K_M**: 55.0 and 53.5 (without `--graph-experts`) against 44.7
  tok/s at 32K. With no expert in VRAM the CPU computes them all, and Q4_K's run with `--cpu-multi` where IQ3_XXS takes
  the old path. It takes 24.7 GB of RAM against 19.3 (the RAM table below).
- **One run of UD-Q4_K_M stopped:** its prompt was read (the engine's line about it is in the log), then nothing moved
  for about four minutes (its RAM steady, 23.8 GB available), and it ended with "graph experts: the card gave up waiting
  for the host" (the card waits 5 s at most, `kTurnWaitMs`, for the host's word), the message step 9's fp16 cache
  stopped with at 32K. The second run of the same case wrote 55.0 tok/s (step 9: 50.0), and one without
  `--graph-experts` 53.5. The cause was not found.

**The engine's RAM, for a PC with 32 GB** (`test_scripts/proc_mem.py`, new: GetProcessMemoryInfo for the private
bytes and the part of them in RAM, the private working set; QueryWorkingSetEx over the views of the model's file for
its pages in the engine's working set; `--watch` samples every strata-poly every 5 s, the file's pages every 5
minutes, and `fit_run.py` samples them once after the answer). Nothing here simulated less RAM.

| Runs | Private bytes | Of them in RAM | The model file's pages in the working set | Working set |
| --- | ---: | ---: | --- | ---: |
| Qwen3.6 UD-Q3_K_M, one conversation (4 GB card 16K to 48K; the yardstick's five prompts; 2k, 37k, 139k) | 6.2 to 8.5 GB | 2.0 to 2.8 GB | 16.7 of 17.1 GB | 18.5 to 19.9 GB |
| Ornith 1.5 APEX-I-COMPACT, the same | 6.2 to 8.8 GB | 1.9 to 3.2 GB | 17.2 of 17.4 GB | 19.2 to 20.5 GB |
| Qwen3.6 UD-Q4_K_M and APEX-I-QUALITY, the same | 6.4 to 8.8 GB | 1.9 to 3.2 GB | 22.1 of 22.7 GB, 23.3 of 23.7 GB | 24.1 to 26.6 GB |
| The agent benchmark, old / new (four conversations, the parked ones in RAM), APEX-I-COMPACT | 9.6 / 10.7 GB | 4.0 / 5.1 GB | 17.2 GB | 21.3 / 22.4 GB |
| The same, Qwen3.6 UD-Q3_K_M | 9.6 / 10.5 GB | 3.9 / 4.9 GB | 16.7 GB | 20.7 / 21.7 GB |
| The same, Qwen3.6 UD-Q4_K_M; APEX-I-QUALITY | 9.5 / 10.6 GB; 9.7 / 10.9 GB | 3.9 / 5.0 GB; 4.0 / 5.2 GB | 22.1 GB; 23.3 GB | 26.1 / 27.2 GB; 27.5 / 28.6 GB |

- Private bytes are mostly committed and never touched: 6.9 GB three seconds after a start, when the whole working set
  was 4.9 GB.
  What the RAM has to hold is the private part in RAM (2 to 3 GB with one conversation, 4 to 5 GB with four, the
  parked conversations among them) and nearly all of the model's file: the engine reads every expert that is not in
  VRAM from it while it writes.
- GB here are 10^9 bytes, as the files' sizes are. A "32 GB" PC has 32 GiB, 34.4 GB, a little less of it for Windows
  where an integrated GPU reserves some; this laptop's 64 GiB show as 59.9 GiB, 64.3 GB. With no engine running,
  Windows and the user's programs had 15.6 to 20.5 GB of it in use today.
- So an engine with a 17 GB file (UD-Q3_K_M, APEX-I-COMPACT) holds 19 to 22 GB of RAM while it runs, which leaves a
  32 GB PC 12 to 15 GB for Windows and the other programs: less than this laptop's Windows and desktop used today,
  enough for a lighter one. The parked conversations can grow to `--conversation-cache-mib` (12 GiB in the daily
  config), but a conversation is parked only while 2,560 MiB of physical RAM stay free
  (`--conversation-cache-min-free-mib`). Where the other programs take more, Windows pages the
  file's experts out and the engine reads them from the SSD again as it writes (not measured here). The 23 GB files
  hold 24 to 29 GB and leave a 32 GB PC too little.
- Not measured: a PC with 32 GB. These are the engine's own figures on a 64 GB laptop.

**Summary, per preset, for the README.** RTX 3060 Laptop 6 GB, Ryzen 7 5800H, 64 GB DDR4-3200, Windows 11, measured
on 2026-10-20 by this step's runs. *Old*: PolyStrata with the Q8 cache added, the build and flags of 2026-10-17;
*FastStrata*: kv-q8 at 150beb0b with its daily flags. Each figure is the mean of the runs in the tables above (two
runs, the 139k prompt one run each way). The 4 GB card is this card with 2 GiB of its VRAM held by another process.

*Qwen3.6-35B-A3B UD-Q4_K_M (22.7 GB)*

| | Old | FastStrata | |
| --- | ---: | ---: | ---: |
| Writing after a 2k prompt | 56.4 tok/s | 71.8 tok/s | x1.27 |
| Writing the same text (five agent prompts of 1.3k to 3.7k tokens) | 62.3 tok/s | 72.9 tok/s | x1.17 |
| Writing after a 37k prompt | 41.9 tok/s | 66.9 tok/s | x1.60 |
| Writing after a 139k prompt | 24.7 tok/s | 48.8 tok/s | x1.98 |
| Reading the 37k prompt | 47.2 s | 36.4 s | x1.30 |
| Reading the 139k prompt | 265.1 s | 248.2 s | x1.07 |
| Agent benchmark, all 35 answers | 62.4 tok/s | 82.8 tok/s | x1.33 |
| The same task again in a new conversation | 65.3 tok/s | 93.6 tok/s | x1.43 |
| 4 GB card, 32K context, `--kv-q8` | not run | 55.0 tok/s (one of two runs stopped) | |
| RAM in use while it runs | 24.1 to 27.2 GB | 24.1 to 27.2 GB | |

*Qwen3.6-35B-A3B UD-Q3_K_M (17.1 GB)*

| | Old | FastStrata | |
| --- | ---: | ---: | ---: |
| Writing after a 2k prompt | 58.8 tok/s | 66.2 tok/s | x1.13 |
| Writing the same text | 67.3 tok/s | 69.4 tok/s | x1.03 |
| Writing after a 37k prompt | 37.0 tok/s | 58.6 tok/s | x1.58 |
| Writing after a 139k prompt | 26.4 tok/s | 45.6 tok/s | x1.73 |
| Reading the 37k prompt | 45.7 s | 34.8 s | x1.31 |
| Reading the 139k prompt | 258.8 s | 241.2 s | x1.07 |
| Agent benchmark, all 35 answers | 68.4 tok/s | 81.2 tok/s | x1.19 |
| The same task again in a new conversation | 72.8 tok/s | 91.5 tok/s | x1.26 |
| 4 GB card, 32K, `--kv-q8` | 35.3 tok/s | 44.7 tok/s | x1.27 |
| 4 GB card, 16K / 48K, `--kv-q8` | not run | 54.9 / 42.0 tok/s | |
| Answers against UD-Q4_K_M | | mean KL 0.020, top token changed at 4.1% of steps, 5 sure ones in 1,500 (UD-Q4_K_M's own tail skip: 0.006, 1.4%, 0) | |
| RAM in use while it runs | 18.5 to 21.7 GB | 18.5 to 21.7 GB | |

*Ornith 1.5 35B-A3B APEX-I-QUALITY (23.7 GB), no tail skip*

| | Old | FastStrata | |
| --- | ---: | ---: | ---: |
| Writing after a 2k prompt | 45.8 tok/s | 51.0 tok/s | x1.11 |
| Writing the same text | 46.4 tok/s | 52.4 tok/s | x1.13 |
| Writing after a 37k prompt | 28.9 tok/s | 39.6 tok/s | x1.37 |
| Writing after a 139k prompt | 21.5 tok/s | 36.8 tok/s | x1.71 |
| Reading the 37k prompt | 47.7 s | 36.7 s | x1.30 |
| Reading the 139k prompt | 269.2 s | 236.9 s | x1.14 |
| Agent benchmark, all 35 answers | 47.0 tok/s | 61.8 tok/s | x1.32 |
| The same task again in a new conversation | 47.9 tok/s | 73.6 tok/s | x1.54 |
| 4 GB card | not run | not run | |
| RAM in use while it runs | 25.5 to 28.6 GB | 25.5 to 28.6 GB | |

*Ornith 1.5 35B-A3B APEX-I-COMPACT (17.4 GB), no tail skip*

| | Old | FastStrata | |
| --- | ---: | ---: | ---: |
| Writing after a 2k prompt | 60.8 tok/s | 63.1 tok/s | x1.04 |
| Writing the same text | 57.9 tok/s | 63.6 tok/s | x1.10 |
| Writing after a 37k prompt | 41.8 tok/s | 56.2 tok/s | x1.34 |
| Writing after a 139k prompt | 24.6 tok/s | 43.6 tok/s | x1.77 |
| Reading the 37k prompt | 46.5 s | 35.2 s | x1.32 |
| Reading the 139k prompt | 268.6 s | 224.6 s | x1.20 |
| Agent benchmark, all 35 answers | 60.4 tok/s | 76.1 tok/s | x1.26 |
| The same task again in a new conversation | 63.5 tok/s | 89.4 tok/s | x1.41 |
| 4 GB card, 32K, `--kv-q8` | not run | 47.8 tok/s | |
| Answers against APEX-I-QUALITY | | mean KL 0.088, top token changed at 7.7% of steps, 26 to 27 sure ones in 1,320 (APEX-I-QUALITY run again: 0.010, 2.0%, 1 to 4) | |
| RAM in use while it runs | 19.2 to 22.4 GB | 19.2 to 22.4 GB | |

Read together: FastStrata is faster with every preset and every prompt, most after long prompts (x1.71 to x1.98 after
139k) and in agent sessions (x1.19 to x1.33); after short prompts x1.03 to x1.27, least with UD-Q3_K_M, whose experts
none of steps 4 and 8 reach. The smaller files buy RAM, not speed (UD-Q3_K_M is slower than UD-Q4_K_M on FastStrata,
APEX-I-COMPACT faster than APEX-I-QUALITY), and cost answers: UD-Q3_K_M moderately (a KL 3.5 times the Q4 preset's tail
skip), APEX-I-COMPACT a lot (4.3 times that again, with names in code among its changed tokens).

**Not measured:** a real 4 GB card (here a 6 GB card with VRAM held: a real one's bandwidth, PCIe link and the desktop's
share of it differ), a PC with 32 GB of RAM, other CPUs and cards; the 4 GB card with the old engine and other files
than UD-Q3_K_M, with APEX-I-QUALITY, and past 48K (UD-Q3_K_M) or 32K (the others); a second run at 139k; a task
benchmark (HumanEval, a tool call's success) for what the smaller files cost, thinking on, sampled answers, and the
long-context yardstick for them; Ornith with a tail skip; the server and the Gateway (the engine on its own); why one
run with `--graph-experts` stopped on the 4 GB card; Linux, HIP and SYCL.

## 11. A checkpoint where the prompt's last message begins: `--prompt-cache-message` (2026-10-21, branch `poly/resume-last-message`; measured by the session that wrote it)

**What was seen.** The user's install (`C:\tools\FastStrata`, the release's engine, the daily config of step 10, the
FastStrata Gateway in front of OpenCode) with the Gateway's LODESTAR on, one OpenCode session of 43K to 71K tokens,
2026-10-21 21:16 to 21:27. The engine's log says where each prompt was taken up (the tokens a read took, against the
prompt's length): at 38,912 for five prompts of 45.9K to 48.5K tokens (7,010 to 9,616 tokens read), and for the next
one of 59,356 (20,443 read, about 30 s by the server's log); then at 53,248 for seven prompts of 60.0K to 70.8K (6,713
to 17,521 read; 70,770 tokens: 17,521 read in about 31 s). Each prompt was only 500 to 11,000 tokens longer than the one
before.

**Why.** The Gateway with LODESTAR ends every prompt with a system message of its own (`=== LODESTAR TURN ===`,
3,000 to 3,900 characters here, 480 to 730 tokens) before the reply's turn, and OpenCode does not keep it: the next
prompt holds the reply and the tools' answer where that frame was. So each prompt parts from the one before at the
frame's first token. Qwen3.6's DeltaNet layers can only go back to a checkpoint. A read leaves one every 2,048 tokens
(`--prompt-cache-every`), one where the reply's turn begins (the server's `turn_at`, the last `<|im_start|>`) and one
before the last token; six are kept (`--prompt-cache`), and of more the one goes whose neighbours are closest
together, the last two staying. Those two are both past the frame. The ones every 2,048 tokens inside a short read
have neighbours 4,096 tokens apart, closer than the old ones far back, so they went first, every turn. After each of
those prompts the six were 8,192, 16,384, 28,672, 38,912, the turn and the end; after the 59K prompt's read of
20,443 tokens 53,248 got in, and stayed the newest one before the frame for the seven prompts after it. Shown by
sending the session's 15 prompts (the Gateway's dumps, tokenized as the server does) through `Conversations` with
the daily cache options and an engine that is a hash of the tokens (`src/poly/resume_replay.cpp`,
`test_scripts/resume_bench.py replay`): it gives 38,912 and 53,248 for the same prompts, and the reads in the log
within one token (the server's prompt had two tokens more than the dump).

The suspects that were not it: parking keeps a conversation's checkpoints (it cuts the rows at the last one, the end
of the prompt, and the replay parks as the engine does); `--elastic-prefill` reads past checkpoints in one go and the
engine writes each one kept (`Conversations::inside()`), as the replay does without it. The number kept is part of
it, at about 150 MB of RAM a checkpoint: in the replay, 6 kept read 8,902 tokens a turn again, 12 kept 5,121 and 24
kept 2,128.

**The change.** With **`--prompt-cache-message N`** the engine also takes a checkpoint where the prompt's last message
begins: the token that opens the reply's turn, the time before (`<|im_start|>` of the frame), when it is N tokens or
fewer back, as the other engine's opt-in `STRATA_CACHE_MESSAGE_BOUNDARY` finds it. The drop rule keeps it with the
last two until the next prompt, so a read keeps three of the six at its end. Default 0: no such checkpoint, and every
path as before (`conversations_test` as before, plus a test of the frame case that fails without the drop rule's
change; the replay without the flag gives the old build's places for every one of the 61 prompts).

**The replay** (`Conversations` alone, as above; the first two prompts of each session are read whole by both):

| Session, prompts after the first two | | Old | `--prompt-cache-message 2048` |
| --- | --- | ---: | ---: |
| LODESTAR on, 13 prompts of 45.9K to 70.8K | tokens read a turn | 11,541 | **2,640** |
| | of them before where the prompt parts from the one before | 8,902 | **1** (the frame's `<|im_start|>`) |
| | all 15 prompts, tokens read | 236,627 | 120,913 |
| LODESTAR off, 44 prompts of 14.1K to 51.1K (same day, 20:11 to 21:12) | tokens read a turn | 2,379 | 2,132 |
| | of them before where the prompt parts from the one before | 562 | 316 |

With LODESTAR on every prompt from the third is taken up at the frame of the one before (42,914, 45,414, ... 69,415).
With it off most prompts go on from the end of the one before and take nothing from the change; four prompts that go
back to an earlier conversation or an earlier point of one were taken up later (11,910 -> 9,491 tokens read, 9,713 ->
6,034, 5,019 -> 2,639, 7,412 -> 5,032), and none earlier. N = 1,024 gave the same as 2,048 on both sessions; N = 4,096
read more on the second (117,394 tokens): a 3,500-token tool answer got the checkpoint and pushed out an older one a
later prompt went back to. The Gateway caps the frame's active-context part at 4,096 characters, so a frame stays
under about 2,000 tokens: 2,048 is the value to use.

What the prompts that still part earlier are: at a new user message the template drops the thinking of every reply
since the user's message before, so the prompt parts at the first reply after it (the 562 and 316 tokens a turn
above). Not changed here.

**On the engine.** `test_scripts/resume_bench.py run`: the session's prompts in order to one engine, `--serve`, the
user's daily flags (`--max-context 147456 --conversation-cache-mib 12288 --conversation-cache-slots 8 --tail-skip 6
--threads 8 --kv-q8 --prompt-batch 512 --attn-split --graph-experts --elastic-prefill 1024 --suffix-drafts 256
--cpu-multi`), `turn_at` as the server sends it, greedy, 16 tokens an answer (the next prompt holds the answer the
Gateway saw, not this one). Old: kv-q8 at 5da69afe; new: this branch with `--prompt-cache-message 2048`; both built
here for sm_86; old, new, old, new; 2026-10-21 22:03 to 22:39, nothing else on the card.

| Session, prompts after the first two | | Old, run 1 / 2 | New, run 1 / 2 |
| --- | --- | ---: | ---: |
| LODESTAR on, 13 prompts of 45.9K to 70.8K | tokens read a turn | 11,541 / 11,541 | **2,640** / 2,640 |
| | prompt's time a turn | 19.4 / 19.0 s | **7.7 / 7.7 s** |
| | all 15 prompts (the first two read whole, 86 s, by both) | 338 / 333 s | **186 / 186 s** |
| LODESTAR off, 44 prompts of 14.1K to 51.1K | tokens read a turn | 2,378 / 2,378 | 2,130 / 2,131 |
| | prompt's time a turn | 4.9 / 4.9 s | 4.9 / 4.9 s |
| | all 46 prompts | 230 / 230 s | 229 / 229 s |

The engine read what the replay said, to the token, in every run. With LODESTAR on a turn's prompt took 7.7 s where
19.2: the 70.8K prompt 6.9 s where 30.8 (1,353 tokens read where 17,520), the 66.5K one 6.7 s where 22.0 and 23.8.
With it off it gains nothing in all: the four prompts that read 2.4K to 3.7K tokens fewer were 1.7 to 2.1 s faster
each (11,910 -> 9,491 tokens: 14.0 -> 12.3 s), and the 40 that read the same tokens took 0.15 s more each (median 146
ms of 80, mean 177): the checkpoint's state written and the read cut once more there. Use it with a gateway that adds
such a frame; without one it costs about as much as it gives.

The default path: without the flag the new build took every prompt up where the old one did and read the same tokens
(7 prompts of 14.1K to 16.0K, old, new and old again, with `--tail-skip 0 --expert-swaps 0 --vram-reserve-mib 1024
--window 1`, once with the daily speedups and once without `--elastic-prefill`, `--graph-experts`, `--cpu-multi` and
`--suffix-drafts`). Their answers could not be compared to the token: the old build's two runs wrote different tokens
in three or four of the seven 64-token answers (from the 1st to the 55th token), and the new build's run differed
from each of them as much. Across the turns of one engine this build is not deterministic from run to run; why was not looked
into. Without the flag the code takes the old path (no place is given, and every test against it is false).

The ready-made engines, checked again on 2026-10-24 on the same laptop: v0.2.0's release zip
(`strata-poly-windows-x64-3ba1bf3a4bf413eb.zip`) against the zip built with this change
(`strata-poly-windows-x64-59a3ba3a4a47ac90.zip`, RTX 20 to RTX 50, CUDA 13.0), the same prompts, one run each:

| Session | | v0.2.0 | this change, `--prompt-cache-message 2048` |
| --- | --- | --- | --- |
| LODESTAR on, 13 turns | read a turn (of them again) | 11,541 (8,902) | 2,640 (1) |
| | prompt time a turn; all prompts | 19.3 s; 336 s | 7.7 s; 186 s |
| LODESTAR off, 44 turns | read a turn (of them again) | 2,378 (562) | 2,131 (316) |
| | prompt time a turn; all prompts | 5.0 s; 234 s | 5.0 s; 234 s |

Without the flag (the 7 control prompts, tail skip 0, swaps 0, 64 tokens an answer) both took every prompt up at the
same place and read the same tokens; the answers differed as between two runs of v0.2.0 itself (v0.2.0 against
v0.2.0: 4 of 7 answers, from the 1st to the 48th token; v0.2.0 against this change: 3 of 7).

## 12. Which experts the cache should hold: a routing trace and a simulator (2026-10-25, branch `poly/route-trace`)

**The question.** Does the expert cache hold the experts an answer needs, could a better rule pick them (a table of
experts for each kind of work, an algorithm from the caching literature), and would that rule carry to other cards
and to work that is documents rather than code? Nothing in the engine's speed changed in this step; it measures.

**What was added** (both opt-in; without them the build wrote the same 96 tokens after the 2K prompt as v0.3.0's
engine, four runs of the build and two of v0.3.0's with `--tail-skip 0 --expert-swaps 0 --vram-reserve-mib 1024`,
and the same with the trace on):

- `STRATA_ROUTE_TRACE=FILE`: every call's routing (each token's 8 experts in the router's order, layer by layer, as
  the engine routed them together), the cache's contents when it was filled, cut or grown, and the engine's own
  counts, in a binary file (`Engine::Trace` in `src/poly/engine.cpp`; reader `test_scripts/route_trace.py`): 34 MB for
  `day` below (92K prompt tokens read, 5,869 written), 18 MB for `agent`.
- `STRATA_SWAP_HALF=N`: the cache's recent uses halved every N written tokens in place of 128 (`follow()`).
- `test_scripts/cache_sim.py`: replays a trace through cache rules. Each rule has, slot size by slot size, the slots
  the engine's cache had at each call (the attention cache takes VRAM as the context grows, a long read borrows it),
  and is scored on what the engine counts: the routed experts of the calls of under 32 tokens, from VRAM or on the
  CPU, with the trace's tail skip. Besides the share from VRAM: the experts the CPU reads (once a call for all the
  call's tokens, at their bytes), the uploads into VRAM, and an estimate of the CPU's RAM time a call: (CPU bytes + 3
  x upload bytes) / 38 GB/s, an upload being read from the file, written to pinned memory and read by the card.
- The workloads: `agent` is `test_scripts/agent_bench.py run` (35 answers of the OpenCode-like session, its review,
  the redo and the chat); `day` is `test_scripts/trace_run.py` (one engine, the daily flags with `--prompt-cache-message
  2048`, 400 tokens at most an answer): four code prompts of `quality_prompts.py` and the 2K one, then eight document
  requests of `test_scripts/doc_prompts.py` (summaries, a formal letter, an edit into an official register, a
  translation, a table, a press note in Polish; a report and answers on a licence in English), then the tool prompt
  again and the 37K one.

**The engine's rule replayed** gives the engine's own counts: `day` 46.0% from VRAM against the engine's 46.6%, each
of the 15 requests within 0.7 points; `agent` 38.7% against 39.3%, each of 29 requests within 3.7 points (most within
1). The CPU's reads it counts were 4 to 9% more than `STRATA_CPU_STATS` measured in the runs below (their answers
differ a little from the traced run's).

**The rules on this laptop's cache** (RTX 3060 Laptop 6 GB, UD-Q4_K_M, the slots as in the traces). Oracles know the
trace they are scored on; no engine can do as well as they do:

| Rule | `agent`: from VRAM, CPU GB, uploads, est. ms a call | `day`: the same |
| --- | --- | --- |
| the engine's (uses halved every 128 tokens, an upload when twice as used + 2, 64 at a time) | 38.9%, 1,811, 6,952, 25.2 | 45.6%, 1,562, 7,032, 17.0 |
| the cache as loaded, never moved | 29.4%, 2,021, 0, 27.5 | 32.3%, 1,858, 0, 19.7 |
| uses halved every 32 tokens | 42.5%, 1,724, 23,689, 25.3 | 50.6%, 1,443, 22,019, 16.6 |
| every 64 | 40.8%, 1,765, 12,962, 25.1 | 48.7%, 1,489, 12,094, 16.5 |
| every 256 | 37.2%, 1,854, 3,793, 25.6 | 42.0%, 1,645, 3,874, 17.7 |
| the half-life by the slots (slots / 15 tokens) | 41.4%, 1,750, 15,616, 25.1 | 49.4%, 1,472, 14,424, 16.5 |
| a use counted once a call, only above the tail skip | 38.6%, 1,805, 6,624, 25.1 | 45.2%, 1,554, 6,712, 16.9 |
| the same, uploads at three times as used + 3 | 37.2%, 1,840, 4,546, 25.4 | 42.8%, 1,611, 4,691, 17.4 |
| a quarter of the slots kept for the answers' long-term most used | 37.9%, 1,821, 6,200, 25.3 | 45.0%, 1,559, 6,428, 16.9 |
| the cache laid out again from the staging buffer after each read | 38.8%, 1,799, 7,048, 25.1 | 45.4%, 1,551, 7,458, 16.9 |
| each expert's past share of uses that came again within 32 calls (in the manner of Hawkeye) | 42.6%, 1,700, 47,514, 26.9 | 49.9%, 1,438, 39,834, 17.6 |
| oracle: one fixed table, the trace's most used | 32.9%, 1,934, 0, 26.4 | 38.4%, 1,702, 0, 18.0 |
| oracle: a fixed table for code and one for documents, swapped for free | | 44.0%, 1,574, 0, 16.7 |
| oracle: those tables at each request's start, then the engine's swaps | | 46.9%, 1,528, 10,224, 16.8 |
| oracle: an upload only for an expert the next 32 calls use 3 times or more | 51.8%, 1,456, 42,592, 23.2 | 61.1%, 1,146, 44,399, 14.8 |
| oracle: Belady's MIN, uploads unlimited | 66.1%, 1,036, 276,156, 35.6 | 71.4%, 841, 221,821, 22.3 |

- No rule that does not know the future is more than 3% under the engine's estimated RAM time, and 3% is about what
  one run differs from the next. A higher share from VRAM is paid for with uploads: halving every 32 tokens takes
  3.1 to 3.4 times the uploads for 3.6 to 5.0 points more.
- Tables by kind of work do not help: even the best fixed table for each kind, chosen with the answers known, holds
  fewer of an answer's experts than the engine's swaps (44.0% against 45.6%), and with the swaps on top 1.3 points more.
  The answers' experts change within an answer faster than between code and documents. A switch does show: the tool
  prompt got 32.8% from VRAM before the eight document requests and 26.3% after them (41.3% and 27.0% in a first
  recording of the same day), and the swaps bring the cache to the new work within the answer.
- The room there is, as the oracle that weighs uploads shows: 8 to 13% less of the CPU's RAM time on this cache.
  Belady's MIN shows how far more uploads could go (66 to 71% from VRAM) and that the RAM pays for them.

**Measured on the engine, uses halved every 128 and every 32 tokens in turns** (`agent_bench.py run`, `STRATA_CPU_STATS=1`,
the CPU's experts of the answers' calls):

| | 128 | 32 | 128 | 32 |
| --- | ---: | ---: | ---: | ---: |
| all 35 answers, tok/s | 83.2 | 84.7 | 83.8 | 81.6 |
| ms a window | 38.2 | 40.6 | 40.8 | 41.1 |
| the CPU's experts: read | 1,545.6 GiB | 1,509.6 GiB | 1,628.1 GiB | 1,483.6 GiB |
| at | 34.9 GB/s | 34.4 GB/s | 35.7 GB/s | 33.4 GB/s |
| their time; the answers' decode time | 47.6 s; 65.6 s | 47.1 s; 65.7 s | 48.9 s; 66.8 s | 47.7 s; 66.7 s |

With uses halved every 32 tokens the CPU read 2 to 9% less and read it 1 to 6% slower, as the uploads' RAM traffic
says: its time the same to 4% less, the answers no faster. The estimate's ranking holds. The CPU's experts are 72 to
73% of the answers' decode time here: what the cache holds counts, how it chooses has little left to give.

**Other cards** (the same traces, every slot count scaled; est. ms a call, the engine's rule / halved every 64 / the
half-life by the slots / the best fixed table / the oracle that weighs uploads):

| Slots | `agent` | `day` |
| --- | --- | --- |
| a quarter (a 4 GB card, or 6 GB at a long context) | 31.7 / 31.5 / 31.7 / 32.6 / 30.6 | 22.1 / 21.7 / 21.6 / 23.1 / 20.9 |
| as here | 25.2 / 25.1 / 25.1 / 26.4 / 23.2 | 17.0 / 16.5 / 16.5 / 18.0 / 14.8 |
| 1.25 times (the staging buffer's 460 MiB lent while answering) | 23.7, 43.8% from VRAM | 15.8, 50.3% from VRAM |
| twice | 19.8 / 19.9 / - / 20.8 / 16.8 | 13.0 / 12.7 / - / 13.8 / 9.7 |
| four times (about a 12 to 16 GB card) | 13.0 / 13.5 / 12.9 / 13.2 / 9.7 | 8.2 / 8.3 / 8.3 / 8.1 / 5.5 |

The rule that fits moves with the card: a short half-life on a small cache, the engine's 128 on a large one. The
spread between them stays within 3% wherever the cache is; the oracle's room grows with it (25 to 33% at four times
the slots). More slots are worth more than any rule: a quarter more takes 6 to 7% off the estimate, which at 72% of
the decode time would be about 4 to 5% faster answers (an estimate; lending the staging buffer was measured once on
step 5's branch: +238 experts, 58.7 -> 60.7 tok/s, inside the noise).

No default changed. The trace and `STRATA_SWAP_HALF` stay as tools. Next, as these numbers order it: the staging
buffer lent to the cache while an answer is written (lossless; to be measured at 37K and on the simulated 4 GB card,
in turns with the old build); a predictor of reuse 32 calls ahead would be worth up to the oracle's 8 to 13%, and the
one tried here was not (step 13 measured the first).

## 13. The staging buffer's VRAM to the expert cache while an answer is written: `--lend-staging` (2026-10-25, branch `poly/stage-lend`)

**What it does.** A prompt batch copies each layer's experts that are not cached through a staging buffer in VRAM,
500 MiB with UD-Q4_K_M (a layer's experts). An answer's calls of a few tokens never read it. With `--lend-staging`
that VRAM is the expert cache's while an answer is written: at the answer's first call (`Engine::lend_stage()`) the
buffer's pieces of VRAM are unmapped from its addresses and mapped at the cache's end, and `follow()` gives the free
slots there to the experts the answer uses most and the cache lacks, as uploads on the swaps' stream, no cached expert
given up; nothing waits for them. Before any call of 32 tokens or more (a prompt batch, `run()` and `read()`) the
cache gives the VRAM back (`end_loan()`): `shrink_cache()` keeps the experts used most in the slots that stay, and
the same pieces are mapped at the buffer's addresses again. The cache's budget is the loan larger meanwhile, so that
the attention caches' growth (`cover()`) does not take the loan back for nothing. On a card where no expert fits
beside the dense weights at the start (the simulated 4 GB card), the cache gets its addresses and the swaps their
thread all the same, for the loan to fill. One card that maps VRAM a piece at a time (CUDA's VMM), with swaps on;
Qwen3.5 / 3.6 (the staging buffer is MMQ's). Without the flag the build wrote v0.3.0's 96 tokens after the 2K prompt
(swaps off, md5 equal) and the code takes the old path.

A first version released the buffer's VRAM and made new VRAM each time (`cuMemRelease`, `cuMemCreate`): it lent in
5.6 ms and took back in 8.4 ms, and the agent benchmark's prompts were read 1.6% slower a token (2.32 to 2.33 s a
thousand tokens in three runs against 2.28 and 2.28): new VRAM is slower at its first use on this Windows driver. Moving the same
pieces between the two address ranges (`vmm_adopt()`, `vmm_kept_`) lends in 1.5 to 1.6 ms and takes back in 4.8 to
4.9, and the prompts read as fast as without the flag. The numbers below are this version's unless marked.

**Measured** on the RTX 3060 Laptop 6 GB, UD-Q4_K_M, v0.3.0's engine (old) and this build with `--lend-staging`
(new) in turns, the daily flags (`--threads 8 --attn-split --graph-experts --elastic-prefill 1024 --suffix-drafts
256 --cpu-multi` and `run_serve.py`'s `--max-context 147456 --kv-q8 --prompt-batch 512 --tail-skip 6`), a fresh copy
of the expert profile every run:

| | Old | New |
| --- | --- | --- |
| The agent benchmark, all 35 answers, tok/s | 82.1, 82.0 | **85.0, 83.9** |
| its prompts, s a thousand tokens read | 2.315, 2.277 | 2.270, 2.273 |
| the CPU's experts a token written (`STRATA_CPU_STATS`) | 8.68, 8.83 ms; 284, 286 MiB | 8.34, 8.31 ms; 263, 262 MiB |
| the first version, two runs before these: tok/s; CPU a token | 81.1, 81.5; 9.00, 8.85 ms | 84.5, 82.4; 8.15, 8.34 ms |
| 37K prompt, 250 tokens: experts from VRAM | 47.9%, 48.3%, 48.8% | 57.0%, 57.7%, 56.9% |
| tok/s; ms a window | 65.2, 64.5, 67.5; 31.6, 30.9, 31.8 | 64.3, 65.8, 65.5; 31.7, 31.0, 29.3 |
| the same, the first version | 69.0, 68.8, 67.9; 32.5, 29.9, 31.1 | 70.8, 69.9, 67.5; 30.3, 30.5, 29.5 |
| 37K, no guesses (`--no-draft`): tok/s; experts from VRAM | 55.7, 55.8; 51.9% | **57.2, 56.9**; 60.0%, 60.2% |
| its CPU experts | 60.0 GiB in 1.79 s, 1.78 | 50.6 GiB in 1.57 s, 50.4 in 1.57 |
| The 37K prompt read in | 35.9 to 36.2 s | 35.8 to 36.1 s |

On the simulated 4 GB card (`test_scripts/vram_hold.py --card 4096`, 3,082 MiB free to the engine, as in step 10;
the old engine holds no expert in VRAM there), a 2K prompt and 300 tokens, a 30K one (`make_prompt.py 30000`, 30,056
tokens) and 250:

| | Old | New |
| --- | --- | --- |
| 2K: experts from VRAM | 0% | 32.8%, 33.1%, 32.7% |
| tok/s; ms a window | 60.4, 65.2, 67.9; 35.9, 30.2, 32.4 | 67.3, 68.7, 72.3; 32.9, 34.0, 32.6 |
| no guesses: tok/s; the CPU's experts' time | 47.5, 47.8; 3.63 s, 3.60 | **56.5, 56.5**; 2.56 s, 2.56 (35.5% from VRAM) |
| 30K: experts from VRAM | 0% | 28.2%, 28.4%, 28.4% |
| tok/s; ms a window | 61.2, 61.4, 63.4; 37.6, 35.9, 36.4 | 59.4, 63.9, 63.2; 33.0, 31.4, 31.0 |
| no guesses: tok/s; the CPU's experts' time | 46.6, 46.6; 2.96 s, 2.96 | **52.1, 51.6**; 2.30 s, 2.29 (30.3%, 30.6%) |
| The 30K prompt read in | 35.9, 35.9, 36.0 s | 35.9, 35.9, 36.0 s |

What the answers cost (`test_scripts/quality.py`, tail skip 0, `--cpu-multi`, this build without and with the flag in
turns): the most likely token changed at 1.07% and 1.13% of the 1,500 steps without, 1.07% and 1.33% with, none
where the reference was 60% or more sure; mean KL 0.0032, 0.0033 against 0.0034, 0.0035; the reference's perplexity
1.1764, 1.1776 against 1.1778, 1.1781. As between two runs without it: which experts the card computes and which the
CPU moves the sums a little, as the swaps already do. Writing the same text: 65.5, 66.0 -> 67.2, 68.1 tok/s.

- **It is worth most where the cache is small**: on the 4 GB card a third of the experts come from VRAM where none
  did, and without guesses the answers are 11 to 19% faster (the CPU's experts 22 to 29% less time). With guesses the
  2K answers were 8% faster; at 30K the windows were 13% shorter but the answers got fewer guesses right, and tok/s
  came out the same.
- On this laptop's whole card it is 3% in the agent benchmark (every one of four pairs faster, the first version's
  included) and on the same text; after the 37K prompt 9 points more from VRAM, the CPU's experts 12% less time without
  guesses, 2% faster there and no change measurable with them.
- The simulation of step 12 put a quarter more slots at 6 to 7% less of the CPU's time; 500 MiB are about 27% more
  slots here, and in the agent benchmark the CPU's experts took 6% less time a token written (8.15 to 8.34 ms against
  8.68 to 9.00 in all eight runs) and read 9% less (259 to 264 MiB a token against 284 to 293).
- Setup writes it on one NVIDIA card, of any size (`poly_speedups()`, as `--elastic-prefill`; branch
  `setup/lend-staging`), not on AMD cards or several cards. On the simulated 4 GB card it ran with `--graph-experts`,
  which setup leaves out under 5 GB: without it the loan was not measured there. Not tested: a real 4 GB card, cards
  of 8 GB or more, AMD (HIP maps VRAM a piece at a time too), Linux, Ornith 1.5, contexts past 37K on the whole card,
  several cards (it is off there).

## 14. Where a turn's prompt reading goes (2026-10-25, kv-q8 1b1935a4, the v0.4.0 engine; no engine change)

Reading prompts was 43% of the wait in the real sessions of 21 to 23.10, and nobody had looked at where that time goes.
Everything here is the engine of the daily install (`build-poly\strata-poly.exe`, kv-q8 d320b89e, the v0.4.0 engine's
source) with the daily config of 2026-10-25: `--max-context 147456 --kv-q8 --prompt-batch 512 --tail-skip 6 --threads 8
--attn-split --graph-experts --elastic-prefill 1024 --lend-staging --suffix-drafts 256 --cpu-multi
--conversation-cache-mib 12288 --conversation-cache-slots 8 --prompt-cache-message 2048`, a fresh copy of the pack's
expert profile every run.

**The workloads.** `test_scripts/agent_bench.py run` (the 35 answers of step 7's OpenCode-like session): **the prompts
took 109.2 s and the answers 64.1 s**, 63% of the time reading. By the tokens a turn read:

| Tokens read a turn | Turns | Each (median) | All |
| --- | ---: | ---: | ---: |
| 22 to 40 | 9 | 0.28 s | 2.9 s |
| 197 to 431 | 10 | 1.23 s | 12.8 s |
| 592 to 823 | 4 | 3.26 s | 13.2 s |
| 1,545 to 4,100 | 8 | 5.60 s | 45.4 s |
| 7,466 and 9,349 | 4 | 8.50 s | 34.8 s |

`test_scripts/trace_run.py` with step 12's `day` prompts, now with `--lend-staging`, read as in step 12: 1,183 tokens in
5.1 s, 1,342 in 5.1, 1,682 and 1,976 in 5.2, 2,460 in 5.7 and 5.8, 3,749 in 6.3, 7,194 in 8.9, 9,687 in 10.5, 13,943 in
13.7, 37,433 in 36.5 (all fresh): about 4.3 s a read and 0.67 s a thousand tokens.

A turn as an agent's session sends it: `test_scripts/turn_read.py` (new) reads `prompt-engine-37k.ids` and then grows
it a tool answer at a time (100, 300, 600, 900, 1,500, 2,500 and 5,000 tokens of source), so that each turn is taken
up at the checkpoint before the prompt's last token and reads its new tokens, at 37.5K to 48K tokens of context. Each
setting twice, the settings in turns; seconds the prompt took (the engine's DONE line):

| Read | Daily | `--elastic-prefill 512 --stage-ahead 512` | `--prompt-batch 1024` | `--cpu-share 0` | `0.25` | `0.5` | `0.75` | `--elastic-prefill 0` |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| 37,433 (fresh) | 36.4, 36.5 | 36.5, 36.5 | 36.6, 36.5 | 36.6, 36.5 | 36.5, 36.5 | | | 47.4, 47.4 |
| 101 | 0.82, 0.82 | 0.87, 0.85 | 0.86, 0.85 | 2.42, 2.43 | 1.95, 1.96 | 1.49, 1.49 | 1.01, 1.00 | 0.84, 0.92 |
| 301 | 1.53, 1.50 | 1.52, 1.53 | 1.51, 1.54 | 3.76, 3.77 | 3.07, 3.05 | 2.36, 2.37 | 1.48, 1.47 | 1.50, 1.50 |
| 601 | 2.74, 2.58 | 5.06, 4.97 | **2.21, 2.23** | 6.85, 6.85 | 5.63, 5.57 | 4.25, 4.26 | 2.76, 2.77 | 2.64, 2.58 |
| 901 | 3.39, 3.32 | 5.30, 5.30 | 3.28, 3.33 | 8.35, 8.35 | 6.89, 6.87 | 5.25, 5.26 | 3.30, 3.35 | 3.30, 3.34 |
| 1,500 | 5.37, 5.37 | 5.38, 5.38 | 5.39, 5.41 | 5.38, 5.38 | 5.37, 5.38 | | | 6.06, 6.04 |
| 2,500 | 7.88, 7.89 | 7.91, 7.89 | 7.93, 7.93 | 7.89, 7.88 | 7.89, 7.88 | | | 8.03, 8.06 |
| 5,000 | 9.52, 9.50 | 9.49, 9.52 | 9.53, 9.55 | 9.52, 9.50 | 9.50, 9.49 | | | 11.61, 11.60 |

- A read of 1,000 tokens or more costs about 4 s before its tokens count, whatever the context: the 1,500 tokens after
  39K took 5.4 s, 1,183 fresh ones in the `day` run 5.1.
- `--elastic-prefill 512` (with `--stage-ahead 512`, without which a read under 1,024 tokens is not widened) is 2 s
  slower at 600 and 900 tokens: such a read then copies every layer's experts that are not cached, where the daily
  setting's calls of 512 leave three quarters of them to the CPU. Off (`0`), the long reads are slower (37K +11 s,
  5,000 tokens +2.1 s). 1,024 stays.
- `--cpu-share`: the share the engine finds by itself is as good as the best fixed one (0.75 at 300 to 900 tokens,
  more at 100); 0, 0.25 and 0.5 are slower. With the CPU's help a 900-token read takes 3.3 s, without it 8.4. Nothing
  to tune.
- A read of 513 to 1,023 tokens is two calls (`--prompt-batch 512`), each copying and computing its experts; one call
  (`--prompt-batch 1024`, which holds 0.7 GB of VRAM for good) took 0.45 s off 600 tokens and nothing off 900.

**The profile** (Nsight Systems 2025.3.2, `nsys profile -t cuda --cuda-graph-trace=node --cuda-flush-interval=500 -s
none`, run around `turn_read.py` because nsys on Windows does not hand the engine its stdin; without the flush interval
CUPTI dropped 138,194 records after 54 s; `test_scripts/nsys_turn.py` cuts the profile at each turn's prompt time). The
profiler adds 0 to 15% (1,501 tokens: 6.16 s against 5.37). Seconds of the prompt's time, after 37.4K to 39.8K tokens:

| | 301 read | 901 read | 1,501 read | 2,501 read |
| --- | ---: | ---: | ---: | ---: |
| The prompt's time | 1.54 | 3.54 | 6.16 | 6.82 |
| Copies to the card with no kernel running | 0.55 | 1.31 | 2.91 | 2.86 |
| bytes copied to the card | 4.0 GB | 8.9 GB | 20.1 GB | 20.9 GB |
| Kernels with no copy running | 0.42 | 1.04 | 1.81 | 2.60 |
| of them the attention (cuBLAS products over the cache, softmax, Q8 to halves) | 0.16 | 0.43 | 0.79 | 1.39 |
| MMQ (the experts' products) | 0.09 | 0.22 | 0.56 | 0.73 |
| DeltaNet (the gated delta rule's state) | 0.05 | 0.14 | 0.23 | 0.39 |
| the router and other small f32 products (`gemm_small_kernel`) | 0.03 | 0.09 | 0.13 | 0.22 |
| Copies and kernels at once | 0.04 | 0.03 | 0.10 | 0.27 |
| The card idle | 0.55 | 1.19 | 1.34 | 1.07 |
| Copies to the host (checkpoints, a call's rows) | 0.04 | 0.03 | 0.12 | 0.16 |

- **From 1,024 tokens a read copies every layer's uncached experts through the staging buffer**: 18.7 GB of the 20.1 at
  1,501 tokens (465 to 483 MB a layer), at 6.7 GB/s, which is what PCIe 3.0 x8 gives. 2.8 s, and nothing runs beside it.
- A layer takes about 140 ms: its experts are copied from the mapped file into the pinned staging memory on the host
  (42 ms, 11 GB/s, on the engine's thread while the card waits: the card's idle time), then copied to the card (70 ms),
  then the layer's products run (25 to 55 ms). The next layer's copy starts after them: the copy ahead waits for the
  staging buffer, which the layer's products read. `kChunkBytes` (`src/poly/runtime.hpp`) is 512 MiB, a whole layer, so
  the host's copy and the card's never overlap within a layer either.
- Under 1,024 tokens a call copies only the experts the CPU does not take: the CPU computed about three quarters of the
  uncached ones (`STRATA_CPU_STATS`: 53 GiB in 4.9 to 5.1 s for the six calls of 100 to 900 tokens, 11 GB/s), and the
  card was idle a third of the time, waiting for it.
- The 37,433 tokens fresh: the card busy 96% (MMQ 10.2 s, attention 9.8, DeltaNet 6.3, `gemm_small_kernel` 3.5, copies
  to the card with nothing else 3.3 s).
- Small fixed costs: taking a conversation up at a checkpoint (its 66 MB state to the card) about 10 ms; from the GEN
  line to RESUME 12 ms (median of 14 turns; under the profiler 62 ms); `--elastic-prefill`'s loan 29 to 45 ms and its
  return (`narrow()`: the lent experts uploaded again before the answer) 146 to 184 ms a read of 1,024 tokens or more;
  `--lend-staging`'s return (`end_loan()`) 3.5 to 4.4 ms; a parked conversation back from RAM 10 to 130 ms (the daily
  log).

**The server** (`test_scripts/server_cost.py`, new: `Service.encode_prompt()` of `serve/server.py`, the chat template
and the tokenizer, for an agent conversation of tool answers): 9,430 tokens 6 ms, 39,558 tokens 22 ms (40 ms with the
tokenizer's cache of pieces empty), 70,000 tokens 40 ms (62). The template is 0 to 2 ms of it. Nothing to take there.

**Reads from zero in the real sessions** (the daily install's logs of 21 to 23.10: the server's "reading the prompt:
X of Y tokens" lines, the engine's `--elastic-prefill` and conversation cache lines, the FastStrata Gateway's events
from 21.10 20:11 on; 149 turns). Reading took about 1,380 s in all, 278 s of it (20%) in prompts read from their
first token:

| Why from zero | Turns | Prompt tokens | Time | Of the 278 s |
| --- | ---: | --- | ---: | ---: |
| the engine started again (the Gateway or the PC restarted) and the conversation went on: the conversation cache was empty | 3 | 14,128, 43,176, 69,554 | 166 s | 60% |
| a new OpenCode session (system prompt, 12 tools, the first message), or, before the Gateway's log began, a prompt that began unlike the others | 6 | 9,662 to 10,845 | 70 s | 25% |
| the second prompt after a restart with LODESTAR on began otherwise than the first (its frame went from 3,308 to 3,000 characters; the dumps were gone, so where is not known) | 1 | 43,423 | 44 s | 16% |

No conversation was pushed out of the conversation cache. The other long rereads did not start from zero: with
LODESTAR on every turn went back to an old checkpoint (step 11 fixed that, v0.3.0), and with it off a few times a
session OpenCode cut old tool results out of the conversation (the prompt shrank, 33,175 -> 32,243 and 58,587 ->
52,213 tokens); on 22.10 at 18:59 the engine went back to 9,675 (the end of the session's first prompt, in a parked
copy) and read 42,537 tokens, 78 s.

**What it points to** (estimates from the profile, none built or measured):

- Copy each layer's experts to the host's pinned memory in pieces (`kChunkBytes` 512 MiB -> about 64 MiB), so that the
  host's copy of a piece runs under the card's copy of the one before: about 36 ms a layer, **1.0 to 1.4 s a read of
  1,024 tokens or more** (1,500 tokens 5.4 -> about 4.1 s), the same bits, and 0.9 GiB less pinned memory.
- A second staging buffer in VRAM while a prompt is read (lent by the expert cache, as `--elastic-prefill` lends its
  batch), so that the next layer's experts are copied while this layer computes: the read then takes about as long
  as its copies, **with the first change 1,500 tokens about 3.2 to 3.5 s and 2,500 about 4.5 to 5 s** (-40%), the same
  bits. The agent benchmark's 109 s of reading would be about 75 s.
- The attention of a prompt batch writes every score to VRAM (cuBLAS products and a softmax): 13 to 20% of a turn
  after 40K, 27% of a fresh 37K read. A fused kernel would read the cache once; the sums move a little, as with
  `--attn-split` (to be checked with `test_scripts/quality.py`).
- `narrow()`'s upload in the background, as `--lend-staging`'s swaps: 0.15 to 0.18 s a read of 1,024 tokens or more.
- Parked conversations kept on disk across an engine restart: 60% of the time read from zero in these logs (a 69,554-
  token conversation read again in 108 s).
- A checkpoint kept where the system prompt ends, which a new session of the same project could be taken up at: up
  to 25% of the time read from zero (about 11 s a new session), only while another session with the same system
  prompt and tools is parked; whether OpenCode's sessions share them (its system prompt has the date) is not known
  without dumps.
- Not worth it: `--elastic-prefill 512`, another `--cpu-share`, the server's own work (22 to 40 ms a turn), the GEN
  line (12 ms). One call for 513 to 1,023 tokens: 0.45 s at 600, nothing at 900.

Not measured: a real OpenCode session replayed (the user chose not to dump prompts), Ornith 1.5, other cards, Linux.

## 15. A layer's experts copied in pieces, and the next layer's while this one runs: `--stage-next` (2026-10-25, branch `poly/stage-overlap`)

**Why the card waited.** Step 14 found the card idle while the host copied a layer's experts into pinned memory. The
profile shows why the host's copy never ran under anything: a turn that is taken up at a checkpoint has a mark where
the reply's turn begins (`--prompt-cache-message`, the server's `turn_at`), so `read()` takes every layer in two calls,
some 1,490 tokens and 11, and after the first one waits for the card to finish the layer (`cudaStreamSynchronize`,
77 ms in the 1,501-token turn) to save its state for the checkpoint. The second call then waits for its routing,
which is behind the layer on the card. So the engine's thread came to the next layer's copy only when the card was
done, and a layer took the host's copy (36 to 42 ms), then the upload (71 ms), then the products and the small call.
Within a layer the two copies did not overlap either: `kChunkBytes` was 512 MiB, more than a layer's 465 MB.

**What changed.**

1. **In pieces (the default).** `kChunkBytes` (`src/poly/runtime.hpp`) is 64 MiB: the workers copy the next piece of
   the layer into one pinned buffer while the other uploads, so the upload starts after the first 64 MiB and the
   host's copy runs under it. Only the order of the copies changes; the pinned staging memory is 0.9 GiB smaller
   (2 x 64 MiB). `Engine::stage()` became `put()`, which takes the staging buffer, the pinned pair (`Pinned`), the
   stream and the workers, so that a second copier can use it.
2. **`--stage-next` (opt-in).** A read of `--stage-ahead` tokens or more (1,024) gets a second staging buffer for the
   read (`Engine::lend_next()`): VRAM free above what `mind_vram()` keeps, else the expert cache's end, whose experts
   used least leave the cache (`shrink_cache()`), the same VRAM moved to the buffer's addresses as `--lend-staging`
   does. At a layer's first call that copies ahead, a thread of its own (with four workers, its own pinned pair and
   stream) copies the next layer's experts that are not cached (`plan_ahead()`) into the buffer this layer does not
   read, its upload waiting for the calls before to have read that buffer (`send_next()`); the next layer takes that
   buffer when it holds the experts `plan_ahead()` lists then (`take_next()`), and the card waits for the upload at the
   round it holds. After the read the buffer's VRAM goes back to the cache's end with the experts that left it
   (`end_next()`). One card that maps VRAM a piece at a time, MMQ (Qwen3.5 / 3.6). A first version started a thread a
   layer: the same times, but CUPTI ran out of buffers under Nsight Systems (115,500 records dropped); the thread is now
   started once and given a copy at a time.

**Same tokens.** The default path wrote v0.4.0's 96 tokens after the 2K prompt (`run_serve.py`, `--threads 8
--tail-skip 0 --expert-swaps 0 --vram-reserve-mib 1024`, md5 c2c344182a39589d07f590676a43f019 in four runs of the new
build and two of v0.4.0's, the builds in turns, and once more after the thread change), and read it in 4.3 s where
v0.4.0 took 5.7. With `--stage-next` the same run read in 3.6 s and wrote other tokens from the 8th on, the same in
three runs: the cache lent it 540 MiB (541 -> 247 experts), and the experts that left are computed in a staging round
instead of a run of cached slots, which splits their sums another way (as `--elastic-prefill` does). A build that
took the second buffer from free VRAM only (the cache untouched; a test edit, not kept) wrote v0.4.0's tokens with
`--stage-next`, read in 3.4 s: the copies ahead hold what the layers would have copied.

**Measured** on the RTX 3060 Laptop 6 GB, UD-Q4_K_M, the daily flags of 2026-10-25 (as step 14), a fresh copy of the
expert profile every run; old = v0.4.0's engine (kv-q8 d320b89e, `build-v040`), new = this build (`build-s15`) with
the same flags, and with `--stage-next`; the three in turns, each twice.

`test_scripts/turn_read.py --turns 300,900,1500,2500,5000` (the 37K conversation read fresh, then a tool answer at a
time, each turn taken up at the checkpoint before the prompt's last token), seconds the prompt took:

| Read | Old | New | New, `--stage-next` |
| ---: | --- | --- | --- |
| 37,433 (fresh) | 36.38, 36.39 | 34.94, 35.04 | **33.73, 33.73** |
| 301 | 1.47, 1.40 | 1.39, 1.37 | 1.41, 1.36 |
| 901 | 3.41, 3.32 | 3.24, 3.24 | 3.24, 3.24 |
| 1,501 | 6.40, 6.39 | 4.97, 4.97 | **3.88, 3.86** |
| 2,500 | 7.02, 7.04 | 5.58, 5.62 | **4.80, 4.79** |
| 5,000 | 10.71, 10.75 | 9.27, 9.30 | **7.78, 7.80** |

The build with the thread started once, a third run of `--stage-next`: 33.65, 1.46, 3.31, 3.88, 4.77, 7.82 s.

`test_scripts/agent_bench.py run` (35 answers; `--lend-staging --suffix-drafts 256 --cpu-multi --prompt-cache-message
2048` beside the script's flags):

| | Old | New | New, `--stage-next` |
| --- | --- | --- | --- |
| The prompts | 107.5, 108.4 s | 90.2, 89.7 s | **79.4, 79.8 s** |
| of them the 12 of 1,024 tokens or more | 79.9, 79.6 s | 62.6, 63.1 s | 53.1, 53.1 s |
| the 4 of 500 to 1,023 | 12.0, 12.0 s | 11.9, 11.9 s | 11.8, 11.7 s |
| The answers, tok/s | 94.9, 97.4 | 92.1, 96.9 | 95.2, 96.2 |
| All 35, wall | 171, 172 s | 156, 155 s | 142, 145 s |

`test_scripts/run_serve.py` with the 37K prompt and 250 tokens, read fresh: 36.1, 36.1 s -> 34.9, 34.8 -> **33.6,
33.5** with `--stage-next`; writing 67.6, 65.7 -> 70.9, 70.8 -> 69.1, 67.6 tok/s (30.0 to 32.2 ms a window in all
six), 56.3 to 57.7% of the experts from VRAM in all six.

The `--stage-next` reads in these runs: the cache lent 436 to 512 MiB in 2 to 20 ms and had its experts again in 77 to
90 ms; at the 5,000-token turn it had only 244 MiB left beside `--elastic-prefill`'s loan, the rest of the buffer came
from the VRAM kept free, and it was back in 49 ms. Every layer after the first took the copy made for it (39 of 39,
none for nothing).

**The profile** (`nsys profile -t cuda --cuda-graph-trace=node --cuda-flush-interval=500 -s none` around
`turn_read.py --turns 900,1500,2500`, as in step 14; `test_scripts/nsys_turn.py --prompt`). Seconds of the 1,501-token
turn (after 38.3K) and the 2,501-token one; old is step 14's profile:

| | Old | New | New, `--stage-next` |
| --- | ---: | ---: | ---: |
| 1,501 tokens: the prompt's time | 6.16 | 4.72 | 3.88 |
| the card busy | 79% | 97% | 97% |
| the card idle | 1.34 | 0.15 | 0.12 |
| copies to the card | 20.1 GB, 3.01 | 20.1 GB, 3.01 | 21.2 GB, 3.17 |
| copies with no kernel running | 2.91 | 2.65 | 1.80 |
| kernels with no copy running | 1.81 | 1.56 | 0.55 |
| copies and kernels at once | 0.10 | 0.36 | **1.38** |
| 2,501 tokens: the prompt's time | 6.82 | 5.38 | 4.79 |
| copies and kernels at once | 0.27 | 0.89 | **1.62** |

The pieces took the card's idle time away (the host's copy now runs under the upload); `--stage-next` puts most of the
products under the next layer's upload. A turn of 1,000 tokens or more is now about as long as its copies: 3.17 s of
the 3.88, 1.1 GB more than without it, the cache's lent 512 MiB and their way back.

**What the answers cost** (`test_scripts/quality.py`, tail skip 0, `--cpu-multi --lend-staging`, the new build without
and with `--stage-next` in turns): the most likely token changed at 0.93% and 1.33% of the 1,500 steps without, 1.07%
and 1.20% with, none where the reference was 60% or more sure; mean KL 0.00322, 0.00335 against 0.00356, 0.00320; the
reference's perplexity 1.1766, 1.1773 against 1.1777, 1.1766. As between two runs without it. Its prompts are read
fresh, and there `--stage-next` gave nothing where the read is one call: 1,342 tokens 3.30 and 3.28 s against 3.37 and
3.34, 1,716 tokens 3.39, 3.37 against 3.41, 3.41, 1,985 tokens 3.44, 3.44 against 3.49, 3.49 (`--elastic-prefill`
takes them in one call of 1,536 to 2,048, the engine's thread does not wait between layers, and the products of a
short context are small beside the loan's cost: 0.1 s and a layer's worth more to copy). It paid where the read is two
calls (a checkpoint every 2,048 tokens): 2,460 tokens 3.91, 3.90 -> 3.66, 3.53 s, 3,749 tokens 4.52, 4.53 -> 3.58,
3.57.

- **The pieces** take 1.4 s off a read of 1,024 tokens or more after a long conversation (1,501 tokens 6.4 -> 5.0 s,
  2,500 7.0 -> 5.6, 5,000 10.7 -> 9.3), 1.2 to 1.4 s off a fresh 37K read, 17% off the agent benchmark's prompts, and
  write the same tokens. Reads under 1,024 tokens go another way (the CPU computes most of their uncached experts):
  about 0.1 s faster.
- **`--stage-next`** takes another 1.1 s off the 1,501-token turn (4.97 -> 3.87 s, 40% off v0.4.0's 6.4), 0.8 s off
  2,500, 1.5 s off 5,000, 1.2 to 1.3 s off the fresh 37K and 10 s more off the agent benchmark's prompts (90 -> 79.6 s, 26% off
  v0.4.0's 108); the answers are written as fast. It moves the answers as much as two runs move without it. A read in
  one call without a checkpoint (a new conversation of up to 2,048 tokens) is not faster with it.
- Not done: setup does not write `--stage-next` (it is the user's choice), nor is it in the daily install. Not tested:
  other cards, a 4 GB card (where the cache has little to lend: the buffer then comes from VRAM below the reserve, as
  in the 5,000-token turn), AMD (HIP), Linux, Ornith 1.5, several cards (it is off there).

## 16. The main path on v0.5.0, and where the guesses come from (2026-10-26, kv-q8 eb5cde55; no engine change)

FastStrata's main path is Qwen3.6 Q4 (UD-Q4_K_M) with the 8-bit context cache (`--kv-q8`); UD-Q3_K_M and the 4-bit
cache are options measured after it (the user's decision, 2026-10-26). This step measures that path on the v0.5.0
engine as a reference for what comes next: `build-poly` from kv-q8, source `18fea077de671e9d`, the daily install's
engine; the daily config's flags (`--max-context 147456 --kv-q8 --prompt-batch 512 --tail-skip 6 --threads 8
--attn-split --graph-experts --elastic-prefill 1024 --lend-staging --stage-next --suffix-drafts 256 --cpu-multi
--prompt-cache-message 2048`), a fresh copy of the expert profile every run, `STRATA_CPU_STATS=1`. The RTX 3060 Laptop
6 GB, nothing else on the card.

| Prompt (`run_serve.py`) | Read in | Writing: tok/s; ms a window | Experts from VRAM | The CPU's experts |
| --- | --- | --- | --- | --- |
| 1,976 tokens, 300 written, two runs | 19.4 s (the model file not yet in the OS cache), 3.6 s | 67.4, 71.0; 29.4, 26.8 | 64.3%, 63.2% | 1.88 s (the second run) |
| 37,433 tokens, 250 written, two runs | 33.5 s, 33.5 s (1,117 tok/s) | 62.2, 63.0; 33.1, 32.9 | 57.6%, 58.7% | 1.87 s (the first run) |
| 139,056 tokens, 400 written, one run | 237.4 s (586 tok/s) | 55.5; 38.9 | 36.3% | 3.26 s |

The agent benchmark, two runs: all 35 answers at 81.9 and 84.3 tok/s (every written token over all the decode time),
2.21 and 2.24 tokens right a window; the prompts 84.4 and 85.4 s, the decode 71.1 and 67.7 s, of it the CPU's
experts 52.8 and 50.2 s (74%). Step 15's 79.6 s of prompts ran without `--prompt-cache-message`, which the
benchmark has no gateway frame for; step 11 measured it at about 0.15 s a prompt there, about 5 s for 35 prompts (not
measured in turns here).

**Where the guesses come from** (the agent benchmark's 70 answers by what they are, the tokenizer reading each one;
the day of step 12's prompts, `trace_run.py`, 400 tokens an answer):

| Text | Answers, tokens | Tokens right a window | Of the guesses offered, right | tok/s |
| --- | --- | ---: | ---: | ---: |
| Tool calls (agent benchmark) | 52, 7,778 | 3.22 | 87% | 89.4 |
| Other text in the agent's session | 10, 1,753 | 1.82 | 82% | 73.7 |
| A plain chat | 8, 2,006 | 0.80 | 81% | 71.7 |
| A tool call (day) | 1, 399 | 3.29 | 90% | 94.4 |
| Code: an edit, a test file (day) | 2, 798 | 1.51 | 86% | 84.7 |
| Code explained in words (day) | 2, 798 | 1.19 | 81% | 75.0 |
| Documents in Polish (day) | 6, 2,394 | 0.96 | 77% | 77.1 |
| Documents in English (day) | 2, 690 | 1.45 | 85% | 77.0 |

- **What the engine guesses is right 77 to 90% of the time, whatever the text; what differs is how much it dares to
  guess.** A tool call gets 3.2 tokens right a window, prose 0.8 to 1.0. The draft block guesses up to 3 tokens and
  the suffix index adds what repeats, so tool calls have little left to gain, and prose would need a better guesser,
  not a bolder policy: the guesses it does not make are the ones it would get wrong.
- So drafts from a tool call's structure (JSON keys, brackets) are put back: tool calls already write at 89-94 tok/s.
- The CPU's experts are still three quarters of the decode in the agent benchmark: what the cache holds and the RAM's
  speed set the writing speed on this laptop.

## 17. Parked conversations kept through an engine restart: `--conversation-disk` (2026-10-26 and 27, branch `poly/conv-disk`)

**Why.** Of the time the user's sessions of 21 to 23.10 spent reading prompts from their first token, 60% came after
an engine restart in a conversation in progress (step 14): 13 to 107 s a time, 69.5K tokens in 108 s. The
conversation cache is in the engine's RAM, and the engine is not asked to quit: the FastStrata Gateway ends the server
with `taskkill /F /T` (`_stop_polystrata_server()` in its `gateway/app.py`, at a model swap, at its close and at Stop),
which takes the engine down with the server, and a PC that restarts ends it too. So a save at exit would not do; the
cache has to be on disk before the end comes. Coming back costs little once the bytes are there: a conversation
parked in RAM comes back in 10 to 130 ms.

**The change.** With **`--conversation-disk DIR`** the engine keeps a copy of what its conversation cache holds in
`DIR`, and the next engine of the same model takes it up.

- After every answer (after its DONE line), the conversation in the engine has the rows it holds only in VRAM, up to
  its last checkpoint, copied to RAM as parking would copy them (`Conversations::hold()`), so they count in
  `--conversation-cache-mib` from then on and parking it later copies only what it read after that. Then what the
  cache holds is handed to a thread of the disk's (`ConversationDisk::commit()`, `src/poly/conversation_disk.cpp`),
  which writes it while the next request is waited for or read. The answer's own tokens, past the last checkpoint,
  are not kept, as parking does not keep them.
- The files mirror the cache: one for every blob (a checkpoint's state, a run of rows), which the conversations that
  share it share, and one for every conversation, naming its tokens up to its last checkpoint and its blobs. A blob
  is written once and never changed; every file is written under another name and renamed when whole, a
  conversation's after its blobs, and the blobs no conversation names any more are deleted after that, so an engine
  ended at any point leaves the last whole set. A file has a header and a checksum (Strata's `SessionHasher`, seeded
  with the key and the file's id). The thread runs at background priority for the CPU, the disk and the memory
  (`THREAD_MODE_BACKGROUND_BEGIN`): the pages it writes are the first Windows lets go, not the model's.
- At a start the engine takes the conversations whose files are all there and of their size as parked ones, the
  latest used first while `--conversation-cache-slots` and `--conversation-cache-mib` take them. Their bytes are read
  when a prompt first goes back to one (`ready()`), and their checksums checked then; a conversation with a blob
  missing or not as written is dropped there, and the prompt goes to the next best place, as without it.
- What the files are valid for: a subfolder of `DIR` for each model file (its name and a hash of its path), and in it
  `key.txt`: the model's file and the draft model's (path, size, last write), the engine's executable (its size and a
  hash of its bytes, read at the start), the bytes of a state and a row, `--kv-q8` / `--kv-q4`, `--max-context`,
  `--prompt-batch`, `--elastic-prefill` and `--elastic-batch`, and what changes how the model computes (`--tail-skip`,
  `--weight-cut`, `--defer-experts`, `--attn-split`, `--no-gpu-experts`, `--layer-split`). Where the key differs, the
  subfolder's files are deleted. Options that change only how fast it goes (threads, `--graph-experts`,
  `--cpu-multi`, staging), what is guessed, or the cache's sizes are not in it. A lock file keeps a second engine
  out of a subfolder in use: that one runs without the disk and says so.
- Room: `--conversation-disk-mib N` (default 4,096, or `--conversation-cache-mib` when that is less; the runs below
  were made with the daily 12,288, before that default, and never held more than 3.1 GiB), and
  `--conversation-disk-min-free-mib N` of the volume kept free besides the files (default 10,240), looked at every
  time: the latest used go first, the oldest are left out. So each PC holds what its disk has room for.
- It needs `--conversation-cache-mib` and slots: it keeps what the cache holds. Without the flag nothing of it runs
  (`hold()`, `store()` and `adopt()` return at once, and every blob is in RAM as before).
- `conversations_test` (`glm_conversations_test`, the fake engine whose state is a hash of the tokens read) restarts
  the engine and the cache at random points of the random prompt orders of `any_order()`, the reads given up part
  way among them: the engine always holds what reading the prompt from its first token gives. Also a key that
  changed, a conversation's file cut short, a garbled blob, a file left half written, the lock and the limit.
  64,029 checks (55,321 before).

**The same tokens.** Without the flag: the 2K prompt and 96 tokens (`run_serve.py`, `--threads 8 --tail-skip 0
--expert-swaps 0 --vram-reserve-mib 1024`), the old engine (kv-q8 7ca2409d built here the same day, `build-conv-old`)
and the new one in turns, twice each: md5 120ea304dedaf33dba0f78348d1fd253 all four times, and v0.5.0's local engine
(`build-s15`, the daily install's) the same. Step 15's c2c344... was another day: the pack's expert profile, which the
daily server writes back, chose other experts for the cache (541 in VRAM here).

After a restart (`test_scripts/conv_disk.py check`, the cache fixed: the daily flags and `--tail-skip 0
--expert-swaps 0 --vram-reserve-mib 1024`). With the daily flags a prompt read fresh lends the whole expert cache to
`--elastic-prefill` (541 -> 0 experts, 542 back after the read), so its answer runs on another cache than that of an
engine that read nothing, and the 2K prompt again after a restart wrote other tokens from the 45th. So the check
runs without the three options that lend the cache (`--elastic-prefill`, `--stage-next`, `--lend-staging`):

| Prompt | The prompt again, a fresh engine with the disk | The next turn after a restart |
| --- | --- | --- |
| 1,976 tokens, 96 written | taken up at 1,975 (1 token read): the same 96 tokens as the prompt read whole | 1,500 tokens more: the same 96 tokens as two turns in one engine (two runs, the same between them) |
| 37,433 tokens, 96 written | taken up at 37,432: the same 96 tokens | 3,000 tokens more: the same 96 tokens |

With the daily flags the next turn's two references (two turns in one engine) differed from each other from the 67th
token, and the run after a restart wrote the tokens of one of them to the end.

**Measured.** `test_scripts/conv_disk.py restart`: a conversation of 40,000 or 70,000 tokens (the 37K prompt, then
tool answers of source files, as `turn_read.py` makes them) read fresh, 16 tokens written; the engine ended as the
Gateway ends it (`taskkill /F /T`), once its writes were done (the disk's "wrote" line); a new engine started; the next
turn sent: the prompt before and a tool answer of 3,000 tokens, without the 16 tokens (the server's next prompt leaves
an answer's thinking out, as in `turn_read.py`). The daily flags of 2026-10-26 (`--max-context 147456 --kv-q8
--prompt-batch 512 --tail-skip 6 --threads 8 --attn-split --graph-experts --elastic-prefill 1024 --lend-staging
--stage-next --suffix-drafts 256 --cpu-multi --conversation-cache-mib 12288 --conversation-cache-slots 8
--prompt-cache-message 2048`), a fresh copy of the expert profile for the first engine (the second reads what the first
left); the folder on the laptop's SSD (C:). Old = v0.5.0's source built here (`build-conv-old`), new = this branch with
`--conversation-disk`; old, new, old, new; then one run of each with the next turn sent to the first engine (no
restart). The RTX 3060 Laptop 6 GB, nothing else on the card, 2026-10-26.

| | Old | New, `--conversation-disk` | No restart (old; new) |
| --- | ---: | ---: | ---: |
| 40K: the next turn's first token after the GEN line | 39.98, 40.00 s | **5.52, 5.52 s** | 5.17; 5.21 s |
| taken up at; tokens read | 0; 43,000 | 39,999; 3,001 | 39,999; 3,001 |
| of the new engine's prompt time: the disk read (519 MiB) | | 0.17 s | |
| 70K: the next turn's first token | 83.01, 83.11 s | **7.27, 7.18 s** | 6.50; 6.49 s |
| taken up at; tokens read | 0; 73,000 | 69,999; 3,001 | 70,000; 3,000 |
| of the new engine's prompt time: the disk read (862 MiB) | | 0.58 s | |
| The engine's start, to READY | 3.1, 3.1 s (40K); 3.2, 3.2 s (70K) | 3.2, 3.2 s; 3.3, 3.3 s | |
| The first read (fresh), 40K; 70K | 36.5, 36.6 s; 78.3, 78.6 s | 36.6, 36.6 s; 78.4, 78.4 s | |

After a restart the turn costs what it costs without one, and the disk's read: 0.3 s more at 40K, 0.7 s at 70K. The
start is 0.1 s longer: the folder's files and the key, of which 0.14 s, most of it the executable's hash (66 MB from
the file cache).

What the writing costs, on the same runs:

| | 40K | 70K |
| --- | ---: | ---: |
| The engine's thread after the first answer: rows copied to RAM (`hold()`), then `commit()` | 456.5 MiB in 81, 84 ms; 0.3 ms | 798.9 MiB in 163, 182 ms; 0.3 ms |
| On disk, the conversation | 833 MiB in 8 files | 1,175 MiB in 8 files |
| Written in the background after that answer | 834 MiB in 0.87, 0.75 s | 1,176 MiB in 1.22, 1.34 s |
| After the next turn (3,000 tokens) | 160 MiB in 0.20 s (34 MiB of rows, the rest two new checkpoints, two old ones deleted) | 160 MiB in 0.20 s |
| The engine's private bytes after the first answer, old -> new | 7,191 -> 7,643 MiB | 7,200 -> 7,999 MiB |

The RAM is the rows of the conversation in the engine, held as if it were parked: they count in
`--conversation-cache-mib`, which parking would fill with them anyway. A state is 62.9 MiB with Qwen3.6, so a turn
writes its new rows (11.7 KiB a token) and one state for each checkpoint it took: 100 to 300 MiB a turn of an agent
session.

An engine ended at once after its DONE line, while 833 MiB were on their way (`--early`): the next one found no
conversation (its file was not written yet), deleted the five blobs written so far, and read the 43,000 tokens from
their start (39.99 s). Nothing else went wrong.

**What the writing costs an agent's answers** (`test_scripts/agent_bench.py run`, 35 answers in one engine, the
daily flags of step 16 with `--lend-staging --stage-next --suffix-drafts 256 --cpu-multi --prompt-cache-message 2048`;
new with `--conversation-disk` on a fresh folder; old, new, old, new, old, new, 2026-10-27). The first run, an old
one, came after the PC had been off, with the model's file not yet in the OS cache (prompts 101.8 s, answers 75.6
tok/s), and is left out:

| | Old | New, `--conversation-disk` |
| --- | --- | --- |
| The 35 answers, tok/s (every token over all the decode time) | 89.7, 93.3 | 89.4, 96.0, 87.4 |
| ms a window | 43.1, 40.7 | 37.5, 42.2, 36.5 |
| The prompts | 82.3, 82.7 s | 84.2, 80.9, 79.6 s |
| The engine's thread after an answer (`hold()` and `commit()`) | | 24 ms at most |
| Written in the background | | 6,829 MiB in 158 files (195 MiB an answer), 12.3 to 13.3 s of the thread's time; 60 files deleted |
| On disk at the end | | 8 conversations, 3,059 MiB |
| Waited for at QUIT | | 0.4 s |

The answers are written as fast and the prompts read as fast as without it, within the spread of the runs (the
tokens written move from run to run with `--tail-skip 6`, as before).

**Through the server** (`test_scripts/conv_disk.py server`): `serve/server.py` with a copy of the daily config, this
build, the daily flags and the disk, port 18098; a chat of four source files (36,717 tokens) and 16 tokens written in
33.1 s; the server's process tree ended with `taskkill /F /T` 5 s later, as the Gateway ends it (the engine gone 2.7 s
after); the server started again (3.5 s to its `/health`), and the chat's next turn (the answer and a new question,
36,753 tokens) answered in 1.64 s, the server's usage saying 36,710 of them cached: the engine read 482 MiB of the
conversation from the disk in 182 ms and the 43 tokens after it.

**The release's engine** (2026-10-27): v0.5.0's zip (`strata-poly-windows-x64-f8247c52a4fa5516.zip`) against v0.6.0's
(`strata-poly-windows-x64-b2b4ecb4224540ea.zip`, five archs, built from the release tree df91582), in turns, on the
same laptop. Without the flag (`run_serve.py`, the 2K prompt, 96 tokens, `--threads 8 --tail-skip 0 --expert-swaps 0
--vram-reserve-mib 1024`): md5 120ea304dedaf33dba0f78348d1fd253 in all four runs. With the daily flags (no disk):

| | v0.5.0 zip | v0.6.0 zip |
| --- | --- | --- |
| 1,976 tokens, 300 written: read; tok/s; ms a window | 3.5, 3.5 s; 74.4, 75.3; 28.3, 27.6 | 3.5, 3.5 s; 78.0, 76.3; 28.2, 27.6 |
| 37,433 tokens, 250 written: read; tok/s; ms a window | 33.3, 33.5 s; 67.8, 67.2; 30.9, 30.4 | 33.4, 33.5 s; 67.4, 65.8; 30.8, 27.8 |

The same as v0.5.0's, within the runs' spread (one of the four fixed-cache runs, the new zip's first, wrote at 39.9
tok/s where the others 48.4 to 49.5, the same tokens). With `--conversation-disk`, the 40K restart of the table above:
the next turn's first token after 5.56 s (taken up at 39,999, 3,001 tokens read), the start 2.6 s.

- **`--conversation-disk` makes an engine restart cost a long conversation what a turn costs without one, and the
  disk's read**: the next turn's first token after 5.5 s where 40.0 at 40K, 7.2 s where 83.0 at 70K. The tokens
  after a restart are the tokens without one, where the cache's experts are the same.
- It writes 0.8 to 1.2 GB of a 40K to 70K conversation in the background after its first answer, then 100 to 300 MiB
  a turn; the conversation in the engine counts in `--conversation-cache-mib` as soon as it has answered.
- Setup writes it from v0.6.0 (`poly_speedups()`): on NVIDIA, with the conversation cache on, where the data folder's
  disk has 20 GB free, `--conversation-disk <the data folder>\conversations --conversation-disk-mib 4096`. A
  conversation takes 11.4 MiB a 1,000 tokens and up to six checkpoints of 63 MiB, about 2.0 GiB at the whole 144K
  context, so 4 GiB hold that and another long one. It is not in the daily install.
  Not tested: a PC restart (the files are written the same way; a file torn by a power cut fails its checksum and is
  dropped), a hard disk, other cards, Linux (the lock and the rename have their own code there), Ornith 1.5, AMD
  (host code), several conversations after a restart beyond the fake engine's test, the Gateway itself in front of
  the server.

## 18. What a window costs by its width, every guess right: whether a DFlash drafter can pay here (2026-11-01, the v0.6.0 engine; no engine change)

Step 16 ended with prose needing a better guesser: the draft block and the suffix index get 0.8 to 1.0 tokens right
a window there, tool calls 3.2. z-lab's DFlash drafter for this model (`z-lab/Qwen3.6-35B-A3B-DFlash`, Apache-2.0,
772 MB in BF16: 6 layers of 2048 that read 8 of the model's layers, a block of up to 16 guesses in one pass) gets a
mean of 4.3 tokens a window of 8 on MT-Bench and 5.4 on HumanEval (its model card: B200, greedy, thinking on), and
Project Maya (`mw00/project-maya`) runs a DFlash drafter for GLM-5.3 on a Strata engine, with the warning that where
the experts come from RAM, checking the guesses can cost more than they save. This step measures the half that
belongs to this PC: what a window of W tokens costs when all W are the model's own.

**How** (`test_scripts/window_cost.py`, new). The daily install's engine (`C:\tools\FastStrata\engine-poly\
strata-poly.exe`, the v0.6.0 zip) and its Qwen3.6 flags (`--max-context 147456 --tail-skip 6 --threads 8 --kv-q8
--prompt-batch 512 --attn-split --graph-experts --elastic-prefill 1024 --lend-staging --stage-next --suffix-drafts
256 --cpu-multi --prompt-cache-message 2048`), a fresh copy of the expert profile every run, `STRATA_CPU_STATS=1`.
Three prompts: prose (`quality-prose.ids`, 1,716 tokens), code (`prompt-code-2k.ids`, 1,976) and the engine's source
(`prompt-engine-37k.ids`, 37,433). A run with the daily flags writes the greedy answer (320 tokens): today's speed.
Then for W = 1, 2, 3, 4, 6, 8 (8 is the most the engine takes, `DraftPolicy::kMaxT`): `--no-draft --window W`, the
answer as `--follow` and the prompt with the answer as `--suffix-corpus`, so the suffix index fills every window with
the answer's next tokens and is right each time (40 windows of 8, 80 of 4, 107 of 3). `--no-draft` for every width,
because DFlash takes the draft block's place and with `--window 1` the engine does not load the block. While these
ran, `test_scripts/vram_hold.py` held 600 MiB (the drafter in Q8_0 and its caches, an estimate); W = 8 ran once more
without it. Two rounds, the widths in turns (the second backwards); 45 runs, no other program on the card.

**A round** (the decode time over the windows; two runs each; the CPU's experts from `STRATA_CPU_STATS`):

| | W = 1 | 2 | 3 | 4 | 6 | 8 | 8, nothing held |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prose: ms a round | 16.3, 16.3 | 22.8, 23.8 | 31.1, 29.0 | 37.6, 34.7 | 53.2, 50.6 | 62.6, 62.5 | 62.9, 62.4 |
| prose: tok/s | 61.1, 61.1 | 87.6, 83.6 | 95.8, 102.6 | 106.1, 114.8 | 111.0, 116.8 | 127.4, 127.7 | 126.9, 127.9 |
| prose: the CPU's experts a round; their ms | 77; 5.8, 6.0 | 145; 10.2, 11.7 | 222; 16.7, 14.6 | 292; 21.8, 18.8 | 444; 33.7, 30.8 | 600; 39.2, 39.6 | 602; 39.9, 38.7 |
| code: ms a round | 16.1, 15.7 | 24.7, 22.9 | 30.3, 32.0 | 40.5, 40.6 | 51.0, 50.2 | 62.9, 68.7 | 63.8, 62.1 |
| code: tok/s | 62.1, 63.5 | 80.7, 87.1 | 98.5, 93.2 | 98.5, 98.2 | 115.7, 117.7 | 126.8, 116.1 | 125.0, 128.4 |
| 37K: ms a round | 19.2, 18.0 | 28.6, 25.9 | 36.9, 33.8 | 41.4, 43.7 | 55.7, 62.7 | 69.8, 70.3 | 69.4, 73.9 |
| 37K: tok/s | 51.9, 55.3 | 69.7, 77.0 | 80.7, 88.1 | 96.3, 91.3 | 106.0, 94.2 | 114.2, 113.5 | 115.0, 108.0 |
| 37K: the CPU's experts a round; their ms | 116; 8.2, 7.1 | 214; 16.0, 13.0 | 320; 22.7, 19.2 | 426; 26.5, 29.3 | 603; 38.5, 46.9 | 785; 51.3, 51.1 | 790; 50.4, 55.0 |

Today, the daily flags on the same answers (the draft block and the suffix index guessing as they do): prose 57.0
tok/s, 1.63 tokens a round of 28.6 ms; code 67.6, 2.00 tokens a round of 29.5 ms; 37K 61.2, 2.13 tokens of 34.8 ms.
One run each, and the first ones after the model file was read into the OS cache: step 19 ran the same prompts with
the same flags twice and got prose 71.0 and 67.8 tok/s and code 73.3 and 71.6 (the CPU's experts at 29.9 GB/s where
this prose run had 23.3). These "today" numbers are low; the window costs (two rounds in turns) agree between rounds.

- **A window costs about 6.5 to 7 ms more a token, at every width**: the experts outside VRAM that a window needs
  grow with its tokens (77 a round at W = 1, 600 at W = 8 on prose: the tokens one after another share few of them),
  and the CPU computes them at the same speed whatever their number (39 ms a round of 8). What a wide window saves
  is the card's part, about 10 ms a round at W = 1 and 23 ms at W = 8.
- **The ceiling of any guesser on this laptop**: 127 tok/s after 2K and 114 after 37K, with all 8 right.
- **600 MiB held did not change the decode**: the same 1,001 experts in VRAM at 2K, 768 and 775 after the 37K read,
  the same speed. The held VRAM came out of the room the engine keeps for the attention cache to grow toward 144K and
  out of what a prompt read borrows (802 MiB lent from the cache against 674). So up to 37K a drafter of that size
  costs this card nothing in speed; at 144K with `--kv-q8` there is no room (0.17 GiB of experts were the margin),
  and on this 6 GB laptop it would mean about 90K with `--kv-q8` (0.6 GiB at 11.7 KB a token is about 54K tokens)
  or the lossy `--kv-q4`. Not measured at 144K.
- Without the draft block and with windows of one token (`--no-draft --window 1`, 600 MiB held) prose is written at
  61.1 tok/s; the window-1 engine also has 1,109 experts in VRAM against 963. That looked faster than today's 57.0,
  but against step 19's runs of the daily flags (71.0, 67.8) it is slower: the block pays on prose too.

**What DFlash would give here** (an estimate; nothing of the drafter is built). Each guess right with the chance q
given the one before (q from z-lab's tokens a window of 8: 0.813 for MT-Bench, 0.881 for HumanEval; the 16-token
block's numbers then come out 5.15 and 7.29 against z-lab's 5.12 and 6.80), a window of W writes (1 - q^W) / (1 - q)
tokens; a round costs the measured ms plus the drafter's, 3 to 4.5 ms (0.39B weights in Q8_0 read once, about 1.4 ms
at this card's 336 GB/s, and the model's output head for the guesses, about 1.4 ms; not measured). With q 0.05 lower
as well, for a Q4 model and text unlike z-lab's:

| | Today | DFlash, the best W | q - 0.05 |
| --- | ---: | --- | --- |
| prose (MT-Bench's q) | 57.0 tok/s | 74 to 77 tok/s at W = 4 (+30 to 35%) | 69 to 71 (+20 to 25%) |
| code (HumanEval's q) | 67.6 | 81 to 83 at W = 6 (+20 to 23%) | 72 to 74 (+7 to 9%) |
| 37K (HumanEval's q) | 61.2 | 71 to 73 at W = 4 to 8 (+16 to 20%) | 66 to 68 (+8 to 11%) |

- On this laptop DFlash would pay most where FastStrata is weakest (prose, +20 to 35% by these numbers) and least on
  code after a long prompt; the 16-token block is of no use here: the best window is 3 to 6, because each token more
  costs the CPU as much as the first. A card that holds more experts pays less a token more and would gain more.
- Not known and needed before building it: the drafter's real hit rate with this Q4 model on these texts (Polish
  documents, the agent's tool calls, where the suffix index already gets 3.2 a window), and its real cost a round.
  One prompt of each kind, 320 tokens, two runs a width; at 37K the spread is wider (W = 6: 55.7 against 62.7 ms).
- **Superseded by step 19**: with the drafter's real hits on this Q4 model and today's speed measured twice, DFlash
  comes out at 0.91 to 1.11 times today's writing in the daily use, not +8 to +35%.

## 19. The DFlash drafter's real hits with this Q4 model, and what they give here (2026-11-01; no engine change)

Step 18 took the hit rate from z-lab's model card (a BF16 model on English benchmarks). This step measures it with
the daily install's model file on our prompts, and measures today's guesses on the same prompts again.

**How** (`test_scripts/dflash_accept.py`, new). The drafter `z-lab/Qwen3.6-35B-A3B-DFlash` (revision f181eece,
`model.safetensors` sha256 1fb90ef5...72b7, the one Hugging Face lists) converted to Q8_0 (421 MB) by
`third_party/llama.cpp/convert_hf_to_gguf.py` with the tokenizer and config of `Qwen/Qwen3.6-35B-A3B` (revision
995ad96e) as `--target-model-dir`. Our `third_party/llama.cpp` has upstream llama.cpp's DFlash (PR #22105, merged
2026-06-28: `--spec-type draft-dflash`, the drafter's sliding-window layers, the `qwen35moe` model with its recurrent
state rolled back after a rejected guess). A llama-server for the CPU built from a copy of it on D: (the vendored tree
has no `tools/ui`; the copy has a stub of it, so the server serves the API only) ran
`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` with the drafter, `--spec-draft-n-max 15 -t 8 -lv 4`. For every answer the server
logs the share of rounds that took the guess at each of the 15 places (`acc per pos`); the tokens a round of a
window of W are 1 + the first W - 1 shares. The CPU's speed does not enter: only which guesses the model takes.

Daily use was checked in the FastStrata Gateway's code first: for Qwen it ends every prompt with `<think>\n`
(`app.py`; its `thinking` setting is read for Gemma 4 only), so every answer thinks first, and it samples with the
daily install's temperature 0.6, top_p 0.95, min_p 0.05. The `test_scripts/*.ids` prompts end with an empty thinking
block (`<think>\n\n</think>\n\n`, thinking off), and so did steps 16 and 18. Each prompt ran thinking on with the
Gateway's sampling (seed 1, top_k 20 as the engine's default), thinking on greedy, and thinking off greedy (the 37K
prompt, whose reading took 22 minutes on the CPU, thinking on only); 320 tokens an answer. Today's engine and flags
(the v0.6.0 engine of the daily install, step 18's flags) ran the same forms twice, in two rounds. Nothing else ran
on the PC (24 llama.cpp answers and 46 of ours, none disturbed).

**Tokens a round, thinking on, the Gateway's sampling** (daily use). Today: the draft block and the suffix index,
the mean of the two runs. DFlash at W: from the drafter's shares; its tok/s on our engine with step 18's ms a round
(2K: 30.6 at W = 3, 38.4 at 4, 51.3 at 6, 64.2 at 8; 37K: 35.4, 42.5, 59.2, 70.1) and 3 ms a round for the drafter
(an estimate; with 4.5 ms the last column is 0.03 to 0.05 lower):

| Prompt | Today: tokens a round; tok/s (runs) | DFlash at W = 2, 3, 4, 6, 8, 16 | DFlash, best W: tok/s | Against today |
| --- | --- | --- | --- | ---: |
| writing tests (`quality-test`, 1.3K) | 2.38; 71.9 (74.0, 69.7) | 1.82, 2.42, 2.87, 3.53, 3.90, 4.18 | W 3: 72.0 | 1.00 |
| prose (`quality-prose`, 1.7K) | 2.44; 72.0 (73.1, 70.9) | 1.74, 2.32, 2.79, 3.40, 3.79, 4.09 | W 3: 69.1 | 0.96 |
| an edit (`quality-edit`, 3.7K) | 2.41; 71.7 (71.8, 71.6) | 1.84, 2.58, 3.23, 4.33, 5.19, 7.42 | W 6: 79.7 | 1.11 |
| a tool call (`quality-tool`, 2.5K) | 3.08; 74.7 (72.8, 76.6) | 1.76, 2.29, 2.70, 3.20, 3.52, 4.04 | W 3: 68.2 | 0.91 |
| a Polish note (`doc-notatka`, 2.4K) | 2.85; 70.6 (72.6, 68.6) | 1.87, 2.55, 3.02, 3.76, 4.20, 4.76 | W 3: 76.0 | 1.08 |
| a Polish report (`doc-raport`, 9.7K) | 2.67; 71.5 (72.3, 70.8) | 1.80, 2.31, 2.63, 3.05, 3.23, 3.39 | W 3: 68.7 | 0.96 |
| code (`prompt-code-2k`, 2.0K) | 2.56; 73.3 (74.8, 71.8) | 1.78, 2.37, 2.79, 3.33, 3.64, 3.94 | W 3: 70.6 | 0.96 |
| the engine's source (37.4K) | 2.61; 60.8 (57.6, 64.1) | 1.79, 2.28, 2.61, 2.94, 3.07, 3.18 | W 3: 59.4 | 0.98 |

Greedy, thinking on: DFlash 0.91 to 1.04 of today (16 tokens a round: 3.42 to 6.12; prose 4.76, code 4.76, the tool
call 6.12). Thinking off, greedy: 0.70 (the Polish note: 1.55 tokens a round even at 16) to 1.24 (the edit, which
copies the source: 10.6 at 16, best W 8: 104.2 tok/s against 84.2); prose 2.19 at 16, 0.88.

- **On this laptop DFlash would not make writing faster**: 0.91 to 1.11 of today in the daily use, about the same in
  the mean; nowhere the +8 to +35% step 18 estimated. Not to be built for the main path.
- **Why**: today's guesses already give 2.4 to 3.1 tokens a round with thinking on (step 16 measured thinking off:
  0.8 to 1.0 right a window on prose; thinking text is easier), and here a window costs 6.5 to 7 ms a token more, so
  the best window is 3 tokens, where DFlash's 2.3 to 2.6 are no more than today's, and its own pass costs time on top.
- The drafter's hits with thinking on are close to z-lab's (prose greedy 4.28 a window of 8 against MT-Bench's 4.33;
  code 4.22 against HumanEval's 5.35); thinking off they fall (prose 2.19, Polish 1.55), and the Gateway's sampling
  takes away a part (prose 4.76 -> 4.09 at 16).
- Where it could pay: a card whose experts mostly sit in VRAM, where a token more in a window costs far less than
  here and windows of 8 to 16 are cheap; not measured. And edits and copied code with thinking off (1.24).
- Today's engine with thinking on writes 70.6 to 74.7 tok/s after 1.3K to 9.7K and 57.6 / 64.1 after 37K (the daily
  use; steps 16 and 18 measured thinking off).
- Not measured: the drafter on the card and its real cost a round, DFlash beside the suffix index (the better guess
  each round), other cards, Ornith 1.5. The 37K row is one prompt; 320 tokens an answer.

The tools stay on D: (`D:\fs-dflash`: the drafter, its GGUF, the converter's venv, the llama.cpp copy and its build,
about 2.3 GB); nothing of it is in the repository or the daily install.

## 20. Qwen4's attention caches in pinned RAM, only the newest positions on the card: `--kv-stream N` (2026-12-04, branch `poly/qwen4`, commit 20dcc32d; measured by the session that wrote it)

**Why.** This step is about Qwen4-35B-A3B UD-Q4_K_XL, not Qwen3.6. With `--kv-q8` it takes 11,520 bytes a position
on the card: the Q8 rows of its 10 sparse-attention layers and the indexer's pooled keys. At 147,456 that is 1.6 GB of
the 6 GB card. While a 146,912-token prompt was read, no expert was left in VRAM and 0 MiB was free. Qwen4's sparse
attention (QSA) does not read the whole cache for a token: it reads the 512 blocks of 4 positions its indexer selects,
plus the newest positions. The rows it does not select need not be on the card. Maya's `--kv-streaming on` on the
localai1 server keeps the newest 32,768 positions on the card and the whole cache in pinned RAM, and there a 1M
context wrote and read at the speeds of 256K held whole.

**The change.** `--kv-stream N` is opt-in and for Qwen4 only (`Capabilities::kv_stream`). N is 4,096 or more and a
multiple of 4.

- **Where the cache lives.** Each sparse-attention layer keeps a ring of N + 64 rows on the card: a position's row
  sits at the position mod the ring's size, and the 64 spare rows cover a window's rollback.
  - The whole cache sits in pinned RAM, allocated for `--max-context` at load. With Q8 that is 1,088 bytes a position
    and layer: 0.7 GB at 65K, 1.6 GB at 147K, 2.85 GiB at 262K and 5.3 GiB at 524K for the 10 layers.
  - The indexer's pooled keys (64 bytes a position) stay whole on the card.
- **Writing rows.** A call's new rows go to the ring. An asynchronous copy on the engine's stream puts the same rows in
  the cache in RAM.
- **Reading past the window** (`qsa_attend_streamed()`, `src/poly/kernels_qsa.cu`). For a call that reaches past the
  window:
  - `qsa_stream_plan` lists once the blocks before the window that any of the call's tokens selected.
  - `qsa_stream_gather` copies them from pinned RAM through UVA into a staging area on the card: 8,208 blocks, 36 MB
    with Q8.
  - The attention reads the window's rows from the ring and the others from staging. It reads the same bytes as from
    a whole cache, so the results are the same in bits.
  - A call whose blocks do not fit in staging goes in parts of 16 tokens, with the same split.
- **Saved and loaded rows** (the conversation cache, checkpoints) go to and from the cache in RAM. When the ring lacks
  the window, `ring_sync()` fills it again from there: after a load, after a rollback past the 64 spare rows, or after
  another conversation.
- **Where the VRAM goes.** The VRAM the cache no longer takes goes to the expert cache: `kv_alloc()` takes a cap of
  rows, and `cover()` maps no more than that. Without the flag both are as before.

**Checked.**

- **The attention alone.** `poly_qsa_stream_test` (new, needs a card) runs 140,000 positions with random selections
  and compares a whole cache against ring + RAM + staging.
  - The output is the same byte for byte in Q8, fp16, Q4 values and Q4.
  - Covered: windows of 4,096 to 32,768, calls of 1 to 3,000 tokens, calls across the window's start, and the
    in-parts path.
- **The whole engine.** `poly_qwen4_state_test` with every expert on the CPU (so the experts' placement cannot
  differ), `--kv-stream 4096` against without it, at 3,002 and 12,002 positions.
  - The logits are identical (`cmp`).
  - Each state check gives the same result with and without the stream: a prompt read twice, `load_state`, another
    sequence in between, the rows with the pooled keys, and windows rolled back.
  - **Open, not caused by this step:** check D2 (a window of 4 with three guesses right, kept 3) fails at 12,002 with
    the stream and without it alike (2 of 24 steps the same in bits, largest logit difference 3.29) and passes at
    3,002. It is an issue of the Qwen4 path from before this change.
- **Qwen3.6.** `prompt-code-2k` gives the same tokens as the `engine-poly` build (`test_scripts/qwen4_wp1_q36_check.sh`).
  `prompt-short-46` differs, but the old build gives different tokens on it from one run to the next too.

**Measured.** RTX 3060 Laptop 6 GB, 60 GB RAM, Qwen4-35B-A3B UD-Q4_K_XL.
- Flags: `--kv-q8 --no-draft --elastic-prefill 0 --threads 8`, tail skip 0, prompt batch 512, 256 tokens written. With
  the stream, `--kv-stream 32768`.
- Tool: `test_scripts/fit_run.py`, run by `test_scripts/qwen4_kvstream_fit.sh`, `_turns.sh` and `_524k.sh`.
- "Experts" is the routed experts in VRAM while the prompt is read.

| Context (prompt tokens) | Reading: whole / stream | Writing, tok/s: whole / stream | Experts: whole / stream | RAM available, at least |
| --- | --- | --- | --- | --- |
| 37,600 (37,056) | 50.6, 50.6 s / 52.9, 52.9 s | 31.2, 31.3 / 31.5, 32.3 | 434 / 434 | |
| 65,536 (64,992) | 157.3 (a), 86.6 s / 93.5, 93.4 s | 26.5, 27.9 / 27.1, 27.5 | 312 / 434 | 22.6 / 21.9 GB |
| 147,456 (146,912) | 242.6 s / 251.2 s | 25.5 / 27.6 | 0, 0 MiB free / 405, 510 MiB free | 21.5 / 19.9 GB |
| 262,144 (261,600) | not run (b) / 625.7 s | not run / 24.1 | not run / 376 | 18.2 GB |
| 524,288 (523,744) | not run (b) / 1,316.3 s | not run / 21.4 | not run / 312 | 14.8 GB |

(a) The first run after the Qwen3.6 engine had run. The same pair in reverse order gave 86.6 s. The cause is not
known: a cold file cache is a guess, not measured. (b) At 147K the whole cache already left 0 MiB free.

**What it gives.**

- **Writing:** +1 to +3% at 37K, -1 to +4% at 65K, and +8% at 147K, where the whole cache left no expert on the
  card. At 262K and 524K, which this card cannot hold whole, it writes 24.1 and 21.4 tok/s.
- **Reading:** 3.5 to 8% slower at 37K to 147K. The gather from pinned RAM costs time in calls past the window.
  - In `poly_qsa_stream_test`, one layer's attention of one token took 0.37 ms streamed against 0.03 ms from VRAM.
  - That test uses random selections (no locality), about 3.7 ms a token over the 10 layers. The engine's own
    selections were not profiled.
- **RAM:** the engine's private bytes grow from 7.94 GB (147K, whole cache) to 13.36 GB (524K, stream). The pinned
  copy is the largest part of that.

So it is for long contexts: from about 147K up, and for contexts the card cannot hold otherwise. Below that it costs
some reading time and gives little.

**Not yet measured or built:**
- agreement with llama.cpp on the long prompts with the stream (done in step 21: as close as the whole cache);
- `--elastic-prefill` with Qwen4;
- a cache of recently gathered blocks;
- the cache of Qwen4's MTP block (MTP is not built yet);
- setup choosing the flag;
- the D2 failure above.

Upstream PolyStrata's `--basinkv` (df2c3ff30) does a similar job differently: it keeps 2,048 positions on the card and
picks the cold blocks with its own index, which approximates QSA's choice. Step 21 compares it with this step.

## 21. Qwen4 on upstream PolyStrata's engine, with this step's gather in its `--kv-resident` (2026-12-04 and 05, upstream df2c3ff30 + branch `faststrata/qwen4-engine`, commit dccbcd51)

**Why.** Upstream PolyStrata's engine runs Qwen4 too (df2c3ff30, 2026-12-04), with its MTP block, which ours does not
have yet. This step compares the two engines on the laptop, and then moves step 20's gather into upstream's
`--kv-resident`, which was exact but slow.

**How it was measured.** RTX 3060 Laptop 6 GB, 60 GB RAM, Qwen4-35B-A3B UD-Q4_K_XL, 256 tokens written,
`--prompt-batch 512 --threads 8`, greedy, the expert profile copied for each run. The engines ran in turns, two rounds.
- Ours: build-poly with `--kv-q8 --no-draft --tail-skip 0 --elastic-prefill 0`.
- Upstream: its own build of df2c3ff30 with `--kv q8_0`. MTP is upstream's default; `--no-draft` turns it off.
- Tool: `test_scripts/up_run.py`, run by `test_scripts/up_step1.sh`, `up_step2.sh`, `up_rest.sh`, `up_step3.sh`,
  `up_next.sh`, `up_reserve.sh`, `up_f.sh` and `fs_speed.sh`. Agreement with llama.cpp on the same GGUF:
  `test_scripts/quality.py` and `test_scripts/up_long.py`.

**Short prompts and 37K (the whole cache on the card).** Writing, tok/s, each round:

| Engine | 46-token prose | 1,976-token code | 37,433 tokens |
| --- | --- | --- | --- |
| Ours, no MTP | 29.6, 30.7 | 30.4, 30.6 | 27.4, 30.1; 31.1, 31.2 |
| Upstream, no MTP | 31.3, 33.9 | 32.9, 35.8 | 33.7, 33.9; 33.4, 33.8 |
| Upstream, MTP | 36.8, 38.1; 39.7, 40.9 | 44.7, 45.1; 44.8, 46.9 | 36.4, 36.4; 40.6, 40.8 |

- Reading is the same: 1,976 tokens in 4.8 to 5.2 s on both, 37,433 in 49.4 to 51.5 s.
- With MTP a window carries 1.8 to 2.1 tokens and costs 42 to 57 ms; without it, 28 to 36 ms for 1.0.
- Agreement on the five agent prompts (`test_scripts/quality.py`, 1,251 steps), upstream without MTP against ours:
  most likely token changed at 1.20% / 1.03% of the steps past 2,051 cells and 3.60% / 4.35% within them; mean KL
  0.0062 / 0.0056 and 0.0131 / 0.0143.

**Upstream options not taken.**
- `--vram-pool`: 38.4 to 45.0 tok/s against 36.8 to 45.1 without it.
- `--vram-reserve-mib 256` instead of 1,024: 1.7 to 2.4 times the experts in VRAM, and writing 3 to 17% slower (35.3
  to 43.3 against 39.7 to 46.9 tok/s at 46 and 1,976 tokens; 37.6 and 39.7 against 40.6 and 40.8 at 37K). Ours with
  256 instead of 512: no gain (29.5 to 34.6 against 31.1 to 34.8).
- `--defer-rank 4 --tail-skip 4` (with `--vram-pool`): 49.2 to 64.4 tok/s at 46 and 1,976 tokens, 55.8 and 57.2 at
  37K. Lossy: the most likely token changed at 8.70% of the agent prompts' steps within 2,051 cells (against 3.60%),
  4.11% past them (against 1.20%), 22 times where llama.cpp was 60% sure or more (against none), mean KL 0.0697 and
  0.0391 (5 to 6 times). It also read 37K in 241 s instead of 50.
- `--defer-rank 4` alone with `--vram-pool` gave 44.8 to 53.4 tok/s. It changes the sums by design (a CPU expert's
  output is added a layer later); its agreement alone was not measured.

**Long context.** A window of 32,768 positions on the card everywhere. Upstream's `--basinkv` takes no `--kv` and ran
with its own defaults (a 2,048-token fp16 slab on the card, int8 in RAM).

| Engine | 65K: reading | 65K: writing | 147K: reading | 147K: writing |
| --- | --- | --- | --- | --- |
| Ours `--kv-stream 32768`, no MTP | 93.1 to 93.3 s | 27.9 to 29.6 | 250.9 to 251.4 s | 26.8 to 29.2 |
| Upstream `--kv-resident 32768`, no MTP | 245.7, 250.0 s | 25.6, 26.3 | 802.1, 807.4 s | 25.8, 26.1 |
| Upstream `--kv-resident 32768`, MTP | 247.2 to 252.9 s | 29.3 to 31.0 | 801.3 to 804.6 s | 23.9 to 29.2 |
| Upstream `--basinkv`, no MTP (lossy) | 94.8, 94.8 s | 36.4, 38.4 | 324.0, 324.2 s | 34.5, 34.7 |
| Upstream `--basinkv`, MTP (lossy) | | | 327.6, 327.7 s | 41.1, 42.6 |

- Upstream's `--kv-resident` copies the selected rows on the CPU. After the indexer's choice it copies the ids to the
  host, waits for the card, copies about 2,051 rows a token and layer from the pinned cache into a staging buffer and
  sends that to the card. Every token of an MTP window pays it again: 72 to 79 ms a window at 147K.
- Ours with `--kv-stream 8192`: 24.1 tok/s at 65K and 28.7 at 147K, reading 105.7 and 304.3 s. 32,768 stays.

Agreement with llama.cpp on three long prompts (2K code, 37K, 100K; 500 steps each, 1,424 past 2,051 cells; prompt
batch 256, no MTP):

| Engine | Most likely token changed | Of them, llama.cpp 60% sure or more | Mean KL |
| --- | --- | --- | --- |
| Upstream, whole q8 cache on the card | 2.88% | 2 | 0.01277 |
| Upstream `--kv-resident 32768` | 2.53% | 7 | 0.01263 |
| Upstream `--kv-resident 32768` with the gather below | 2.81% | 5 | 0.01309 |
| Ours `--kv-stream 32768` | 3.09% | 6 | 0.01264 |
| Upstream `--basinkv` | 8.64% (12.80% at 100K) | 30 | 0.06861 (0.121 at 100K) |

So `--basinkv` is the fastest, and it loses quality. `--kv-resident` keeps it and is slow.

**The change** (`faststrata/qwen4-engine`, commit dccbcd51, on df2c3ff30; `patches/qwen4_engine_gather.patch`). The
branch of upstream's `attn_stream_qsa()` that reaches past the window now does what step 20 does:
- `q4_qsa_gather_plan` marks the blocks that any of up to 16 tokens selected, once each, in a list.
- `q4_qsa_gather_copy` copies the listed blocks from pinned RAM through UVA into a staging area on the card.
- `q4_qsa_gather_assemble` lays each token's rows out in its selection order for the same `attend()` as before.
- No copy of ids to the host, no wait for the card, no copy on the CPU. The row count of a token is computed on the
  host with the top-k kernel's formula.
- The staging takes about 36 MB of VRAM with q8_0 (67 MB with fp16): 19 to 42 fewer experts in VRAM in the runs
  below.
- Every selected row is read from RAM, also the rows still in the window on the card: the same bytes as before, in
  the same order.

**Checked.**
- 37,433-token prompt, 128 greedy tokens, `--kv q8_0 --kv-resident 4096`, every expert on the CPU
  (`--vram-reserve-mib 5000 --expert-swaps 0`; the VRAM line says expert_slots=0): the same tokens as upstream's
  build, with and without MTP (`test_scripts/fs_exact2.sh`, `cmp`). With experts in VRAM the builds keep different
  numbers of them, and the tokens differ, as between any two builds.
- Upstream's `--kv-resident 4096` gives other tokens than its whole cache from the 28th token on, in its own build
  as in this one. Ours (step 20) gives the same logits. Why upstream's differ was not looked into. Agreement with
  llama.cpp is the same (the table above).
- The conversation cache (`test_scripts/fs_conv.py`, every expert on the CPU): a 37,433-token prompt that shares its
  first 30,000 tokens with the one before resumes from a checkpoint at 28,672 and reads 8,761 tokens in about 24.4 s
  instead of 37,433 in 83.8 s. It writes the same 64 tokens as the prompt read fresh, with and without MTP.
- Built and run with q8_0 only. fp16 and q4_0 share the code and were built, not run.

**Measured** (`test_scripts/fs_speed.sh`, 2026-12-05, in turns, two rounds; the old upstream without MTP is from
`up_f.sh` the same morning):

| Engine | 65K: reading | 65K: writing | 147K: reading | 147K: writing |
| --- | --- | --- | --- | --- |
| Upstream with the gather, MTP | 132.1, 132.1 s | 33.8, 34.5 | 397.3, 397.3 s | 33.5, 34.7 |
| Upstream with the gather, no MTP | 130.8, 130.8 s | 28.6, 28.6 | 394.7, 394.6 s | 27.8, 28.8 |
| Upstream before, MTP | 247.3, 247.2 s | 30.4, 31.0 | 801.3, 801.3 s | 29.2, 29.1 |
| Ours `--kv-stream 32768`, no MTP | 93.3, 93.3 s | 29.6, 29.2 | 251.0, 250.9 s | 29.2, 29.2 |

**What it gives.**
- **Reading:** 1.9 times faster at 65K and 2.0 times at 147K than upstream before. It is still 1.4 and 1.6 times
  slower than ours; why was not looked into.
- **Writing with MTP:** 33.8 to 34.7 tok/s, the fastest lossless figure at both lengths: +11% at 65K and +17% at 147K
  over upstream before, +14 to +19% over ours (round by round).
  - A window costs 59.6 to 59.9 ms at 65K (64.8 to 65.6 before) and 68.1 to 70.4 ms at 147K (71.7 to 73.4).
  - At 147K a window also carried more tokens: 2.36 against 2.09 and 2.14. The text differs between builds, so part of
    the +17% is the guesses' luck with this text.
- **Writing without MTP:** 28.6 tok/s at 65K against 25.6 and 26.3 before; 27.8 and 28.8 at 147K against 25.8 and 26.1.

**The size of the window on the card.** Up to the window's size the engine reads it as it reads a whole cache.
- `test_scripts/wp18_threshold.sh`: the whole cache on the card against `--kv-resident 32768`, each at its own
  `--max-context`. Whole: 40.4 and 39.3 tok/s after 37K, 38.6 and 40.4 after 65K (read in 90.5 s). Resident 32768:
  34.5 and 34.2, 34.9 and 34.9 (132.0 s).
- `test_scripts/wp18_ring.sh`: with `--max-context 147456`, the context setup gives the 6 GB card, `--kv-resident
  65536` against 32768:

| Prompt | Writing, 65536 | Writing, 32768 | Reading, 65536 | Reading, 32768 |
| --- | --- | --- | --- | --- |
| 1,976 tokens | 43.0, 42.7 | 41.7, 43.3 | 4.9 s | 4.9 s |
| 37,433 tokens | 37.8, 37.9 | 32.9, 33.4 | 51.7, 51.8 s | 56.8, 57.0 s |
| 64,992 tokens | 36.7, 37.7 | 34.4, 34.4 | 93.3, 93.3 s | 131.7, 132.1 s |
| 146,912 tokens | 32.6, 33.2 | 33.9, 34.2 | 357.7, 357.7 s | 396.9, 397.0 s |

- With 65,536 only 58 to 65 experts stay in VRAM past 65K (199 to 242 with 32,768). At 147K a window costs 71.7 to
  73.9 ms against 64.8 to 67.7, so writing is 3 to 4% slower there, and reading 10% faster.

**Setup** (`setup.py`, marked `FASTSTRATA QWEN4-ENGINE`). Setup downloads upstream's engine at df2c3ff30 from GitHub,
checks its files' SHA-256 (`QWEN4_ENGINE_FILES_SHA256`), applies `patches/qwen4_engine_gather.patch` and builds it
into `engine-poly-qwen4/`. `--qwen4-engine-src PATH` builds a local tree instead. The config gives `--kv q8_0
--prompt-batch 512`, MTP on, and `--kv-resident 65536` where the context is longer than 65,536. The 6 GB card gets
147,456, the longest context run on this engine; other cards of 5.9 GB or more get 131,072 (an estimate less 10%).
Qwen3.6's and Ornith's configs are byte for byte as before (64 runs: 4 fake PCs, 4 presets, 4 sets of options). Run
through the server on the laptop, with an engine setup built and the 32,768 window it had then: 36.3 tok/s in a short
chat, 35.5 after a 36,488-token prompt (read in 55 s). The download of the archive itself was not run; it is tested on a fake archive.

So FastStrata runs Qwen4 on upstream's engine with this patch. Qwen3.6 and Ornith stay on our engine, unchanged.

**524,288 positions on the 6 GB laptop** (2026-12-05, by hand: setup still writes 147,456). The run config
`--max-context 524288 --kv q8_0 --prompt-batch 512 --threads 8 --conversation-cache-mib 8192 --kv-resident 65536`,
MTP on, greedy, 256 tokens, the prompt read fresh each run, the empty seed profile. `test_scripts/qwen4_512k_fit.sh`
ran the worktree's build-fs on a 523,744-token prompt; `test_scripts/qwen4_524k_sweep.sh` ran the setup-built engine
(the same source) at the other lengths:

| Prompt | Writing | Reading | Experts on the card | With `--max-context 147456` (table above) |
| --- | --- | --- | --- | --- |
| 1,976 tokens | 38.1, 31.0 | 15.3, 5.1 s | 152 | 43.0, 42.7 (412) |
| 37,433 tokens | 35.3, 35.0 | 51.9, 51.8 s | 0 | 37.8, 37.9 (210) |
| 64,992 tokens | 35.8, 36.0 | 93.5, 93.2 s | 0 | 36.7, 37.7 (65) |
| 146,912 tokens | 31.4, 31.7 | 358.1, 357.6 s | 0 | 32.6, 33.2 (58) |
| 261,600 tokens | 27.7 | 805.6 s | 0 | |
| 523,744 tokens | 24.2 | 2,114.3 s | 0 | |

- It fits: the card used at most 4,760 of the 5,226 MiB Windows gives it (dxgi), 576 to 1,022 MiB left free. With the
  pinned cache (5.7 GB at 524K) and the mapped model, the PC had 4.7 GB of its 60 GB of RAM left at the lowest.
- Reading takes as long as with 147,456 up to 147K; past that it slows: 325 tok/s over 262K, 248 over 524K.
- The longer context's cache and the indexer's keys take the VRAM the expert cache had, so writing is 3 to 8% slower
  up to 147K and up to 28% at 2K. The two 2K runs gave different text (2.02 and 1.73 tokens a window): the experts'
  places on the card change the sums.
- Through the daily FastStrata Gateway (v8.2.0, family `qwen4`, thinking on, the Gateway's sampling;
  `test_scripts/qwen4_gateway_check.py`): the swap from Qwen3.6 and a short answer in 12.9 s; a 37,017-token document
  read in 52.0 s and answered at 35.3 tok/s; the next turn on it read 210 new tokens (37,016 reused) and wrote at
  32.2 tok/s, first token after 2.2 s; the swap back to Qwen3.6 worked and stopping the Gateway freed the card.

**Not yet measured or built:**
- why it reads 1.4 to 1.6 times slower than step 20's gather (a profile of the prompt read);
- reading the rows still in the window from the card instead of RAM;
- FastStrata's `--suffix-drafts` in upstream's engine (it has none);
- the 32,768 window at 524K, and the 65,536 window on other cards or with the desktop on the card;
- the D2 rollback check (step 20) on upstream's engine.

## 22. Parked conversations kept through an engine restart on Qwen4's engine: `--conversation-disk` (2026-12-05 to 07, branch `faststrata/qwen4-conv-disk`, commit 1466914e)

**Why.** Qwen4 runs on upstream PolyStrata's engine (step 21), whose conversation cache lives and dies with the process:
a parked conversation's bytes go to a temporary file after the request (upstream's `Spill`), and the file goes with the
engine. The FastStrata Gateway ends the engine at every model swap, at its close and at Stop (step 17), and the next
prompt of a long conversation is then read from its first token: 37K in 52 s, 147K in 358 s, 524K in 35 minutes with the
daily install's 524,288 context (step 21).

**The change.** Step 17's `--conversation-disk`, moved into upstream's engine as `patches/qwen4_engine_conv_disk.patch`,
after step 21's gather patch. The files, their checksums, the key, the lock, the room, the options and their defaults
are step 17's (`conversation_disk.cpp/.hpp` as they are, but for where a blob's bytes come from). What differs is
upstream's cache (`engine/src/poly/conversations.hpp`, `spill.cpp/.hpp`):

- A blob there is a `Spill`: heap memory while the request runs, a temporary file after it (`release()`), mapped
  again when read. The disk's thread gets a function that gives the bytes when it writes them, and `Spill::hold()`
  keeps the heap copy until that is done (`unhold()` from the deleter of what the thread keeps), so the temporary
  file's writer and the disk's do not race over one copy. Without the flag nothing is held.
- A conversation taken up at a start has blobs that are only the disk's files (`Blob` in `conversations.hpp`): one is
  read into a `Spill` when a prompt first goes back to it, its checksum checked then, and takes no RAM before that.
  The RAM budget's eviction (`evict_to_ram_budget`) passes over them.
- Upstream has an `adopt(seq)` for its batch slots, so step 17's `adopt()` of the stored conversations is called
  `take_up()` here.
- The key (`key.txt`): the model's and the draft model's files, the engine's executable, a state's and a row's bytes,
  `--kv`, `--kv-resident`, `--basinkv`, `--max-context`, `--prompt-batch`, `--prompt-int8`, and what changes how the
  model computes (`--tail-skip`, `--skip-weight`, `--defer-rank`, `--route-top`, `--cache-bias`, `--attn-requant`,
  `--loop-bf16`, `--loopcd-hidden`, `--no-gpu-experts`, `--expert-gpu`, `--layer-split`).
- `glm_conversations_test` (the fake engine): step 17's disk tests on upstream's cache (an engine and its cache
  restarted at random points of random prompt orders, a key that changed, files cut short or garbled, a file left half
  written, the lock, the limit, the RAM budget) and a held `Spill` through `release()`: 71,099 checks pass.

Qwen4's state is 63.1 MiB and a token's rows 17,600 bytes (the 8-bit cache and the indexer's keys), so a conversation
takes 17.2 MiB a 1,000 tokens and up to six states: 1,050 MiB at 40K, about 2.8 GiB at the 147,456 context setup writes,
8.9 GiB at 524K.

**Measured.** `test_scripts/conv_disk.py restart`, as in step 17: a conversation of 40,000 or 70,000 tokens (the 37K
prompt, then tool answers of source files) read fresh, 16 tokens written; the engine ended as the Gateway ends it
(`taskkill /F /T`), once its writes were done; a new engine started; the next turn sent (the prompt before and a tool
answer of 3,000 tokens). The daily install's Qwen4 flags (`--max-context 524288 --kv q8_0 --prompt-batch 512
--kv-resident 65536 --threads 8 --conversation-cache-mib 8192`, MTP on), Qwen4-35B-A3B UD-Q4_K_XL, a fresh copy of the
expert profile for the first engine, the folder on the laptop's SSD (C:). Old = the daily install's
`engine-poly-qwen4\strata-poly.exe` (df2c3ff30 and the gather patch, setup-built on 2026-12-05), new = this branch's
build; old, new with `--conversation-disk`, new without, at 40K and then at 70K (`test_scripts/qwen4_conv_disk.sh`);
then one run of old and of new with the disk with the next turn sent to the first engine, no restart
(`test_scripts/qwen4_conv_disk_same.sh`). The RTX 3060 Laptop 6 GB, nothing else on the card, 2026-12-07.

| | Old | New, `--conversation-disk` | New, without | No restart: old; new with the disk |
| --- | ---: | ---: | ---: | ---: |
| 40K: the next turn's first token after the GEN line | 62.59 s | **14.51 s** | 63.03 s | 8.49; 10.39 s |
| taken up at; tokens read | 0; 43,000 | 39,999; 3,001 | 0; 43,000 | 39,999; 3,001 |
| of the new engine's prompt time: the disk's read; the restore | | 734.5 MiB in 0.64 s; 0.16 s | | |
| 70K: the next turn's first token | 124.85 s | **13.78 s** | 123.35 s | 12.76; 13.09 s |
| taken up at; tokens read | 0; 73,000 | 69,999; 3,001 | 0; 73,000 | 70,000; 3,000 |
| of the new engine's prompt time: the disk's read; the restore | | 1,238.1 MiB in 0.51 s; 0.26 s | | |
| The engine's start, to READY (40K; 70K) | 3.3; 3.8 s | 3.3; 4.9 s | 3.2; 2.5 s | |
| The first read (fresh), 40K; 70K | 64.7; 115.6 s | 58.7; 115.0 s | 58.3; 114.2 s | 58.0, 58.3; 115.9, 112.6 s |

After a restart the 70K conversation's turn cost what it costs without one and about a second: 13.78 s where 12.76 (old)
and 13.09 (new) in an engine that had read the conversation; the disk's read and the restore are 0.77 s of it. A turn of
3,000 tokens costs more at 70K than at 40K (12.8 s against 8.5) because past 65,536 positions the rows outside the
card's window come from RAM (step 21). At 40K the restart cost 6.0 s more than no restart (14.51 against 8.49), one run
each; in that run the restarted engine's RAM guard dropped the experts' pages during the read (below), and its 16 tokens
came at 12.1 tok/s, as an engine's first answer does (13.8 in the first engines), where the warm engine's came at 30.0.
Restoring itself costs nothing: with another conversation's prompt sent between the turns in one engine (`--park`,
`test_scripts/qwen4_conv_disk_check.sh`), the 40K conversation was parked in RAM and its next turn taken up from there
in 7.90 s (old) and 7.71 s (new, which parked it in 0.0 ms: its rows were held already). Taking up the folder adds 0.25
to 0.52 s to the start (the key, with a hash of the 56 MB executable, and the folder's files).

What the writing costs, on the same runs:

| | 40K | 70K |
| --- | ---: | ---: |
| The engine's thread after the first answer: rows copied to RAM (`hold()`), then `commit()` | 671.4 MiB in 128, 108 ms; 0.5 ms | 1,174.9 MiB in 189, 229 ms; 0.4 ms |
| On disk, the conversation | 1,050 MiB in 8 files | 1,554 MiB in 8 files |
| Written in the background after that answer | 1,050 MiB in 1.8 s; 6.8 s in the run without a restart | 1,554 MiB in 5.0 s; 27.6 s in the run without a restart |
| After the next turn (3,000 tokens) | 176.8 MiB in 0.45 s (50 MiB of rows and two new states; two old ones deleted) | 176.9 MiB in 0.47 s |
| The engine's private bytes after the first answer, old -> new | 11,840 -> 12,511 MiB | 12,094 -> 13,132 MiB |

The RAM is the rows of the conversation in the engine, held as if it were parked, as in step 17 (17.2 MiB a 1,000 tokens
here). It matters on this laptop: with the 524K context's 5.7 GB of pinned cache the engine ran with 1 to 3 GB of the 60
GB free, and upstream's RAM guard (`--conversation-cache-min-free-mib`, 2,560, with its soft floor of 3,072 MiB) dropped
the mapped experts' pages from the engine (about 22 GB, "host RAM pressure ... released") during the first read in 14 of
the 18 engines of these runs, old and new alike; the pages come back from the file cache as the experts are used. In the
new engine's 40K run without a restart it did so again during the next turn, which then took 10.39 s where the old
engine's took 8.49 without a drop. The background writes were as uneven: 1,050 MiB in 1.8 to 7.0 s, 1,554 MiB in 5.0 and
27.6 s, a turn's 177 MiB in 0.45 s and once in 6.7 s (at QUIT the engine waited 6.6 s for it), where step 17 wrote 834
MiB in 0.8 s on the same disk with 7 GB of engine; the thread runs at background priority for the disk.

**The tokens.** Without the flag the new engine writes the old one's tokens: the 2K prompt and 96 tokens
(`test_scripts/conv_disk.py check`, the cache fixed: `--tail-skip 0 --expert-swaps 0 --vram-reserve-mib 1024`), the same
96 from both, one after the other (half an hour later the new engine's read of it gave other tokens from the 62nd: a
fresh engine's read of the whole prompt is not the same from run to run here). After a restart (`conv_disk.py check
--turn 3000`, the same flags; `test_scripts/qwen4_conv_disk.sh` and `qwen4_conv_disk_check.sh`): the 2K prompt's next
turn (3,000 tokens more, taken up at 1,975), 96 tokens written, held against the same two turns in one engine, against
them with another conversation's prompt between them (so the first is parked in RAM and taken up from there by
upstream's own restore) and against a fresh engine that reads the second turn's prompt whole (`conv_disk.py fresh`):

| The next turn's 96 tokens | MTP on (the daily way) | MTP off (`--no-draft`) |
| --- | --- | --- |
| Two turns in one engine, twice | the same both times | the same both times |
| Parked in RAM between the turns | the same as two turns in one engine | the same |
| After a restart, from the disk (twice with MTP on) | other from the 2nd token, the same in both rounds | **the same** |
| A fresh engine reading the prompt whole, twice | other from the 2nd token (the 3rd against the disk's), the same both times | other from the 2nd token, the same both times |

So the disk gives the engine back the conversation exactly: with one token a window, the turn after a restart is the
turn without one, token for token. The prompt read whole is another sum (its calls of 512 start at 0, where the turn's
start at 1,975), and here that alone moved the 2nd token. With MTP on, the tokens of upstream's engine depend on the
path to the same prompt, not on the bytes: MTP on and off part at the 2nd token of the same turn, and each of three
paths (two turns in one engine, a restart from the disk, the prompt read whole) gives its own answer, each the same when
run again. Here the answer's 2nd token was a near tie ("The code you've provided spans two files" against "The provided
C++ code implements"). The prompt itself again (taken up at 1,975, its last token read alone) wrote the tokens of the
prompt read whole in the first round, and not in the second: the prompt read whole by a fresh engine did not give the
same tokens in both rounds, the run from the disk did.

**Through the server and the Gateway** (2026-12-07). This engine in the daily install, with its 524K config and
`--conversation-disk C:\tools\PolyStrata-data\conversations --conversation-disk-mib 8192`:

- The install's own server (`conv_disk.py server` with `FASTSTRATA_DIR` and `CONFIG`, a test folder for the disk): a
  chat of 36,728 tokens (four source files and a question, thinking off, 16 tokens written) read in 51.1 s; the
  server's process tree ended with `taskkill /F /T` once the engine had written its 995 MiB (5.2 s); a new server, and
  the chat's next turn (36,766 tokens) answered in 3.4 s, 36,727 tokens taken up from the disk (679.6 MiB read in 0.44
  s) and 39 read.
- The daily FastStrata Gateway (v8.2.0, the user's settings, `test_scripts/qwen4_gateway_restart.py`): requests as
  OpenCode sends them (thinking on, the Gateway's sampling, streamed, up to 600 tokens), a 37,016-token document and a
  question, then three more turns. The engine's lines say what it took up and read:

| The turn | First token | The engine's prompt: taken up; read; time |
| --- | ---: | --- |
| 1: the document, read from nothing | 55.5 s | 0; 37,016; 54.7 s |
| 2: no restart | 2.5 s | 37,015 (the cache in RAM); 171; 1.6 s |
| 3: after a short chat with Qwen3.6 (the Gateway ended Qwen4's engine and started Qwen3.6's, then the other way) | 24.1 s, the swap back in it | 37,185 from the disk (687 MiB in 0.70 s); 147; 11.2 s |
| 4: after the Gateway was stopped (Ctrl+Break: its shutdown ends the engine) and started again (it starts Qwen4's engine itself) | 5.1 s | 37,331 from the disk (690 MiB in 0.54 s); 89; 4.1 s |

The disk wrote the conversation in the background after turn 1 (1,000 MiB in 1.2 s) and 129 MiB after each turn (0.15
to 0.16 s), done before each restart (the script waited for the log's "wrote"). Without the disk turns 3 and 4 would
have read their prompts whole, as the old engine did after a restart above. Why turn 3's 147 tokens took 11.2 s and
turn 4's 89 took 4.1 was not measured; turn 3's engine started right after Qwen3.6's (it loaded in 4.9 s, turn 4's in
2.5). The test's conversation stayed in the daily folder (1,007 MiB, Qwen4's subfolder), within its limit.

- **`--conversation-disk` on Qwen4's engine makes an engine restart cost a long conversation about what a turn costs
  without one**: the next turn's first token after 14.5 s where 62.6 at 40K, 13.8 s where 124.9 at 70K, with 8.5 and
  12.8 s without a restart. In all the restart cost the turn 1.0 s at 70K and 6.0 s at 40K, one run each, the disk's
  read and the restore 0.8 s of either; in the 40K run upstream's RAM guard dropped the restarted engine's experts'
  pages during its first read.
- The conversation comes back exactly: with MTP off the tokens after a restart are those without one. With MTP on,
  upstream's engine writes other tokens on every path to the same prompt, the restart's among them.
- Through the daily FastStrata Gateway a 37K conversation came back from the disk after a model swap and after the
  Gateway's own restart: its next turn's first token after 24.1 s (the swap back included) and 5.1 s, where its first
  read took 55.5 s.
- It writes 1.0 to 1.5 GiB of a 40K to 70K conversation in the background after its first answer, then about 177 MiB
  a turn of 3,000 tokens, and holds the conversation's rows in RAM (0.67 GiB at 40K, 1.15 at 70K) within
  `--conversation-cache-mib`. With the 524K context this laptop had 1 to 3 GB of RAM free, and the writes took up to
  28 s; an engine ended before they are done leaves the last whole set.
- Setup (`QWEN4_ENGINE_PATCHES`: the gather patch and this one, one SHA-256 over both; new files in the patch's reader)
  builds it into Qwen4's engine and writes `--conversation-disk <the data folder>\conversations
  --conversation-disk-mib 4096` for Qwen4 on Qwen3.6's rule (speedups on, the conversation cache on, 20 GB free on the
  data folder's disk), where the engine it built has the option (`poly_engine_flags()`); the conversations go to the
  model's own subfolder. Tests: `tools/test_setup_qwen4_engine.py`. In the daily install since 2026-12-07, with
  `--conversation-disk-mib 8192` (the conversation cache's size there).
  Not tested: setup's 147K context, an engine ended while it writes, other cards, Linux, the agent benchmark
  (upstream's engine has no `--suffix-drafts` to compare with step 17).

## 23. Unsloth's updated Qwen4 MTP layer: no faster here, not taken (2026-12-07)

**Why.** On 2026-12-07 Unsloth replaced the MTP layer (`blk.40`, the block that guesses ahead) in every quant of
unsloth/Qwen4-35B-A3B-GGUF with Qwen's official update. Their README measured it with llama.cpp on one B200 (UD-Q4_K_XL,
greedy, 3 guesses): the second and third guesses right more often (0.49 -> 0.68, 0.16 -> 0.54), 2.51 -> 3.07 tokens a
step, 192 -> 221 tok/s. Qwen4's engine here guesses 3 tokens with that block too (step 21: `--window`, default 8, the
block's 3).

**What was compared.** The daily install's model is the revision setup pins (85a51187, 2026-12-04). Only its first file
changed on main, and in it only `blk.40`'s 566 MiB; `test_scripts/qwen4_mtp_graft.py copy` made a copy of the model on
D: with main's `blk.40` fetched by a range request (the copy's sha256 is main's; the second file a hard link; the daily
files only read). Both models could not stay in the file cache at once (two 24.7 GB first files and the 11.5 GB second
in 60 GB of RAM: the first run of the old file and its run of the new one read the experts from the SSD), so one copy
served both: `qwen4_mtp_graft.py switch` writes the old or the new `blk.40` into it before each run (checked by
sha256), and the rest of the file stays cached; a warm-up run first.

**How.** The daily engine (`engine-poly-qwen4\strata-poly.exe`, step 22's build) with the daily 524K config's flags
(`--max-context 524288 --kv q8_0 --prompt-batch 512 --kv-resident 65536 --threads 8 --conversation-cache-mib 8192`),
`test_scripts/up_run.py` (the `GEN_OPTS` environment variable adds sampling to the `GEN` line), 512 tokens written.
Three prompts in the Gateway's format with thinking on (`test_scripts/qwen4_mtp_prompts.py`: the Gateway's own
`format_qwen4`, the pack's tokenizer): a 45-token prose question, a 3,864-token C++ header to review, a 36,992-token
document. Sampled as the Gateway samples Qwen4 thinking (temperature 1.0, top_p 0.95, top_k 20), seeds 1 to 3, old
and new in turns with the order swapped each round, then greedy once (`test_scripts/qwen4_mtp.sh`). The RTX 3060
Laptop 6 GB, 2026-12-07.

| Prompt, run | Old tok/s | New tok/s | Tokens a step, old -> new | ms a step, old -> new | Guesses right, old; new |
| --- | ---: | ---: | --- | --- | --- |
| prose, seed 1 | 22.2 | 24.9 | 1.71 -> 2.00 | 77.1 -> 80.6 | 212 of 313; 256 of 414 |
| prose, seed 2 | 31.9 | 32.5 | 1.74 -> 2.08 | 54.6 -> 64.0 | 218 of 319; 265 of 398 |
| prose, seed 3 | 25.6 | 26.5 | 1.75 -> 1.90 | 68.3 -> 71.6 | 219 of 356; 242 of 362 |
| prose, greedy | 22.3 | 21.9 | 1.79 -> 2.05 | 80.2 -> 93.9 | 225 of 303; 262 of 393 |
| code, seed 1 | 34.8 | 35.2 | 1.89 -> 2.52 | 54.4 -> 71.6 | 241 of 317; 308 of 401 |
| code, seed 2 | 36.5 | 36.5 | 2.09 -> 2.06 | 57.1 -> 56.4 | 266 of 358; 263 of 396 |
| code, seed 3 | 33.2 | 34.6 | 2.03 -> 2.00 | 61.1 -> 57.7 | 259 of 351; 255 of 347 |
| code, greedy | 34.6 | 37.1 | 2.13 -> 3.12 | 61.6 -> 83.9 | 271 of 338; 347 of 391 |
| 37K document, seed 1 | 30.2 | 27.8 | 1.79 -> 1.91 | 59.4 -> 68.5 | 226 of 313; 243 of 386 |
| 37K document, seed 2 | 29.3 | 29.8 | 1.81 -> 1.94 | 61.6 -> 65.3 | 228 of 324; 248 of 350 |
| 37K document, seed 3 | 29.3 | 27.8 | 1.89 -> 2.07 | 64.7 -> 74.5 | 241 of 341; 264 of 362 |
| 37K document, greedy (281 tokens) | 28.6 | 27.7 | 1.85 -> 2.09 | 64.9 -> 75.4 | 129 of 169; 146 of 208 |

- Sampled, the daily way: 30.3 tok/s with the old layer and 30.6 with the new on average (prose 26.6 -> 28.0, code
  34.8 -> 35.4, the 37K document 29.6 -> 28.5), where runs of one prompt and layer differ by up to 9.7 tok/s between
  seeds.
- The new layer offers more guesses (6 to 32% more in 10 of the 12 pairs, as many in the other two) with about the
  same share of them right, so a step carries more tokens (1.73 -> 1.99, 2.00 -> 2.19, 1.83 -> 1.97 sampled) and also
  takes longer. Likely because each token in a step brings the experts it routes to, most of them read from RAM on
  this 6 GB card (not measured apart); Unsloth's B200 gained 15% from the same layer. The greedy 37K run wrote the
  same 281 tokens with both layers: 2.09 tokens a step against 1.85, 75.4 ms a step against 64.9, 27.7 tok/s against
  28.6.
- The greedy answers to prose and code part at the 81st and the 24th token (with MTP on, upstream's engine writes
  other tokens on another path to the same prompt, step 22), so their pairs compare different texts.
- Not taken: the daily install and setup keep the 2026-12-04 revision. Not tried: fewer guesses or a higher bar for
  offering one with the new layer, other cards (a card that holds more experts pays less for a wider step).

## 24. Qwen4's engine on upstream's poly.12: its Windows fix, 26% faster writing here (2026-12-07, upstream 461eeedf3 + branch `faststrata/qwen4-poly12`, commit a1927a40)

**Why.** Steps 21 and 22 built Qwen4's engine on upstream PolyStrata's df2c3ff30 (v0.2.20-poly.10). Upstream's
v0.2.20-poly.12 (461eeedf3, 2026-12-06; 25 commits in `engine/` since) fixes a slowdown of writing on Windows
(VecSzn/PolyStrata#422, f7768f0a1): the card's reserve is no longer forced to 1,024 MiB on Windows, the expert cache
is not grown in the middle of an answer and is looked at no more than every 500 ms, a margin keeps it from shrinking
and growing back and forth, and the engine's worker threads run at normal priority. It also fixes Qwen4 conversations
that went wrong past 80K tokens over several turns (#444, d72af6801).

**The port.** Both patches carried over to poly.12, one commit each on `faststrata/qwen4-poly12` (the worktree
`.claude/worktrees/upstream-qwen4-poly12`): the gather of step 21 (e24e717ea) and the disk of step 22 (a1927a402),
written out as `patches/qwen4_engine_gather.patch` and `patches/qwen4_engine_conv_disk.patch`. Upstream moved the
host's copy of the attention cache into a slot per conversation (`CacheSlot`) and added a 4-bit cache, `--kv nvfp4`:
the gather now reads the rows from the slot, and with `--kv nvfp4` the engine keeps upstream's own gather on the host
(the daily `--kv q8_0` takes ours). The disk's patch changes the same files as on poly.10.

**Checked.**
- The same tokens: every expert on the CPU (`--vram-reserve-mib 5000 --expert-swaps 0`, so the expert cache cannot
  differ between builds), `--no-draft`, greedy, the 37K document with `--kv-resident 16384`, so the gather reads the
  positions outside the card's window: old and new wrote the same 128 tokens (`test_scripts/qwen4_poly12.sh check`).
- Upstream's tests, built with both patches (`test_scripts/fs_build.bat upstream-qwen4-poly12 "..." build-test ON`):
  `poly_qwen4_test` (all checks passed), `poly_spill_test` (19 checks) and `glm_conversations_test` (71,099 checks,
  the disk's cases among them).
- The disk across a restart (`test_scripts/qwen4_poly12.sh convdisk`: step 22's `conv_disk.py restart`, the daily
  flags, one run each, old then new): a 70K conversation (past `--kv-resident`'s 65,536, so the gather runs) read in
  114.1 s by the old engine and 99.4 s by the new; after `taskkill /F /T` and a new engine its next turn (3,000 tokens)
  was taken up from the disk at 69,999 and its first token came after 17.50 s with the old engine and 17.46 s with the
  new (step 22: 13.78 s, another day). The first try failed: during the old engine's read the PC had 528 MiB
  available, the engine's RAM guard let go of 23 GB of its host buffers, and it had no room to hold the conversation
  for the disk, so nothing was written; `conv_disk.py` waited ten minutes for a write and left the engine running.
  It now ends the engine when the disk says it has no room or the wait runs out.
- The tokens after a restart (`conv_disk.py check --turn 3000 -- --no-draft`: the 2K prompt, 96 greedy tokens, the
  daily flags with `--tail-skip 0 --expert-swaps 0 --vram-reserve-mib 1024`), the old and the new engine the same
  evening:

  | MTP off | Old (poly.10) | New (poly.12) |
  | --- | --- | --- |
  | The next turn, two turns in one engine, twice | the same both times | the same both times |
  | The next turn, the conversation parked in RAM between the turns (upstream's own restore) | the same as in one engine | other from the 3rd token |
  | The next turn after a restart, from the disk | other from the 39th token | other from the 39th token (the old engine's 96 tokens) |
  | The first turn after a restart (taken up at the prompt's last token) against a fresh read | other from the 30th token (step 22: the 23rd) | other from the 4th token |

  In step 22 the old engine's next turn from the disk was the same as in one engine. This evening the old engine's
  VRAM guard took its expert cache from 113 to 97 experts at the start of every run, and the new engine kept 113, so
  neither engine ran as in step 22. Every answer reads as an answer to the prompt (decoded: the same task and
  structure, other words).
- Where the difference comes from (`conv_disk.py check` with `PARK_ONLY=1`: the next turn in one engine twice and
  parked in RAM twice, no disk, so it runs on an engine without `--conversation-disk` too; `--no-draft`, the same
  flags as above; `test_scripts/out/qwen4-poly12/park.log`):

  | Parked in RAM against two turns in one engine | As above (113 to 133 experts on the card at load) | Every expert on the CPU (`--vram-reserve-mib 5000`) |
  | --- | --- | --- |
  | Old (poly.10 and both patches) | the same, twice | |
  | Upstream's poly.12 without our patches (461eeedf3) | other from the 1st token, the same both times | the same, twice |
  | Upstream's poly.12 with both patches (a1927a402) | other from the 3rd token, the same both times | the same, twice |
  | The same, `--lookup 0` (no guesses from earlier repeats, which run even with `--no-draft`) | other from the 3rd token | |

  With every expert on the CPU the whole check of the new engine gave the same 96 tokens on every path: the first
  turn taken up from the disk as a fresh read, and the next turn in one engine, parked in RAM and after a restart from
  the disk. So both restores are exact, upstream's and the disk's, and the patches change nothing there. The
  differences above come from where the experts are: their sums on the card are not the CPU's, and poly.12's VRAM
  guard (changed by its fix for #422) gives VRAM that came free back to the expert cache between requests, without a
  line in the log.
  The parked runs make one request more than the two turns in one engine and ended with 656 MiB of VRAM free, where
  those ended with 978 and 1,044 MiB, so they most likely had more experts on the card for the next turn (the count
  was not printed). poly.10's guard took the cache down at the start, and its two kinds of run ended with the same
  1,044 MiB free. With MTP on, as Qwen4 runs every day, every one of these paths already wrote its own tokens on
  poly.10 (step 22).

**Measured.** As in step 23: three prompts in the Gateway's format with thinking on (a 45-token prose question, a
3,864-token C++ header to review, a 36,992-token document), the daily 524K config's flags (`--max-context 524288
--kv q8_0 --prompt-batch 512 --kv-resident 65536 --threads 8 --conversation-cache-mib 8192`, MTP on), 512 tokens
written, sampled as the Gateway samples Qwen4 thinking (temperature 1.0, top_p 0.95, top_k 20), seeds 1 to 3, old and
new in turns with the order swapped every round, then greedy once; one warm-up run first
(`test_scripts/qwen4_poly12.sh speed`). Old = the daily install's `engine-poly-qwen4\strata-poly.exe` (step 22's
build), new = this one. The RTX 3060 Laptop 6 GB, nothing else on the card, 2026-12-07.

| Prompt, run | Old tok/s | New tok/s | Tokens a step, old -> new | ms a step, old -> new | Experts on the card at the end, old; new |
| --- | ---: | ---: | --- | --- | --- |
| prose, seed 1 | 26.8 | 35.2 | 1.82 -> 1.79 | 68.0 -> 50.7 | 147; 409 |
| prose, seed 2 | 25.0 | 35.2 | 1.76 -> 1.83 | 70.1 -> 52.1 | 147; 409 |
| prose, seed 3 | 26.4 | 35.1 | 1.86 -> 1.83 | 70.8 -> 52.2 | 140; 401 |
| prose, greedy | 25.2 | 34.6 | 1.84 -> 1.73 | 73.3 -> 49.9 | 140; 401 |
| code, seed 1 | 34.4 | 41.7 | 1.89 -> 2.12 | 54.8 -> 50.8 | 103; 350 |
| code, seed 2 | 33.6 | 40.1 | 1.86 -> 1.93 | 55.4 -> 48.0 | 112; 379 |
| code, seed 3 | 34.6 | 39.3 | 2.08 -> 1.82 | 60.0 -> 46.3 | 112; 386 |
| code, greedy | 34.3 | 41.3 | 2.00 -> 1.97 | 58.2 -> 47.8 | 96; 373 |
| 37K document, seed 1 (new: 400 tokens) | 29.3 | 37.1 | 1.79 -> 1.83 | 60.9 -> 49.4 | 0; 198 |
| 37K document, seed 2 | 28.7 | 36.5 | 1.79 -> 2.00 | 62.5 -> 54.6 | 0; 192 |
| 37K document, seed 3 (new: 445 tokens) | 28.6 | 37.9 | 1.90 -> 1.96 | 66.3 -> 51.9 | 0; 198 |
| 37K document, greedy (old 281, new 398 tokens) | 28.3 | 39.3 | 1.85 -> 2.03 | 65.6 -> 51.6 | 0; 192 |

- Sampled, the daily way: 29.7 tok/s with the old engine and 37.6 with the new on average, 26% more (prose 26.1 ->
  35.2, code 34.2 -> 40.4, the 37K document 28.9 -> 37.1); the new one was faster in all 12 pairs.
- A step carries as many tokens as before (1.81 -> 1.82, 1.94 -> 1.96, 1.83 -> 1.93 sampled) and takes less time
  (69.6 -> 51.7 ms, 56.7 -> 48.4, 63.2 -> 52.0): the gain is the step's own time.
- The card holds more experts: the new engine reserved 512 MiB where the old one reserved 1,024, and loaded 310
  experts where the old one loaded 52. At the end of a run it held 350 to 409 after the short prompts and about 195
  after the 37K one, the old engine 96 to 147 and none. Which part of the gain is the experts and which the rest of
  the fix was not measured apart.
- Reading the prompt: the 3,864-token one in 10.2 to 10.6 s where 12.1 to 13.3, the 37K document in 42.9 to 43.1 s
  where 54.0 to 56.6.
- RAM: the engine's working set was 27.5 to 32.2 GB where 32.6 to 42.1; while the 37K document was written the PC had
  9.0 to 10.1 GB available with the new engine and 0.6 to 0.8 GB with the old one. Why was not looked into.
- The greedy answers part at the 43rd (prose), 32nd (code) and 84th token (the document), as between any two builds
  with experts on the card (step 22), so those pairs compare different texts.
- Not measured: setup's 147K config (the README's table is poly.10's), writing after more than 65K tokens on the new
  engine, a turn through the Gateway, the #444 case (several turns past 80K), other cards.

**Setup.** `QWEN4_ENGINE_COMMIT` is 461eeedf3, `QWEN4_ENGINE_FILES_SHA256` its 2,982 files' hash and
`QWEN4_ENGINE_PATCH_SHA256` the two new patches' hash. The files' hash pinned on 2026-12-05 (9ed6dff2...) had been taken
over the paths with `engine/` in front, while `unpack_qwen4_engine()` hashes the paths below `engine/`: `git archive`
of df2c3ff30 gives the pinned hash only with the prefix. So setup would have refused every downloaded archive ("not the
pinned one") and built no Qwen4 engine; the daily install's engine was built from a worktree (`--qwen4-engine-src`),
which downloads nothing, and the tests used a fake archive. The new hash is setup's own over `git archive` of
461eeedf3, and `tools/test_setup_qwen4_engine.py` now unpacks that archive through `unpack_qwen4_engine()` with the
pinned hash (skipped where the checkout has not fetched the commit). GitHub's own download was not tried.

**v0.7.0's ready-made engine** (2026-12-08): v0.6.0's zip (`strata-poly-windows-x64-b2b4ecb4224540ea.zip`) against
v0.7.0's (`strata-poly-windows-x64-e8874d8a6d32dcf6.zip`, five archs, built from the release tree f46f08f; its source
changes are the Qwen4 code of steps 20 and 21, which Qwen3.6 does not run), in turns on the same laptop
(`test_scripts/release_v070_check.sh`). The default path with the cache fixed (the 2K prompt, 96 tokens, `--threads 8
--tail-skip 0 --expert-swaps 0 --vram-reserve-mib 1024`): md5 aa10828907832722c2e4bb66920c8661 in all four runs. It
is not October's 120ea304...: the pack's expert profile, which the daily install updates, was last written on
2026-12-07, so another set of experts is on the card at the start; the two zips agree with each other. With the daily
flags (no disk):

| | v0.6.0 zip | v0.7.0 zip |
| --- | --- | --- |
| 1,976 tokens, 300 written: read; tok/s; ms a window | 3.6, 3.6 s; 69.0, 72.2; 31.2, 30.7 | 3.6, 3.5 s; 71.7, 72.9; 29.6, 30.8 |
| 37,433 tokens, 250 written: read; tok/s; ms a window | 33.8, 33.7 s; 62.1, 60.7; 33.7, 36.0 | 33.6, 33.7 s; 59.5, 57.2; 35.2, 33.5 |

The same as v0.6.0's, within the runs' spread (the window times overlap; tokens/s moves with the guesses, 119 to 135
right after 37K).

## Where it stands

| | Before (16 threads, 2026-10-18) | Now (v0.5.0, step 16, unless marked) |
| --- | --- | --- |
| Writing after 1,976 tokens | 46.7 to 61.4 tok/s | 67.4, 71.0 tok/s |
| Writing after 37,433 tokens | 41.7, 42.6 tok/s | 62.2, 63.0 tok/s |
| Writing after 139k tokens | 23 tok/s at 150k (2026-10-17) | 55.5 tok/s (one run) |
| Writing after 100k tokens (the sessions' runs) | 34.4 tok/s | 63.9 tok/s (step 8) |
| The agent benchmark, all 35 answers | | 85.9 -> 87.2, 90.6 tok/s (step 7, its own count); 81.9, 84.3 (step 16: every token over all the decode time) |
| The same task again in a new conversation | | 90.1 -> 97.9, 106.7 tok/s (step 7) |
| Reading 1,976 tokens | 5.4 s | 3.6 s |
| Reading 37,433 tokens | 47 s (793 tok/s) | 33.5 s (1,117 tok/s) |
| Reading 139k tokens | about 270 s at 150k (2026-10-17) | 237.4 s |
| A prompt a turn of an OpenCode session of 46K to 71K, the Gateway's LODESTAR on | | 19.2 -> 7.7 s with `--prompt-cache-message 2048` (step 11, opt-in) |
| A turn of 1,501 tokens after 38K, taken up at a checkpoint | | 6.4 s (v0.4.0) -> 5.0 s, 3.9 with `--stage-next` (step 15, opt-in) |
| The agent benchmark's prompts | | 108 s (v0.4.0) -> 90 s, 79.6 with `--stage-next` (step 15); 84.4, 85.4 s with `--prompt-cache-message` as well (step 16) |
| The next turn (3,000 tokens) of a 40K / 70K conversation after an engine restart | | 40.0 / 83.0 s -> 5.5 / 7.2 s with `--conversation-disk` (step 17; setup writes it from v0.6.0) |
| Qwen4 (step 21's engine, the 524K config): the same after an engine restart | | 62.6 / 124.9 s -> 14.5 / 13.8 s with `--conversation-disk` (step 22) |
| Qwen4 (the 524K config): writing after 45, 3,864 and 36,992 tokens, sampled as the Gateway samples | | 29.7 tok/s on poly.10 -> 37.6 on poly.12 (step 24) |

Where the time goes now after a long prompt (2026-10-19, after step 7): Nsight Systems, 5 s of writing after the
139,056-token prompt (`test_scripts/make_prompt.py 139000`), the daily flags. 10.9% of the experts came from VRAM.

| Kernel | Share of the 5 s | A call |
| --- | ---: | ---: |
| `wait_host_kernel`: the card waiting for the host, nearly all of it for the CPU's experts | 35.7% | 149 us |
| `attn_split_kernel`: the attention, reading the Q8 cache at about 277 GB/s of 336 | 18.8% | 546 us |
| `native_mmvq_multi_kernel`: the layers' own matrices | 16.4% | 29 us |
| `native_small_mmvq_kernel`, `gemv_kernel` | 7.4% | |
| `native_q6_k_mmvq_kernel`: the draft block's output rows | 3.8% | 759 us |

The engine's thread spent 1.1 s of the 5 in CUDA calls (0.46 s of it waiting on streams, 0.41 s launching 6,148
graphs at 66 us). The attention is at the card's bandwidth now, so it can only go faster by reading fewer bytes
(a 4-bit cache or reading a part of it, both lossy); the CPU's experts are the largest share and can go faster
without changing any result.

Step 8 measured the CPU's experts at 75 to 84% of what the RAM gives while an answer is written and brought them
to 83 to 98% (`--cpu-multi`, the same bits): the session measured 5% faster answers after 2k, the check here 1 to 2%;
after 139k not measurably faster. It is switched on.

Next, as written after step 10: whether other programs' memory use pushes the experts out of RAM and slows writing, and if so a way to keep
them resident (a proposed task); the CPU's experts' fixed costs a call, or the next layer's experts guessed from its
router (step 8); a task benchmark on this engine to tell the lossy settings' costs apart where the KL cannot
(HumanEval, tool-call success; until then no lossy knob beyond today's tail skip). The 4-bit attention cache is
built and measured (step 9): opt-in, for a context the card cannot hold otherwise, not deployed here. Step 10 measured
the four FastStrata presets against the engine of 2026-10-17 (x1.03 to x1.27 after short prompts, x1.71 to x1.98 after
139k, x1.19 to x1.33 in the agent benchmark), what UD-Q3_K_M and APEX-I-COMPACT cost in answers, and a simulated 4 GB
card, where `--kv-q8` fits 48K with UD-Q3_K_M.

Next, as of v0.5.0 (step 16), on the main path first: parked conversations kept through an engine restart (step 14:
restarts were 60% of the time spent reading prompts from their start; built and measured in step 17, in setup from
v0.6.0); a task benchmark, to tell what the options that change the answers cost where the KL cannot; then the
smaller candidates of step 14. UD-Q3_K_M's experts on a fast CPU
path and the 4 GB card come after the main path. Step 18 measured what a window of 1 to 8 tokens costs (about 6.5 to
7 ms a token more); step 19 measured z-lab's DFlash drafter's real hits with the Q4 model on our prompts: 0.91 to 1.11
of today's writing in the daily use (thinking on, the Gateway's sampling), so it is not built for this laptop.
