# FastStrata's options in detail

What each of FastStrata's options does, when setup gives it, and what it gave on the test PC (an RTX 3060
Laptop 6 GB, a Ryzen 7 5800H, 64 GB of DDR4-3200, Windows 11, Qwen3.6-35B-A3B UD-Q4_K_M). The summary and
the four presets' results are in the [README](../README.md); every run is in
[OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md).

## All of them together

Eight changes to the `strata-poly` engine and its settings, each measured on one laptop with Qwen3.6-35B-A3B, the
old and the new build in turns. Every run, and what was tried and left out, is in
[OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md). All of them together, as measured after step 8 (step 10 measured them
again against the 2026-10-17 engine for all four presets: [RESULTS.md](RESULTS.md#results)):

| | Before: the engine's defaults with `--kv-q8` | Now: setup's config for this laptop |
| --- | ---: | ---: |
| Writing after a 2K prompt | 46.7 to 61.4 tok/s | 71.3 to 73.3 tok/s |
| Writing after a 37K prompt | 41.7, 42.6 tok/s | 62.1, 64.9 tok/s |
| Writing after a 100K prompt | 34.4 tok/s | 63.9 tok/s |
| Writing after a 139K prompt | 23 tok/s (at 150K, 2026-10-17) | 49.4 tok/s |
| Reading a 2K prompt | 5.4 s | 3.6 s |
| Reading a 37K prompt | 47 s | 36 s |
| Reading a 139K prompt | about 270 s (150K, 2026-10-17) | 245.7 s |

Measured on: a laptop with an NVIDIA RTX 3060 Laptop GPU (6 GB, PCIe 3.0 x8), an AMD Ryzen 7 5800H (8 cores, 16
threads), 64 GB of DDR4-3200 (60 GB to Windows), Windows 11, CUDA 13.0; Qwen3.6-35B-A3B UD-Q4_K_M (22.7 GB);
`--max-context 147456 --kv-q8 --prompt-batch 512 --tail-skip 6`; 2026-10-18 and 19 unless marked; greedy; the engine
on its own as the server drives it (`test_scripts/run_serve.py`), 300 tokens written after 2K, 250 after 37K, 400
after 139K. The 100K figures are from the session that wrote `--attn-split` (128-token answers). On top of that, a
coding agent's task given again in a new conversation was written at 97.9 and 106.7 tok/s where 90.1 (step 7).

A ninth, `--kv-q4`, is not a speedup: it fits a longer context into a smaller card, at a cost to the answers
([below](#--kv-q4-the-context-cache-in-4-bits-for-a-card-too-small-for-the-context)). A tenth,
`--prompt-cache-message`, is for a gateway that ends every prompt with a message the next one leaves out
([below](#--prompt-cache-message-a-gateways-frame-at-the-end-of-every-prompt-not-read-again)); setup writes it on NVIDIA
from v0.3.0. An eleventh, `--lend-staging`, gives the prompt batches' staging buffer to the expert cache while an
answer is written ([below](#--lend-staging-the-staging-buffers-vram-to-the-expert-cache-while-an-answer-is-written));
setup writes it on one NVIDIA card from v0.4.0. A twelfth, `--stage-next`, copies the next layer's experts while a
layer of a prompt runs, into a second staging buffer the expert cache lends for the read
([below](#--stage-next-the-next-layers-experts-copied-while-a-layer-runs)); setup writes it on one NVIDIA card of
5 GB or more from v0.5.0. A thirteenth, `--conversation-disk`, keeps the parked conversations on disk, so that an
engine restart does not read them again
([below](#--conversation-disk-parked-conversations-kept-through-an-engine-restart)); setup writes it on NVIDIA from
v0.6.0, where the data folder's disk has room.

## What setup turns on, and when

FastStrata's two models come in two presets each:

| Preset | File | Download | RAM beside an 8 GB card | VRAM setup asks for | Speed measured with FastStrata's options | `--cpu-multi`, `--graph-experts` |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Qwen3.6-35B-A3B UD-Q4_K_M | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` | 22.7 GB | ~27 GB | 6.7 GB | yes: every number on this page, and step 10 | both: Q4_K, Q5_K and Q6_K experts |
| Qwen3.6-35B-A3B UD-Q3_K_M | `Qwen3.6-35B-A3B-UD-Q3_K_M.gguf` | 17.1 GB | ~21 GB | 6.8 GB | step 10 | neither: its experts are IQ3_XXS and IQ4_XS, which neither reads |
| Ornith 1.5 APEX-I-QUALITY | `Ornith-1.5-35B-A3B-APEX-MTP-I-Quality.gguf` | 23.7 GB | ~28 GB | 6.4 GB | step 10 | `--cpu-multi` on its 20 K-quant layers of 41; `--graph-experts` |
| Ornith 1.5 APEX-I-COMPACT | `Ornith-1.5-35B-A3B-APEX-MTP-I-Compact.gguf` | 17.4 GB | ~22 GB | 6.2 GB | step 10 | `--cpu-multi` on its 10 Q4_K layers of 41 (Q3_K takes the old path); `--graph-experts` |

The RAM and VRAM are setup's estimates, at a 32K context: the VRAM a preset takes before any expert (measured on an
RTX 5090) and 2 GB of experts, and in RAM the experts the card does not hold, read through the OS file cache, and
10 GB for the rest. A larger card needs less RAM: about 10 GB once it holds every expert. A longer context takes more
VRAM: 26 KB a token past 32K, 16 KB with `--kv-q8`, 13 KB with `--kv-q4`, 10 KB with `--kv-q4-keys q4`.

Setup takes the first preset of the model that this PC has the RAM and VRAM for: UD-Q4_K_M (APEX-I-QUALITY), else
UD-Q3_K_M (APEX-I-COMPACT), else it says the PC is too small. `--model NAME --yes` installs a preset anyway: the 6 GB
laptop of the numbers above has less VRAM than setup asks for and runs UD-Q4_K_M at a 144K context, installed so. The
options are the architecture's; `--cpu-multi` and `--graph-experts` go only to a preset whose experts they read.

Setup (`START-HERE.bat`, `setup.sh`) then writes these into the model's config (`strata-<model>.json`) where the PC's
card, CPU and RAM take them, and prints each one with what it gave:

| Option | What it does | What it gave on the laptop | Setup gives it to |
| --- | --- | --- | --- |
| `--threads N` | one CPU thread a core for the experts; the engine takes every logical CPU | after 37K: 46.3, 46.7 tok/s with 8 threads, 41.7, 42.6 with all 16 (step 1) | a CPU whose cores are alike and run two threads each. A hybrid CPU keeps setup's earlier rule: with more efficiency cores than performance cores, the performance cores but one and half the efficiency cores |
| `--attn-split` | an answer's attention in one pass over the cache, on the tensor cores | after 37K: 60.2, 61.7 tok/s where 46.1, 48.5 (step 3) | NVIDIA cards from Turing (RTX 20) on |
| `--graph-experts` | each layer of an answer as one CUDA graph | 10% less time a window after 2K, 7% after 37K (step 4) | one NVIDIA card from Volta on with 5 GB of VRAM or more, not a layer split, not UD-Q3_K_M |
| `--elastic-prefill 1024` | a long prompt read in wider batches, on VRAM the expert cache lends it | 37K read in 36.0 s where 47.0, 139K in 245.7 s where 264.1 (step 5) | one NVIDIA card |
| `--lend-staging` | the prompt batches' staging buffer (500 MiB) holds cached experts while an answer is written | an agent's 35 answers 85.0, 83.9 tok/s where 82.1, 82.0; a simulated 4 GB card 11-19% faster without guesses (step 13) | one NVIDIA card (the engine checks that it maps VRAM a piece at a time) |
| `--stage-next` | a prompt's next layer's experts copied while a layer runs, into a second staging buffer the expert cache lends for the read | an agent's 1,501-token turn after 38K read in 3.88, 3.86 s where 4.97, 4.97; its 35 prompts in 79.4, 79.8 s where 90.2, 89.7 (step 15) | one NVIDIA card with 5 GB of VRAM or more (the engine checks VMM and MMQ) |
| `--suffix-drafts 256` | guesses from every conversation the engine has seen, in 160 MiB of RAM | a task given again in a new conversation 97.9, 106.7 tok/s where 90.1; a plain chat as before (step 7) | a PC with the RAM setup estimates the preset wants |
| `--cpu-multi` | the CPU's Q4_K, Q5_K and Q6_K experts read once for all the tokens of a window, the same bits | 78.2 tok/s after 2K where 74.6; 1-2% in a later check (step 8) | a preset with K-quant experts (not UD-Q3_K_M), on a CPU with AVX2 |
| `--kv-q8` | the attention cache in 8 bits: 11.7 KB a token where 22 KB | a 144K context on the 6 GB card | NVIDIA, when the context asked for does not fit the card in 16 bits by setup's estimate. Setup asks (`--yes` takes it) |
| `--prompt-batch 512` | prompt batches of 512 tokens where the engine takes 1,024: 0.7 GB more VRAM for the context | the 144K context (with `--kv-q8`) | as `--kv-q8`, where 8 bits alone do not make the context fit |
| `--kv-q4`, then `--kv-q4-keys q4` | the attention cache's values in 4 bits and its keys in 8 (8.9 KB a token), then the keys in 4 bits too (6.2 KB); lossy, more than `--kv-q8` ([below](#--kv-q4-the-context-cache-in-4-bits-for-a-card-too-small-for-the-context)) | 184K and 256K on the 6 GB card, where `--kv-q8` holds 144K | NVIDIA, only where even `--kv-q8` with batches of 512 does not fit the context asked for, by setup's estimate. Setup says what it costs and asks (`--yes` takes it) |
| `--conversation-cache-mib 12288`, `--conversation-cache-slots 8` | 12 GiB for 8 parked conversations where 8 GiB for 4 | not measured for speed (step 2) | a PC with 24 GB of RAM more than setup estimates the preset wants (the laptop: 60 against 29) |
| `--conversation-disk <the data folder>\conversations`, `--conversation-disk-mib 4096` | the parked conversations on disk too, up to 4 GiB, so that an engine restart does not read them again ([below](#--conversation-disk-parked-conversations-kept-through-an-engine-restart)) | the next turn of a 40K / 70K conversation after a restart 5.5 / 7.2 s where 40.0 / 83.0 (step 17); Qwen4 14.5 / 13.8 s where 62.6 / 124.9 (step 22) | NVIDIA, with the conversation cache on, where the data folder's disk has 20 GB free (4 GiB of files and the 10 GiB the engine keeps free beside them) |

- **AMD cards** get `--threads`, `--suffix-drafts`, `--cpu-multi` and the conversation cache: the others are CUDA
  code that was neither built nor run for HIP.
- **Ornith 1.5** gets them all; step 10 measured them with it. It gets no `--tail-skip`: what that costs its answers
  was not measured. The models FastStrata does not support get none of these options.
- **Qwen4-35B-A3B** (experimental) runs on upstream PolyStrata's engine with FastStrata's patches (README, Qwen4), which
  has none of the options above but the conversation cache and `--conversation-disk` (step 22). Setup gives it its
  own: `--kv q8_0`, `--prompt-batch 512`, `--kv-resident 65536` past a 64K context (step 21), and with speedups on
  `--threads`, the conversation cache's slots and `--conversation-disk` on the rule of the table above.
- **What setup never turns on:** what changes the answers to buy speed. `--tail-skip 6` stays as setup wrote it for
  Qwen3.6 before, and `--weight-cut` and `--defer-experts` stay off (step 6: `--defer-experts 5` was 5% faster and
  changed tokens the reference answers were sure of; `--weight-cut` was slower than the tail skip at the same cost).
  `--kv-q8` rounds the cache to 8 bits, and `--kv-q4` to 4: against the 16-bit cache the first changed the most
  likely token at 1.2 to 2.3% of an answer's steps and once in 4,500 where that cache was 60% or more sure, the second
  at 1.9 to 3.3% and 8 times (step 9). Setup gives them only where the context does not fit otherwise, the one of the
  most bits that fits, says what it costs, and asks.
- **The engine.** No ready-made engine of this fork exists. The release's engines are named after the hash of the
  source they were built from, so setup finds none for this source and compiles it (it installs the C++ compiler and
  the CUDA toolkit first, asking once; some minutes). Before it writes an option, setup looks for it in the engine's
  file: an engine without it (the PolyStrata project's release, which has none of them) does not get it, and setup says so.
- **Turning them off.** `START-HERE.bat --setup --speedups off` (`./setup.sh --setup --speedups off` on Linux) writes
  the config as setup did before them, and setup run again keeps that choice; `--speedups on` turns them on again.
  One option alone: delete it from `args` in `strata-<model>.json`; a later `--setup` run writes it back. The rule is
  `poly_speedups()` in [setup.py](../setup.py), its tests `tools/test_setup_speedups.py`.
- **A card under 5 GB** gets no `--graph-experts`: on the simulated 4 GB card one run of two stopped with "graph
  experts: the card gave up waiting for the host" (cause not found), and it gave about 3% there (55.0 against 53.5
  tok/s, step 10).
- **Not measured:** other cards and CPUs, Linux, AMD cards, a real 4 GB card, a layer split. Not built: the engine on Linux (where GCC compiles `--cpu-multi`'s AVX2 file), HIP and SYCL.

## `--kv-q8`: the context cache in 8 bits

This fork adds the option **`--kv-q8`** to the `strata-poly` engine: the attention caches of Qwen3.5 / 3.6
(GGUF architecture `qwen35moe`) are kept in Q8_0, int8 values with an fp16 scale for each 32, instead of fp16. For
Qwen3.6-35B-A3B that is 11.7 KB a token instead of 22 KB. The cache takes its VRAM from the expert cache as the
conversation grows, so the same card holds about twice the context: on a 6 GB laptop card 144K tokens, where fp16
runs out at about 75K. Without the option the engine is unchanged: its fp16 attention kernels give the old kernels'
results bit for bit (a test of `attend()` and `attend_batch()` on fixed inputs).

Setup gives it where the context asked for needs it ([above](#what-setup-turns-on-and-when)). By hand: add
`"--kv-q8"` to the `args` of the model's config (`strata-qwen36-<size>.json`) and raise `--max-context`. There is no
ready-made engine with the option: setup compiles it from this repo (by hand: CUDA 13.0, Visual Studio 2022 Build
Tools; the steps are in [AGENTS.md](../AGENTS.md#local-modifications--gateway-integration-do-not-overwrite), item 5). It
was measured with Qwen3.6-35B-A3B only; Ornith 1.5 has the same architecture and was not tested.

**Speed by how full the context is**, the PC and settings below:

| Context in use | Writing the answer | Reading the prompt the first time |
| --- | ---: | ---: |
| a short chat (under 1K tokens) | 40-55 tok/s | at once |
| 3K | ~55 tok/s | ~7 s |
| 32K | 44-47 tok/s | 40 s (~800 tok/s) |
| 62K | 39-41 tok/s * | ~55-60 s * |
| 120K | 27-28 tok/s * | ~160 s * |
| 130K | ~27 tok/s * | ~4 min * |
| 146K (the window almost full) | 21.5 tok/s | 261 s (~560 tok/s) |

\* Measured with the default `--prompt-batch 1024`. The batch did not change the writing speed (47 against 49 tok/s at
32K), and with 512 a prompt reads about 17% slower, which the reading times of these rows include.

A long prompt is read once: the same conversation continues from the server's conversation cache, and the next answer
starts after about 0.2 s. The writing speed depends on the text too, since the model's MTP block guesses tokens ahead:
code and repetitive text go faster than free prose. With fp16 and a 64K window the same PC wrote 49 tok/s at 32K and
37 at 62K (the same prompts with `--kv-q8`: 54 and 41).

| Measured on | |
| --- | --- |
| Computer | laptop, AMD Ryzen 7 5800H (8 cores, 16 threads), 60 GB RAM, Windows 11 Pro |
| Graphics card | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB, driver 617.42 |
| Model | Qwen3.6-35B-A3B UD-Q4_K_M by Unsloth (22.7 GB, with the MTP block) |
| Engine | `strata-poly` built with CUDA 13.0 for sm_86; `--kv-q8 --max-context 147456 --prompt-batch 512 --tail-skip 6 --conversation-cache-mib 8192` |
| Test | 2026-10-17, greedy, reasoning off, answers of about 190 tokens, the prompt cut from this repo's `docs/*.md` |

**Why 144K and not more:** at 159K tokens (`--prompt-batch 512`) no expert was left in VRAM and none of it was free.
Past that, Windows moves the card's memory to system RAM, which slowed decoding several times in measurements by
the engine's authors. At 144K about 0.17 GB of experts stay as a margin that other programs can take. More experts in VRAM
did not speed up the writing here (891 against 1,207 experts: 49 tok/s at 32K both times), so the VRAM goes to the
context.

## `--attn-split`: an answer's attention in one pass over the cache

While an answer is written, the engine runs 1 to 8 tokens at a time (the one it knows and its guesses). For each
attention layer the old kernels read the keys, write every score to memory, read the scores back for the softmax and
then read the values in only 16 launch blocks, at about 46 GB/s of the card's 336 GB/s. At a 37K context that took
a quarter of the time an answer was written (24.5% in the profile below). With **`--attn-split`** one kernel reads each 512 rows of the cache once for
all the tokens of the call, on the tensor cores, and keeps the scores, the softmax and the weighted values as it goes;
a small second kernel adds the blocks up. It is for Qwen3.5 / 3.6 (with or without `--kv-q8`) on NVIDIA cards from
Turing (RTX 20) on; anywhere else, and without the option, the old kernels run unchanged. To use it, add
`"--attn-split"` to the `args` of the model's config.

| Context in use | Writing the answer, old kernels | with `--attn-split` | Time a window of tokens takes |
| --- | ---: | ---: | ---: |
| 2K | 72.7 tok/s | 75.4 tok/s | 37.7 -> 37.4 ms |
| 37K | 55.2 tok/s | 72.9 tok/s | 55.8 -> 43.5 ms |
| 100K | 34.4 tok/s | 60.4 tok/s | 77.3 -> 50.1 ms |

The same PC as above, `--kv-q8 --max-context 147456 --prompt-batch 512 --tail-skip 6`, greedy, the prompt cut from
this repo's source code, the old and the new kernels in turn twice; each value is the mean of four answers of 128
tokens that went on from the cached prompt. Code is easy to guess, so 84-94% of the guesses were right: these
speeds are higher than the table above for any text, the ratio between the two columns is the point. A window's
time does not depend on how many guesses were right. The first answer after a prompt, which also records the
layers' CUDA graphs, went from 50.0 to 74.3 tok/s at 37K and from 32.3 to 52.3 at 100K.

The attention of one call alone (`poly_attend_split_test --time`, random cache in Qwen3.6's shape, Q8_0):

| Tokens in the call | at 37K: old -> new | at 100K | at 147K |
| --- | ---: | ---: | ---: |
| 1 | 649 -> 167 us | 1,681 -> 401 us | 2,505 -> 573 us |
| 2 | 1,121 -> 195 us | 2,636 -> 439 us | 3,917 -> 622 us |
| 4 | 2,607 -> 254 us | 6,077 -> 573 us | 9,011 -> 853 us |
| 8 | 4,312 -> 421 us | 10,657 -> 1,104 us | 15,755 -> 1,655 us |

With one token at 147K the new kernel reads the cache at 279 GB/s. In an Nsight Systems profile of an answer at 37K
the attention kernels went from 24.5% of the time to 6.6% (841 to 170 us a call).

The products take the queries, the cache's values and the softmax's weights as halves and add floats, as the engine
already does when it reads a prompt, so the answers can move a little. On random caches the results differ from the
same attention in doubles by up to 7e-4 of the largest value (the old kernels: under 1e-6). Following the same answer
token by token, the most likely token changed at 4 of 256 steps (4 prompts, `--window 1`) and at 3 of 256 with
guesses on, each time where two tokens were within 0.12 of each other in probability; for comparison, the old kernels
with `--window 1` against `--window 8` changed it at 8 of 256 steps. A token still comes out the same, bit for bit,
whatever tokens are beside it in a call. Not tested: AMD cards, Turing, other models than Qwen3.6-35B-A3B.

## `--graph-experts`: a layer as one launch, the card and the CPU taking turns

While an answer is written, every layer goes from the card to the CPU and back. The card runs the layer up to its
router; the engine's thread waits for it, routes, hands the card the experts that are in VRAM (five launches) and
computes the others itself, then hands the card the rest of the layer. In an Nsight Systems profile of an answer of
400 tokens after a short prompt, the engine's thread spent 3.9 of the 5.8 seconds inside CUDA calls: 85,000 kernel
launches (1.2 s), 9,200 waits for the router's event (1.1 s) and 24,900 graph launches (0.9 s).

With **`--graph-experts`** each layer of an answer is one recorded CUDA graph: the end of the layer before it, the
layer up to its router, the shared expert, and the experts in VRAM. Those experts' kernels read the list the host
makes of them (which slot, which token, what weight) from VRAM, so their launches are the same for every token.
Inside the graph the card waits on a word in pinned memory for that list and for the CPU's experts, and writes one
when the router's scores are out; the host spins on that word instead of waiting for an event. The engine's thread
launches each layer's graph while the card is on the one before, and otherwise only routes and computes the CPU's
experts. It is for Qwen3.5 / 3.6 on one NVIDIA card from Volta (compute capability 7.0) on; anywhere else the
layers run as without it. To use it, add `"--graph-experts"` to the `args` of the model's config.

| Context in use | Writing the answer, without | with `--graph-experts` | Time a window of tokens takes |
| --- | ---: | ---: | ---: |
| 2K | 79.3 tok/s | 81.8 tok/s | 34.3 -> 30.7 ms |
| 37K | 73.4 tok/s | 75.2 tok/s | 41.4 -> 39.4 ms |
| 100K | 62.1 tok/s | 63.9 tok/s | 45.1 -> 44.8 ms |

The same PC and settings as the `--attn-split` table, with `--attn-split --threads 8` as this PC's config has them;
the build without the option and the one with it in turn twice, each value the mean of four answers of 128 tokens
that went on from the cached prompt. How many guesses were right moves the tokens/s from answer to answer (69 to
82 tok/s at 37K without the option), so the time a window takes is the steadier figure. An earlier run of the same
code gave 33.1 -> 29.2 ms at 2K, 40.5 -> 38.9 at 37K and 43.0 -> 42.8 at 100K. At 100K the card's attention is
most of a layer, and that is the same either way.

In the profile above the answer took 5.1 s where 5.8, and the engine's thread spent 1.5 s in CUDA calls: 7,700 graph
launches (0.58 s), 14,700 kernel launches (0.17 s: the guessing block's, the logits' and those of the few calls
that are not replayed, none of which are in graphs) and 0.70 s waiting for the card at the end of a window or a
guess; 5 ms went to events.

What was tried and left out: a first version took a window's tokens through the layers together only, where the
engine can also take them in two halves, one half's layer on the card while the CPU computes the other's experts.
It was no faster (33.6 -> 32.9 ms at 2K, 43.0 -> 43.9 at 100K), so the halves are in, chosen by timing as
before. A thread of its own for the launches was slower than the engine's thread (31.4 against 29.2 ms at 2K, 44.5
against 42.8 at 100K, in the same run): it took a core from the CPU's experts. The experts' kernel was first laid out
as the kernel it replaces, an entry of the list a row of blocks; sized for the longest list, the blocks past a
shorter one's end took 45 microseconds at 32 entries, longer than the products. A block now takes every second
entry, which is within 15% of the old kernel from 1 to 32 entries (`poly_expert_list_test --time`).

The host routes as before and every kernel gives the bits of the launches it replaces, so the sums are the old
path's: with the tail skip off (`STRATA_ROUTE_TAIL_SKIP=0`) and the expert cache held as it was loaded
(`--expert-swaps 0 --vram-reserve-mib 1024`), the build without the option and the one with it wrote the same 712
greedy tokens on five prompts. With `--tail-skip` an answer also depends on whether a window went through a layer
whole or in halves, which the engine chooses by timing: the build without the option, run twice, parted from itself
on four of the five prompts, and the one with it parted from it at the same tokens. `poly_expert_list_test` (needs
a card) checks the new kernel against the old one, bit for bit. Not tested: other cards, other models than
Qwen3.6-35B-A3B; on AMD (HIP) it is not built and the option leaves the layers as they were.

## `--elastic-prefill`: a long prompt in a wider batch, on VRAM the expert cache lends it

A prompt is read in calls of `--prompt-batch` tokens, and a wider batch reads faster: on this PC 793 tok/s in calls of
512 and 1,040 in calls of 2,048 (37K tokens). But the batch's buffers take about 0.4 MiB of VRAM a token for as long
as the engine runs, out of the expert cache: 962 experts in VRAM with 512, 601 with 2,048. That is why the 144K
config reads in calls of 512. While a prompt is read the expert cache helps little, since every expert outside it
passes through the staging buffer anyway.

With **`--elastic-prefill N`** a prompt of N tokens or more borrows that VRAM for the read: the expert cache gives up
the experts it values least (those it would give up for a longer context), the wider batch's buffers are mapped in
their place, and when the read is done the buffers go and the same experts are uploaded again, before the answer's
first token. The batch is the widest that fits in the VRAM free and the expert cache, of `--elastic-batch` (default
4096) and its halves, and never wider than the longest stretch of the prompt between two of the server's checkpoints,
which no call crosses (one every 2,048 tokens by default, `--prompt-cache-every`). Near a full context nothing fits,
and the prompt is read as before. It is for Qwen3.5 / 3.6 on one card that maps VRAM a piece at a time; anywhere
else, and without the option, nothing changes. To use it, add `"--elastic-prefill", "1024"` to the `args` of the
model's config.

| Prompt read fresh | without | with `--elastic-prefill 1024` | Calls of | The expert cache lent / had back in |
| --- | ---: | ---: | ---: | ---: |
| 2K (1,972 tokens) | 5.49 s (359 tok/s) | 3.66 s (539 tok/s) | 2,048 | 860 MiB / 0.24 s |
| 37K | 46.7 s (801 tok/s) | 36.0 s (1,037 tok/s) | 2,048 | 832 MiB / 0.16 s |
| 100K | 165.7 s (603 tok/s) | 139.5 s (717 tok/s) | 2,048, then 1,024 | 832 and 384 MiB / 0.16 and 0.08 s |

The same PC as above with this PC's Qwen3.6 config as it is (`--kv-q8 --max-context 147456 --prompt-batch 512
--tail-skip 6 --threads 8 --attn-split --graph-experts --conversation-cache-mib 12288 --conversation-cache-slots 8`,
the prompt cache's checkpoints on), the build without the option (this PC's `engine-poly` build) and the one with it
in turn twice, a new engine for each prompt so that nothing is resumed, then 128 tokens written. The engine reads at
most 65,536 tokens at a time, and before each read the attention caches take the VRAM for its rows: the 100K prompt
is two reads, and the second finds less of the expert cache to lend. The time to lend the cache (20 to 60 ms) and to
have it back is in the prompt's time.

Without checkpoints (`--prompt-cache 0`) a call can be longer than 2,048 tokens: the 37K prompt as an engine's first
request went in calls of 4,096 in 33.7 s (1,110 tok/s, against 46.5 s without the option), the cache lending 1.4 GiB
and having it back in 0.29 s. With `--prompt-cache 0` the 100K and 37K prompts back to back (137,344 tokens, the 144K
window nearly full) read in 243.9 s against 262.5 s: the first of the three reads went in calls of 2,048, the other
two fell back to 512 (192 to 256 MiB left in the cache), and the run ended with 100 MiB of VRAM free, as without the
option. Otherwise an engine with the option ended its runs with 14 to 16 MiB less VRAM free (58 against 74 MiB after
2K); where that leaves less than half of what the engine keeps free, the next request takes it from the expert cache.

The answer after the prompt is written as fast as before: after 37K with no guesses (`--window 1`), 53.7 tok/s
without the option and 53.9 with it, 18.6 ms a token either way. With guesses a window took 39.7 -> 34.1 ms after 2K,
42.8 -> 41.6 after 37K and 43.0 -> 43.2 after 100K, and the tokens/s moved by up to 7% either way: the two builds
wrote different text (a wider batch splits the sums otherwise, as `--prompt-batch 2048` does), and some text is
guessed more easily.

The read in calls of b tokens is the one `--prompt-batch b` makes: with no expert cache in either run (another program
held VRAM while the engine loaded), `--elastic-batch 2048` and `--prompt-batch 2048` wrote the same 128 greedy tokens
on two 6K prompts, and so did 4096; `--prompt-batch 512` parted from them after 112 and after 11 tokens. With a
cache the two differ from the first token's probabilities on (the same 41 of 48 greedy tokens, where 512 and 2048
share 24): an expert in the cache and one that is copied for the read are multiplied in different launches, and the
answer runs with 601 experts in VRAM in one case and about 915 in the other. After a read every cached expert was
checked against the file, byte for byte. Without the option the build gives the same tokens and the same top-3
probabilities at every step as the build before it (two 6K prompts, 64 steps).

What was measured and left out: the staging buffer (a layer's experts, about 0.5 GB here) also lies idle while an
answer is written, and could be lent to the expert cache then. With 64 MiB instead, the cache had 1,200 experts in
place of 962, and an answer after 2K with no guesses came at 60.7 tok/s against 58.7 (57.2 to 62.7 from run to run),
while every prompt would have to give the 0.5 GB back first. Not tested: other cards, other models than
Qwen3.6-35B-A3B, Linux; on AMD (HIP) and Intel (SYCL) it is not built.

## `--weight-cut` and `--defer-experts`: less time on the CPU's experts, at a cost to the answers

On a 6 GB card most of an answer's time goes to the experts outside VRAM, which the CPU computes. `--tail-skip N`
(setup gives Qwen3.6 6) leaves out an expert outside VRAM that every token of a window ranks at place N+1 or later.
Two more ways, both off unless asked for:

- **`--weight-cut P`**, in place of the tail skip: a token keeps its first two experts and those in VRAM, then those
  outside VRAM in the router's order until what it keeps holds P of its experts' weight, and does without the rest;
  its weights are scaled up to their sum again.
- **`--defer-experts K`** (Expert Deferral, from KTransformers), with `--graph-experts`: a layer's experts outside
  VRAM that every token of a window ranks at place K or later are computed while the card runs the end of the layer
  and the next one's start, and their sum is added at the end of the next layer. None of the last layer's, and
  prompt batches are not touched. It goes with the tail skip: `--tail-skip 6 --defer-experts 5` leaves out places 7
  and 8 and defers 5 and 6.

What they cost was measured with `test_scripts/quality.py`: every setting writes the same greedy reference answers
(five agent-style prompts of 1.3k to 3.7k tokens, 300 tokens each, the reference with no lossy knob), and the KL of
its 20 most likely tokens against the reference's is taken at every step. Two runs of the reference's own flags
differ by a KL of 0.0013 (which experts the cache holds moves with timing). RTX 3060 Laptop 6 GB, this PC's Qwen3.6
config's flags; speed on the same text, against the reference's flags run before and after:

| Setting | Top-1 changed | Mean KL | Speed |
| --- | ---: | ---: | ---: |
| `--tail-skip 6` (setup's) | 1.6% | 0.0060 | x1.15 |
| `--tail-skip 5` | 2.6% | 0.0102 | x1.20 |
| `--weight-cut 0.9` | 2.3% | 0.0061 | x1.09 |
| `--defer-experts 7` | 1.9% | 0.0033 | x1.11 |
| `--tail-skip 6 --defer-experts 5` | 2.4% | 0.0095 | x1.24 |

The cut by the router's weight is slower than the tail skip at the same KL. Deferral gives more speed than the tail
skip at the same KL (`--defer-experts 7` x1.11 against `--tail-skip 7` x1.05, both about 0.0034) as long as it
defers little: what the CPU computes late must be done before the next layer routes. The changes of the top token
under the tail skip and the deferrals are at near ties (the reference gave its token less than 60%), as between two
runs of one build. Every setting, the 2k and 37k speeds and the recommendation:
[docs/OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 6. Without the options the build gives the same top-20
probabilities as the build before it, byte for byte. Not tested: other cards, other models than Qwen3.6-35B-A3B, a
task benchmark; on AMD (HIP) and Intel (SYCL) it is not built, and the deferral needs `--graph-experts` (CUDA).

## `--suffix-drafts`: guesses from every conversation the engine has seen

While an answer is written, strata-poly checks guesses a window at a time: the model's draft block guesses up to 3
tokens, and `--lookup` (on by default) guesses what followed an earlier repeat of the last tokens inside the
conversation it holds. A coding agent repeats itself across conversations too: a subagent quotes the code the main
agent just wrote, a second session gets the same task, tool calls look alike from one conversation to the next.

With **`--suffix-drafts MIB`** the guesses from repeats come from every prompt and every answer since the engine
started (SuffixDecoding, Oliaro et al., NeurIPS 2025), kept in an index of about MIB MiB of RAM that drops its oldest
text first, in place of `--lookup`. Where the last tokens were seen in several places, it guesses what most of them
went on with, and how sure it is (the share of the places that agree) goes into the choice between its guess and the
draft block's. A conversation's next turn adds only its new tokens. **`--suffix-corpus FILE`** adds files to guess
from (token ids, a file a line: `tools/suffix_corpus.py` makes one). Every guess is checked by the model, as before,
so the answers are the ones the engine writes without it. To use it, add `"--suffix-drafts", "256"` to the `args` of
the model's config: 160 MiB of RAM, and about 1 us of the engine's thread a guess.

| Conversation, replayed in one engine | Answers | Without | `--suffix-drafts 256` | Guessed tokens right a window |
| --- | ---: | ---: | ---: | ---: |
| an agent edits three files (read, edit, read again) | 15 | 89.0 tok/s | 90.2 tok/s | 2.84 -> 2.97 |
| a subagent reads them and quotes the new code | 2 | 86.0 tok/s | 87.0 tok/s | 2.36 -> 2.49 |
| a new conversation is given the first one's task again | 14 | 88.9 tok/s | **99.3 tok/s** | 2.79 -> 3.78 |
| a plain chat about bicycles (no tools, no files) | 4 | 74.0 tok/s | 74.9 tok/s | 1.00 -> 0.97 |

RTX 3060 Laptop 6 GB, Qwen3.6-35B-A3B UD-Q4_K_M, this PC's Qwen3.6 config (`--kv-q8 --max-context 147456
--prompt-batch 512 --tail-skip 6 --threads 8 --attn-split --graph-experts --elastic-prefill 1024
--conversation-cache-mib 12288 --conversation-cache-slots 8`), greedy, thinking off, `test_scripts/agent_bench.py`:
the four conversations one after the other in one engine, the same prompts for both settings, three runs each in
turns. Within one conversation the default lookup already sees everything the agent read and wrote, so the gain there
is inside the spread from run to run (87 to 92 tok/s); it comes where a conversation repeats another. The plain chat
is not slowed. With the option, the top-20 probabilities of `test_scripts/quality.py`'s answers moved as little as
between two runs without it, and without the option they are the build before's, byte for byte. Every number:
[docs/OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 7. Not tested: thinking on, conversations past 15K
tokens, through the server, other cards and models; AMD (HIP) and Intel (SYCL) builds (the index is host code).

## `--cpu-multi`: the CPU's experts at the speed of the RAM

On a 6 GB card most of the experts an answer meets are computed on the CPU (89% after a 139K prompt here), and the
card waits for them about a third of the time. strata-poly took their dot products from ggml-cpu a row and a token at
a time: an expert two tokens of a window use had each row unpacked twice, and the down products went in short pieces
of many experts. While an answer was written they read 32 to 35 GB/s of the 42 to 43 that a plain read of this
laptop's RAM gives. With **`--cpu-multi`** the Q4_K, Q5_K and Q6_K experts go through the engine's own AVX2 rows: ggml's
arithmetic with the loop over the tokens inside, so a row is read and unpacked once for every token that uses it and
each token gets ggml's result to the bit, and the down products in wider tasks. The answers are the ones without it:
with the expert cache fixed, the top-20 probabilities are the build before's byte for byte. To use it, add
`"--cpu-multi"` to the `args` of the model's config. Other expert types and CPUs without AVX2 run as before.

| | Without | `--cpu-multi` |
| --- | ---: | ---: |
| The CPU's experts alone (`poly_cpu_experts_bench`), windows of 1 / 4 / 8 tokens | 38-40 / 34 / 30 GB/s | **41-42 / 42-43 / 40-41 GB/s** |
| Writing after a 2K prompt (three runs each) | 74.6 tok/s, 29.4 ms a window | **78.2 tok/s, 28.2 ms a window** |
| Writing after a 139K prompt (four runs each) | 52.1 tok/s, 44.3 ms a window | 50.7 tok/s, 43.9 ms a window |
| Writing the same answers (`test_scripts/quality.py`, 1.3K to 3.7K prompts, six runs each) | 63.3 tok/s | **66.2 tok/s** |
| `test_scripts/agent_bench.py`, 35 answers of an agent session and a chat (two runs each) | 84.2 tok/s | **87.3 tok/s** |

RTX 3060 Laptop 6 GB, Ryzen 7 5800H with DDR4-3200, Qwen3.6-35B-A3B UD-Q4_K_M, this PC's Qwen3.6 config (`--kv-q8
--max-context 147456 --prompt-batch 512 --tail-skip 6 --threads 8 --attn-split --graph-experts --elastic-prefill 1024
--suffix-drafts 256`), greedy, the two builds in turns. After 139K the CPU's experts read faster (35.5 to 41.8 GB/s
against 34.1 and 35.2) but the answers were not measurably faster: many windows there go through the layers in two
halves, whose calls share few experts, and the runs' texts differed. With the cache's swaps on, which experts the card
holds follows the timing of its uploads, so a faster CPU moves the answers as much as a second run does, except at one
step of one of the five prompts, where all three runs changed a token the reference held at 67%. Every number,
the bench and what was tried and left out (a guess of the next layer's experts read ahead, a repacked copy in 2 MB
pages): [docs/OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 8. Not tested: other CPUs, through the server,
Linux and GCC, AMD (HIP) and Intel (SYCL) builds (host code).

## `--kv-q4`: the context cache in 4 bits, for a card too small for the context

For a card that cannot hold the context its user needs with `--kv-q8` (a 4 GB gaming card, or the 6 GB laptop past
144K), **`--kv-q4`** keeps the attention cache's values in Q4_0 (4-bit codes, an fp16 scale for each 32, as ggml's
`q4_0`) and its keys in Q8_0, and **`--kv-q4-keys q4`** the keys in Q4_0 too. Qwen3.5 / 3.6 only, as `--kv-q8`. It is
not for speed, and it changes answers more than `--kv-q8` does; setup gives it only where `--kv-q8` would not fit the
context asked for, and says what it costs ([above](#what-setup-turns-on-and-when)). By hand: replace `"--kv-q8"` in
the model's config (`strata-qwen36-<size>.json`) with `"--kv-q4"`, or with `"--kv-q4-keys", "q4"`, and raise
`--max-context`.

| Cache | A token of Qwen3.6 | Context on the 6 GB laptop (UD-Q4_K_M) | Top token changed against fp16 | Of them where fp16 was 60% or more sure | Mean KL |
| --- | ---: | --- | ---: | ---: | ---: |
| fp16 | 22 KB | 72K (141 experts left in VRAM) | (floor 0.6-0.7%) | 0 | (floor 0.0006-0.0007) |
| `--kv-q8` | 11.7 KB | 144K (35 left) | 1.2-2.3% | 1 in 4,500 steps | 0.0025-0.0038 |
| `--kv-q4` | 8.9 KB | 184K (105 left; about 200K by its bytes) | 1.9-3.3% | 8 in 4,500 | 0.0040-0.0079 |
| `--kv-q4-keys q4` | 6.2 KB | 256K, the model's whole context (140 left) | 2.7-4.1% | 10 in 4,500 | 0.0090-0.0127 |

The cost was measured with `test_scripts/quality.py`: every cache writes the fp16 cache's greedy answers and prints its
20 most likely tokens at each step; prompts of 1,976, 37,433 and 100,056 tokens (500 steps each, two runs) and the five
agent prompts of 1.3K to 3.7K (300 steps each, one run). It did not grow with the context. The confident changes were
tokens fp16 held at 60 to 68%, but they include an operator in a formula (`*` for `/`, which `--kv-q4-keys q4` was 81%
sure of) and a name in code (`out` for `in`). Writing after 37K: no change (61.1 to 66.4 tok/s with each); after 139K
46.6 and 46.5 tok/s with `--kv-q8`, 51.4 and 53.2 with `--kv-q4`, 55.1 and 56.8 with `--kv-q4-keys q4`, because the
smaller cache leaves more experts in VRAM (12%, 30% and 42% of those an answer met came from it): speed bought with the
answers, not a reason to use it. The 4 GB card, simulated with `test_scripts/vram_hold.py` (a second process holds 2 GB
of the 6 GB card, leaving the engine 3.0 GB): at 32K the model ran with `--kv-q4` (55.4 tok/s), `--kv-q4-keys q4` (53.5)
and `--kv-q8` (50.0) alike, with no expert in VRAM, and not with fp16; at 64K neither 4 nor 8 bits fitted without
Windows paging the card's memory (31.0 and 19.1 tok/s). So at 32K a 4 GB card does not need it; what it buys between 32K
and 64K is for a later measurement.

Measured on the laptop of the numbers above (RTX 3060 Laptop 6 GB, Ryzen 7 5800H, Qwen3.6-35B-A3B UD-Q4_K_M),
2026-10-20; every number, the kernel test (`poly_kv_q4_test`) and the 4 GB simulation:
[docs/OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 9. Without the flags the engine is the build before's, byte
for byte. Not tested: a task benchmark (HumanEval, tool calls), thinking on, a real 4 GB card, Ornith 1.5; AMD (HIP)
and Intel (SYCL) builds.

## `--prompt-cache-message`: a gateway's frame at the end of every prompt, not read again

Qwen3.6's DeltaNet layers carry the conversation in a state that can only go back to a checkpoint, so a prompt that
parts from the one before anywhere but at its end is taken up at the last checkpoint before that place. A gateway
that ends every prompt with a message of its own and leaves it out of the next one, as the FastStrata Gateway does
with LODESTAR on (`=== LODESTAR TURN ===`, a system message before the reply's turn), makes every prompt part there.
The engine's checkpoints were all elsewhere: at the reply's turn and before the last token, both past the frame, and
every 2,048 tokens, where six kept and the rule for which one goes left only old ones far back. On a 71K-token OpenCode
session the engine took prompts up at 38,912 and then 53,248 turn after turn, reading 6.7K to 17.5K tokens a turn
where 500 to 11,000 were new.

With **`--prompt-cache-message N`** the engine also takes a checkpoint where the prompt's last message begins, when
that message is N tokens or fewer, and keeps it with the turn's and the end's until the next prompt. Setup writes
`--prompt-cache-message 2048` on NVIDIA from v0.3.0, whether LODESTAR is on or not (the Gateway's frame stays under
about 2,000 tokens, and LODESTAR is switched in the app without setup); an install made before adds
`"--prompt-cache-message", "2048"` to the `args` of the model's config. It needs an engine built from this source (the
ready-made one of v0.3.0 on), as an older one stops at the unknown option. It
takes no RAM beyond the six checkpoints there are. A read that passes the new checkpoint is cut in two there, which
can move the answers as another batch size does. Without the flag the engine takes every prompt up where the build
before does.

| The user's OpenCode session, its prompts sent to the engine in order | Old | `--prompt-cache-message 2048` |
| --- | ---: | ---: |
| LODESTAR on: 13 prompts of 45.9K to 70.8K, tokens read a turn | 11,541 | **2,640** |
| of them read again, before where the prompt parted from the one before | 8,902 | **1** |
| the prompt's time a turn | 19.4, 19.0 s | **7.7, 7.7 s** |
| LODESTAR off: 44 prompts of 14.1K to 51.1K, tokens read a turn | 2,378 | 2,130 |
| the prompt's time a turn | 4.9, 4.9 s | 4.9, 4.9 s |

`test_scripts/resume_bench.py run` with the daily flags of this laptop, the two builds in turns, two runs each, 16
tokens an answer. With LODESTAR off most prompts go on from the end of the one before: four that went back to an
earlier point read 2.4K to 3.7K tokens fewer and were 1.7 to 2.1 s faster, and the others took 0.15 s more each for
the checkpoint, so it gains nothing there. The same prompts through the conversation cache alone, with an engine that
is a hash of the tokens (`src/poly/resume_replay.cpp`, `test_scripts/resume_bench.py replay`), give the same places
and the places the engine's own log showed in the session. Every number:
[docs/OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 11. Not tested: other gateways and clients, Ornith 1.5, GLM
(whose template opens a turn with a token of its role: the checkpoint goes where the reply before began), AMD (HIP) and Intel
(SYCL) builds (host code).

## `--lend-staging`: the staging buffer's VRAM to the expert cache while an answer is written

A prompt batch copies each layer's experts that are not cached through a staging buffer in VRAM: 500 MiB with
Qwen3.6 UD-Q4_K_M, about 270 experts' worth. An answer's calls of a few tokens never read it. With
**`--lend-staging`** that VRAM holds cached experts while an answer is written: at the answer's first call it is
moved to the end of the expert cache, the experts the answer uses most come into the free slots on the swaps' stream
(nothing waits for them), and before the next prompt batch the cache gives it back, keeping the experts used most in
the slots that stay. The same VRAM moves between the two places, so lending and taking it back cost 1.5 and 4.9 ms a
turn and the prompts read as fast as before. On a card where no expert fits beside the model's dense weights (a 4 GB
card) the loan is all the cache there is.

| On the test PC, old (v0.3.0) and new in turns | Old | `--lend-staging` |
| --- | ---: | ---: |
| The agent benchmark, 35 answers, tok/s | 82.1, 82.0 | **85.0, 83.9** |
| the CPU's experts a token written | 8.68, 8.83 ms | 8.34, 8.31 ms |
| After a 37K prompt: experts from VRAM; tok/s | 48%; 64.5 to 67.5 | 57 to 58%; 64.3 to 65.8 |
| the same without guesses (`--no-draft`), tok/s | 55.7, 55.8 | **57.2, 56.9** |
| A simulated 4 GB card, 2K prompt: experts from VRAM; tok/s | 0%; 60.4 to 67.9 | 33%; **67.3 to 72.3** |
| without guesses, tok/s | 47.5, 47.8 | **56.5, 56.5** |
| A simulated 4 GB card, 30K prompt: experts from VRAM; tok/s | 0%; 61.2 to 63.4 | 28%; 59.4 to 63.9 |
| without guesses, tok/s | 46.6, 46.6 | **52.1, 51.6** |

The RTX 3060 Laptop 6 GB with Qwen3.6 UD-Q4_K_M and the daily flags; the 4 GB card is this card with 2 GB held by
`test_scripts/vram_hold.py --card 4096`. The answers move as much as between two runs without it (which experts the
card computes and which the CPU moves the sums a little, as the cache's swaps already do): `test_scripts/quality.py`
gave 1.07% and 1.33% of the steps' most likely token changed with it, 1.07% and 1.13% without, none that was 60% or
more sure. It needs one card that maps VRAM a piece at a time and the swaps on (`--expert-swaps` above 0); it is off
on several cards and with `--no-gpu-experts`. Setup writes it on one NVIDIA card, of any size, as `--elastic-prefill`
(`poly_speedups()`); not on AMD cards, where it was not measured, nor on several cards. An install made before adds
`"--lend-staging"` to the `args` of the model's config (`--update` does not add new options); an engine built before
it stops at the unknown option, and setup leaves the option out of a config for such an engine and says so. On the
simulated 4 GB card it was measured with `--graph-experts`, which setup leaves out under 5 GB; without it the loan
was not measured. Every number: [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 13. Not tested: a real 4 GB card,
cards of 8 GB or more, AMD (HIP), Linux, Ornith 1.5, contexts past 37K on the whole card.

## `--stage-next`: the next layer's experts copied while a layer runs

A prompt batch of 1,024 tokens or more copies every layer's experts that are not cached to the card through a staging
buffer in VRAM: about 465 MB a layer with Qwen3.6 UD-Q4_K_M, 70 ms over PCIe 3.0 x8, and the layer's products wait for
it. Since step 15 the engine copies a layer in pieces of 64 MiB, so that the host's copy of a piece into pinned memory
runs under the card's copy of the one before (the same tokens, nothing to switch on). With **`--stage-next`** a read of
`--stage-ahead` tokens or more (1,024) also gets a second staging buffer, which the expert cache lends it for the read
(the experts used least leave the cache and come back before the answer, as with `--elastic-prefill`), and a thread of
its own copies the next layer's experts into it while the card runs the layer: the read takes about as long as its
copies. An agent's turn that is taken up at a checkpoint (`--prompt-cache-message`) gains most, because between two
layers the engine waits for the card to save the layer's state there.

| On the test PC, in turns | v0.4.0 | Pieces (default) | `--stage-next` |
| --- | ---: | ---: | ---: |
| A turn of 1,501 tokens after a 38K conversation | 6.40, 6.39 s | 4.97, 4.97 s | **3.88, 3.86 s** |
| A turn of 2,500 tokens | 7.02, 7.04 s | 5.58, 5.62 s | **4.80, 4.79 s** |
| A turn of 5,000 tokens | 10.71, 10.75 s | 9.27, 9.30 s | **7.78, 7.80 s** |
| A turn of 301 or 901 tokens | 1.40 to 3.41 s | 1.37 to 3.24 s | the same |
| The 37K prompt read fresh | 36.1, 36.1 s | 34.9, 34.8 s | **33.6, 33.5 s** |
| The agent benchmark's prompts (35 turns) | 107.5, 108.4 s | 90.2, 89.7 s | **79.4, 79.8 s** |
| its answers, tok/s | 94.9, 97.4 | 92.1, 96.9 | 95.2, 96.2 |

The RTX 3060 Laptop 6 GB with Qwen3.6 UD-Q4_K_M and the daily flags of 2026-10-25, `test_scripts/turn_read.py`,
`test_scripts/agent_bench.py` and `test_scripts/run_serve.py`. A prompt read in one call without a checkpoint (a new
conversation of up to 2,048 tokens) is not faster with it: 1,342 to 1,985 tokens took 0.03 to 0.07 s longer, as the
loan costs about 0.1 s and a layer's worth more to copy. The answers move as much as between two runs without it:
`test_scripts/quality.py` gave 1.07% and 1.20% of the steps' most likely token changed with it, 0.93% and 1.33%
without, none that was 60% or more sure; the cache lends it 512 MiB, and the experts that leave it are computed from
the staging buffer, which splits their sums another way (from free VRAM, with the cache untouched, it wrote the same
tokens as without it). It needs one card that maps VRAM a piece at a time and MMQ for the experts' types (Qwen3.5 /
3.6); it is off on several cards. Setup writes it from v0.5.0 on one NVIDIA card with 5 GB of VRAM or more
(`poly_speedups()`), not under 5 GB, where the cache has next to nothing to lend and it was not run, nor on AMD cards
or several cards. An install made before adds `"--stage-next"` to the `args` of the model's config (`--update` does
not add new options); an engine built before step 15 stops at the unknown option, and setup leaves the option out of a
config for such an engine and says so. Every number: [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md),
step 15. Not tested: other cards, a 4 GB card, AMD (HIP), Linux, Ornith 1.5.

## `--conversation-disk`: parked conversations kept through an engine restart

The conversation cache (`--conversation-cache-mib`) is in the engine's RAM, and an engine that ends takes it along.
The FastStrata Gateway ends the server, engine and all, when it swaps the model, when it closes and at Stop, and a PC
restarts now and then; the next prompt of a long conversation is then read from its first token. In the user's
sessions of 21 to 23.10 that was 60% of the time spent reading prompts from their start: 13 to 107 s a time.

With **`--conversation-disk DIR`** the engine keeps a copy of its conversation cache in `DIR`, and the next engine of
the same model takes it up and goes on where a prompt matches, as it does from RAM. After every answer the conversation
in the engine, up to its last checkpoint, is held in RAM as if it were parked (it counts in `--conversation-cache-mib`
from then on), and a thread of its own writes what the cache holds while the next request is waited for: a file for
each checkpoint's state and run of rows, which conversations that start alike share, and one for each conversation.
Each file is written under another name and renamed when whole, with a checksum, so an engine ended at any point (the
Gateway ends it with `taskkill /F`) leaves the last whole set; a damaged file is dropped, and its conversation read
again. The files are only good for the same model file, the same engine executable and the options that change what
the saved states hold (`key.txt` in the model's subfolder of `DIR`): when one of them changes, the files are deleted.
`--conversation-disk-mib N` caps what the files take (default 4,096, or `--conversation-cache-mib` when that is less),
and the volume keeps `--conversation-disk-min-free-mib N` free beside them (default 10,240): the latest conversations
stay, the oldest go. A conversation takes 11.4 MiB a 1,000 tokens (its attention rows with `--kv-q8`) and up to six
checkpoints of 63 MiB: about 0.5 GiB at 10K tokens, 0.81 at 40K, 1.15 at 70K and 2.0 at the whole 144K context;
conversations that start alike share their files (the agent benchmark's eight took 3.0 GiB). So 4 GiB hold the
conversation at the whole context and another long one.

| On the test PC, old (v0.5.0's source) and new in turns | v0.5.0 | `--conversation-disk` | No restart |
| --- | ---: | ---: | ---: |
| A 40K conversation: the next turn's first token after a restart | 40.0, 40.0 s | **5.5, 5.5 s** | 5.2 s |
| tokens read for it | 43,000 | 3,001 | 3,001 |
| A 70K conversation: the next turn's first token after a restart | 83.0, 83.1 s | **7.3, 7.2 s** | 6.5 s |
| tokens read for it | 73,000 | 3,001 | 3,000 |
| The engine's start | 3.1 to 3.2 s | 3.2 to 3.3 s | |
| On disk: the 40K conversation; the 70K one | | 833 MiB; 1,175 MiB | |
| Written in the background after the first answer; after a turn of 3,000 tokens | | 0.8 to 1.3 s; 0.2 s (160 MiB) | |
| The engine's RAM after the first answer, 40K; 70K | 7.0 GiB | +0.44 GiB; +0.78 GiB | |

| The agent benchmark, 35 answers: tok/s; its prompts | 89.7, 93.3; 82.3, 82.7 s | 89.4, 96.0, 87.4; 84.2, 80.9, 79.6 s | |

The RTX 3060 Laptop 6 GB with Qwen3.6 UD-Q4_K_M and the daily flags, the folder on the laptop's SSD,
`test_scripts/conv_disk.py restart`: the engine ended as the Gateway ends it, started again, and the conversation's
next turn of 3,000 tokens. A restart costs the turn the disk's read: 0.17 s for the 40K conversation's 519 MiB, 0.58 s
for the 70K one's 862 MiB. The tokens after a restart are those without one (2K and 37K prompts and their next turns,
with the expert cache the same in both: `test_scripts/conv_disk.py check`); without the flag the engine writes
v0.5.0's tokens. An engine ended while it was still writing left no whole conversation, and the next one read the
prompt from its start. It needs the conversation cache on (`--conversation-cache-mib`, slots), and RAM for the
conversation in the engine as soon as it has answered (0.44 GiB at 40K, 0.78 GiB at 70K, within the cache's budget).
A turn of an agent session writes 100 to 300 MiB (its new rows and a 63 MiB state for each checkpoint it took).
Setup writes it from v0.6.0 on NVIDIA, with the conversation cache on, where the data folder's disk has 20 GB free:
`--conversation-disk <the data folder>\conversations --conversation-disk-mib 4096` (`poly_speedups()`); not on AMD
cards, where it was not run. An install made before adds `"--conversation-disk", "C:\\path\\to\\a\\folder"` to the
`args` of `strata-<model>.json` (`--update` does not add new options); an engine built before it stops at the unknown
option, and setup leaves the option out of a config for such an engine and says so. Through `serve/server.py`, its process tree ended with
`taskkill /F /T` as the Gateway ends it, a 36.7K-token chat's next turn was answered 1.6 s after the server was up
again, 36,710 of its tokens taken from the disk. Every number: [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 17.
Not tested: a PC restart, a hard disk, other cards, Linux, Ornith 1.5, AMD (HIP), the Gateway itself in front of the
server.

**Qwen4.** Qwen4's engine (upstream PolyStrata's, README, Qwen4) has it too, from FastStrata's second patch
(`patches/qwen4_engine_conv_disk.patch`, step 22): the same files, key, limits and options. A Qwen4 conversation
takes 17.2 MiB a 1,000 tokens (its 8-bit cache and the indexer's keys) and up to six states of 63 MiB: 1,050 MiB at
40K, about 2.8 GiB at the 147,456 context setup writes, so 4 GiB hold that and a shorter one. A whole 524K
conversation (a context set by hand) takes 9.0 GiB, and it is kept only where both `--conversation-disk-mib` and
`--conversation-cache-mib` have room for it: what the engine holds after an answer counts in the cache, so an 8 GiB
cache holds about 460K tokens of one (computed from these sizes, not run; past it the log says "no room to hold").
On the test laptop with the daily 524K config the next turn (3,000 tokens) of a 40K conversation after a restart
started after 14.5 s where 62.6, of a 70K one after 13.8 s where 124.9; without a restart 8.5 and 12.8 s. With MTP off
(`--no-draft`) the tokens after a restart are those without one; with MTP on, as Qwen4 runs, upstream's engine writes
other tokens on each path to the same prompt (two turns in one engine, a restart, the prompt read whole), the restart's
among them. With the 524K context the engine had 1 to 3 GB of the laptop's RAM free, and the background writes took
1.8 to 28 s for 1.0 to 1.5 GiB; an engine ended before they are done leaves the last whole set. Setup writes it for
Qwen4 on the rule of Qwen3.6, where the engine it built has it (`poly_engine_flags()`): an engine built before, from
the first patch alone, does not get it, and setup says so. Through the FastStrata Gateway (thinking on, its sampling)
a 37K conversation came back from the disk after a swap to Qwen3.6 and back, its next turn's first token after 24.1 s
(the swap back included), and after the Gateway's own restart, after 5.1 s; its first read took 55.5 s. Every number:
[OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md), step 22. Not tested for Qwen4: setup's 147K context, an engine ended
while it writes, other cards, Linux.
