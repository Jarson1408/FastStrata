# Changelog

FastStrata's releases. The version is `FASTSTRATA_VERSION` in `setup.py`, which setup prints at its start and writes
into its log; each release is tagged `v<version>`. The engine inside keeps the version of upstream Strata's source
(`CMakeLists.txt`), which is another number. Every measurement named here: [docs/RESULTS.md](docs/RESULTS.md) and
[docs/OPTIMIZATION_LOG.md](docs/OPTIMIZATION_LOG.md).

## v0.7.0 - 2026-12-07

Qwen4-35B-A3B, as an experimental third model. Setup's menu offers it beside Qwen3.6 and Ornith 1.5 and never picks
it by itself. It runs on its own engine, upstream PolyStrata's v0.2.20-poly.12, which has Qwen4's MTP block (it
guesses the next tokens): setup downloads that engine's source at a pinned commit, checks its files' SHA-256, applies
FastStrata's two patches and compiles it. The FastStrata Gateway is a new release that writes Qwen4's own chat format.
The ready-made engine of this release is a new file,
`strata-poly-windows-x64-e8874d8a6d32dcf6.zip` (RTX 20 to RTX 50, CUDA 13.0); for Qwen3.6 and Ornith it writes
v0.6.0's tokens.

- Qwen4-35B-A3B UD-Q4_K_XL (Unsloth's, a 36 GB download in two files): one NVIDIA card of 6 GB or more and about
  40 GB of RAM; Visual Studio 2022's compiler and the CUDA toolkit build its engine, and setup offers to install them.
  Not on AMD cards: setup refuses Qwen4 there. On the 6 GB test laptop, with a 524K context and sampled as the Gateway
  samples with thinking on, it wrote 37.6 tok/s on average: 35.2 after a short question, 40.4 after 3,864 tokens of
  code, 37.1 after a 37K document, which it read in 43 s. Qwen3.6 writes 72, 67 and 49 tok/s after 2K, 37K and 139K
  there; which one codes better was not measured. The README's Qwen4 section has every number.
- FastStrata's patches to upstream's engine (steps 21, 22 and 24 of docs/OPTIMIZATION_LOG.md). Past 65,536 positions
  only the newest 64K of the attention cache stay on the card and the card fetches the parts in RAM it reads: without
  the patch upstream's engine read 147K in 801 s, with it 358 s. And `--conversation-disk`, which setup writes for Qwen4
  on Qwen3.6's rule: after an engine restart the next turn of a 70K conversation started after 13.8 s where 124.9.
- Setup gives Qwen4 a 147,456-token context on a 6 GB card. Up to 524,288 by hand (`--max-context 524288` in
  `strata-qwen4-ud-q4_k_xl.json`): the test laptop held half a million tokens and wrote 24.2 tok/s after 524K, which it
  read in 35 minutes.
- The FastStrata Gateway, release `fddb318` (v8.2.0): the family `qwen4` with Qwen4's chat format and sampling,
  FastStrata as an engine module of its own, the desktop app and OpenCode's config for the installed models. Setup
  puts it in place for a new install; an install that has the gateway gets it with `START-HERE.bat --gateway on`
  (`./setup.sh --gateway on`), which keeps its settings.
- The server: Qwen4's chat template, reasoning efforts and sampling, and its tokenizer (`qwen4` pre-tokenizer).
  `/completion` takes pictures as llama.cpp does (`multimodal_data` beside one `<__media__>` each in the prompt) where
  the run config has a `vision` encoder, and says so in `/health` (`completion_media`).
- Not measured: Qwen4 on other cards, on Linux, a task benchmark.

## v0.6.0 - 2026-10-27

A long conversation comes back after the model was stopped. The FastStrata Gateway stops the model when its app
closes, at Stop and when it swaps the model, and the engine kept its conversations in RAM only, so the next prompt of
a long conversation was read from its first token. Now the engine keeps them on disk too, and its next start takes them
up: on the 6 GB test laptop the next turn of a 70K conversation after a restart started after 7.2 s where 83.0, of a
40K one after 5.5 s where 40.0. The ready-made engine of this release is a new file,
`strata-poly-windows-x64-b2b4ecb4224540ea.zip` (RTX 20 to RTX 50, CUDA 13.0).

- `--conversation-disk DIR` (step 17 of docs/OPTIMIZATION_LOG.md): after every answer the engine writes what its
  conversation cache holds to DIR in the background, up to `--conversation-disk-mib` (default 4096): a conversation of
  the whole 144K context takes about 2.0 GiB, a 40K one 0.81 GiB. A file that is not whole is dropped at the next start,
  and the files are only taken up by the same model file, engine and options. The answers are written as fast as
  without it, and the tokens after a restart are those without one. It costs the RAM of the conversation in the engine
  as soon as it has answered (0.44 GiB at 40K, 0.78 GiB at 70K), inside the conversation cache's budget.
- Setup writes `--conversation-disk <the data folder>\conversations --conversation-disk-mib 4096` on NVIDIA where the
  conversation cache is on and the data folder's disk has 20 GB free. It needs this release's engine: with an older one
  setup leaves the option out and says so. An install updated with UPDATE.bat keeps its config: add
  `"--conversation-disk", "C:\\path\\to\\PolyStrata-data\\conversations"` to the `args` of `strata-<model>.json`.
- Without `--conversation-disk` the engine writes v0.5.0's tokens.

## v0.5.0 - 2026-10-26

A new engine that reads prompts faster. On the 6 GB test laptop an agent's turn of 1,501 tokens after a 38K
conversation is read in 3.9 s where v0.4.0 took 6.4, and the agent benchmark's 35 prompts in 79.6 s where 108; the
answers are written as fast as before. The ready-made engine of this release is a new file,
`strata-poly-windows-x64-f8247c52a4fa5516.zip` (RTX 20 to RTX 50, CUDA 13.0).

- A layer's experts are copied to the card in pieces of 64 MiB (step 15 of docs/OPTIMIZATION_LOG.md), so the host's
  copy of one piece runs under the card's copy of the one before: the 1,501-token turn 6.4 -> 5.0 s, a fresh 37K
  prompt 36.1 -> 34.9 s, the same tokens as v0.4.0, 0.9 GiB less pinned memory. Nothing to switch on.
- `--stage-next` (step 15): a read of 1,024 tokens or more gets a second staging buffer the expert cache lends it, and
  the next layer's experts are copied while a layer runs: the 1,501-token turn 5.0 -> 3.9 s, the agent benchmark's
  prompts 90 -> 79.6 s; the answers move as between two runs without it. Setup writes it on one NVIDIA card with 5 GB
  of VRAM or more. It needs this release's engine: with an older one setup leaves the option out and says so. An
  install updated with UPDATE.bat keeps its config: add `"--stage-next"` to the `args` of `strata-<model>.json`.
- Without `--stage-next` the engine writes v0.4.0's tokens.

## v0.4.0 - 2026-10-25

A new engine: while an answer is written, the VRAM that prompts are read through holds more of the model's experts.
On the 6 GB test laptop an agent's answers are written 3% faster; on a 4 GB card, where no expert fitted in VRAM
before, a third of them do now. The README says what a 4 GB card runs: which Qwen file, which context cache and how
long a context. The ready-made engine of this release is a new file,
`strata-poly-windows-x64-5a009f5d29282ef6.zip` (RTX 20 to RTX 50, CUDA 13.0).

- `--lend-staging` (step 13 of docs/OPTIMIZATION_LOG.md): while an answer is written, the 500 MiB staging buffer that
  prompt batches copy experts through holds cached experts, and it goes back before the next batch. On the 6 GB test
  laptop an agent's 35 answers were written at 85.0 and 83.9 tok/s where 82.1 and 82.0; on the laptop with 2 GiB held
  (a 4 GB card) a third of the experts came from VRAM where none did, 11 to 19% faster without guesses. The answers
  move as between two runs without it. Setup writes it on one NVIDIA card. It needs this release's engine: with an
  older one setup leaves the option out and says so. An install updated with UPDATE.bat keeps its config: add
  `"--lend-staging"` to the `args` of `strata-<model>.json`.
- `STRATA_ROUTE_TRACE` and `STRATA_SWAP_HALF` (step 12), tools for measuring the expert cache: a trace of the routing
  and of what the cache held, for a simulator of cache rules (in the working repository). No rule the simulator
  tried beat the engine's own by more than 3%, and tables of experts by kind of work (code, documents) did not help.
- README.md and README.pl.md: a section on a 4 GB card, measured on the 6 GB card with 2 GiB held: Q4 (UD-Q4_K_M)
  with the 8-bit context cache at 32K, Q3 (UD-Q3_K_M) up to 48K, which to take with 32 GB of RAM and with more, and
  what was not measured.
- Without the new options the engine writes v0.3.0's tokens.

## v0.3.0 - 2026-10-24

A new engine: with LODESTAR on, a turn's prompt is read in 7.7 s where it took 19.3 (the user's own OpenCode session
replayed on the 6 GB test laptop, the ready-made engines of v0.2.0 and of this release). The ready-made engine of this
release is a new file, `strata-poly-windows-x64-59a3ba3a4a47ac90.zip` (RTX 20 to RTX 50, CUDA 13.0).

- `--prompt-cache-message N` (step 11 of docs/OPTIMIZATION_LOG.md): the engine also keeps a checkpoint where the
  prompt's last message begins. The gateway's LODESTAR frame ends every prompt and the next prompt leaves it out; the
  Qwen3.6 model's recurrent layers could only go back to an older checkpoint, so every turn read 11,541 tokens again
  on that session, and now 2,640. Without LODESTAR the time is the same (5.0 s a turn). Off unless given; setup writes
  `--prompt-cache-message 2048` on NVIDIA.
- Without the option the engine takes every prompt up where v0.2.0's does and reads the same tokens.

## v0.2.0 - 2026-10-23

The fixes from two independent code audits of v0.1.1 (the server's routes for the gateway, the check of Python's
installer, the tests the CI runs), and the context's cache named apart from the model's Q4 / Q3. The engine is the
same as in v0.1.0 and v0.1.1: this release carries the same ready-made
`strata-poly-windows-x64-3ba1bf3a4bf413eb.zip`.

- The context's memory (the attention cache) is named apart from the model's Q4 / Q3: setup's menu says "up to 144K
  context with an 8-bit cache", the context question says what the cache is, and the README explains the two.
- The server's `/completion` and `/tokenize` (what the gateway sends) refuse a web page of another site without an
  API key, as `/v1/*` does: before, any site open in the browser could have the model write on the PC's card.
- An engine error in the middle of a streamed `/completion` reaches the gateway as an error event and `[DONE]`, no
  longer as a second HTTP response written into the stream; the API monitor shows `/completion`'s answer and speed.
- The web app's pages cannot be shown in another site's frame (`X-Frame-Options`, `frame-ancestors`).
- Where setup downloads python.org's Python 3.12 installer (no Python and no winget), it runs it only with the
  pinned SHA-256; START-HERE.bat checks the same.
- The CI runs the server's tests too (every `serve/test_*.py` against the mock engine), and Dependabot looks at the
  pinned packages once a month.

## v0.1.1 - 2026-10-22

Setup and the gateway, from the first installs on other PCs. The engine is the same as in v0.1.0: this release
carries the same ready-made `strata-poly-windows-x64-3ba1bf3a4bf413eb.zip`.

- The gateway, release `47f4cd8`: a read of a file the gateway spilled reaches the model whole. Before, an 8 KB file
  was replaced by a preview, the spill file the preview pointed to was replaced by the same preview, and the model
  read it again until the loop breaker stopped it, never having seen the file.
- Setup asks whether the NVIDIA card shows the desktop, with what it found as the answer (Windows: the screens
  Windows lists for each graphics; Linux: /sys/class/drm; else nvidia-smi). Where it does, the safe context is 10%
  below the longest that fits (128K instead of 144K on a 6 GB card); the VRAM in use is no longer taken off the card.
- Step 2's first choice is called the safe one.
- The gateway needs Python 3.12 or newer: where the PC has none, setup now installs Python 3.12 for the user's
  account on Windows (asked; winget, else python.org's installer, no administrator) and tells Linux the command,
  where it used to leave the gateway out with a warning.
- An NVIDIA driver older than 580 that still runs the CUDA 12 engine is told that setup compiles the engine because
  of it, and how to update the driver.
- The answer length: asked with the context where the models are chosen by hand (8K, 16K or 32K; the safe one is the
  preset's own, Qwen3.6 16K and Ornith 8K), or `--max-output N` / `MODEL=N`; at most a quarter of the context. Setup
  keeps it in the model's run config, and the gateway and OpenCode's `limit.output` take it from there.
- Setup's tests pass on Linux too (the CI's Ubuntu job): three upstream tests took Windows for granted.
- README: the gateway for OpenCode up front; a section on AMD cards (FastStrata's speedups are for NVIDIA RTX;
  with an AMD card, upstream PolyStrata).

## v0.1.0 - 2026-10-21

The first release: Qwen3.6-35B-A3B and Ornith 1.5 on one NVIDIA card and system RAM, four presets.

**Speed**, on the test laptop (RTX 3060 Laptop 6 GB, Ryzen 7 5800H, 64 GB DDR4), Qwen3.6-35B-A3B UD-Q4_K_M, against
the engine FastStrata started from (upstream PolyStrata's `strata-poly` with the 8-bit cache, 2026-10-17): writing
after a 2K prompt 56.4 -> 71.8 tok/s, after 37K 41.9 -> 66.9, after 139K 24.7 -> 48.8; a coding agent's session of 35
answers 62.4 -> 82.8; reading a 37K prompt 47.2 -> 36.4 s.

**The engine** (each opt-in, written into the config where the PC takes it):

- `--kv-q8`: the attention cache in 8 bits, so 144K fits a 6 GB card (72K in 16 bits).
- `--threads 8`: one CPU thread a core.
- `--attn-split`: an answer's attention in one pass on the tensor cores.
- `--graph-experts`: each layer of an answer as one CUDA graph.
- `--elastic-prefill 1024`: prompts read in calls of 2,048 tokens on VRAM the expert cache lends.
- `--suffix-drafts 256`: guesses from every conversation the engine has seen (SuffixDecoding).
- `--cpu-multi`: the CPU's K-quant experts read once for all the tokens of a window.
- `--kv-q4`, `--kv-q4-keys q4`: a 4-bit cache, only where `--kv-q8` does not fit the context.
- A conversation cache of 12 GiB in 8 slots.

**Setup:**

- A ready-made engine for Windows in this release (`strata-poly-windows-x64-3ba1bf3a4bf413eb.zip`, 155 MB:
  `strata-poly.exe` and the image encoder, RTX 20 to RTX 50, CUDA 13.0, built by `tools/make_poly_release.py` in about
  40 minutes on the test laptop): setup downloads it where the PC takes it (an NVIDIA card from RTX 20 on, driver 580 or
  newer, a CPU with AVX2), checks its SHA-256, and compiles the engine only elsewhere.
- One menu of the four presets (Qwen3.6 UD-Q4_K_M and UD-Q3_K_M, Ornith 1.5 APEX-I-QUALITY and APEX-I-COMPACT),
  judged from what was measured on the 6 GB laptop and a simulated 4 GB card; other cards get setup's estimate less
  10%, marked "estimated".
- The FastStrata Gateway for OpenCode, pinned to one commit and checked by its files' SHA-256; OpenCode found or
  installed, its config written with a `.bak`; a desktop shortcut **FastStrata**. LODESTAR is off at the start.
- A log of every run in `logs/`, with account and PC names and keys taken out, for a bug report.
- `UNINSTALL.bat` (`setup.py --uninstall`): the gateway's settings and the shortcut to the Recycle Bin, the provider
  `faststrata` out of OpenCode's config.
- Continuous tests: setup's tests on Windows and Linux on every push (`.github/workflows/setup-tests.yml`).

**Not in this release:** a ready-made engine (setup compiles it, about five minutes, once), shipped expert profiles.
Not measured: cards of 8 GB and more, a PC with 32 GB of RAM, Linux, AMD cards, a task benchmark.
