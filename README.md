# gguf_skill_bench

A benchmark suite for local GGUF models. It runs a fixed battery of **Go**,
**HTML**, **agent** (tool-calling / code-fixing), **needle-in-a-haystack**,
**structured-output** and **function-calling** tasks against a model served by
[`llama-server`](https://github.com/ggml-org/llama.cpp), then scores each task
with built-in graders and reports a skill score, a difficulty-weighted score,
generation speed (tok/s, TTFT) and `llama-bench` numbers.

The whole thing is a single dependency-free Python 3 script — no pip install
required.

> **Russian version:** [README_RU.md](./README_RU.md)

## What it does

For every `.gguf` file in the model directory it:

1. Starts `llama-server` for that model and waits for `/health`.
2. Picks a safe GPU-offload (`--ngl`) level — either with a quick
   `--fit-target` probe or by walking an ngl ladder.
3. Measures **speed**: native `/completion` timings (warmup + median over
   `--speed-reps`) and streaming TTFT.
4. Runs the **task battery** (Go, HTML, agent, struct, tools, needle) and
   grades each answer with a local grader — no API, no network.
5. Runs **`llama-bench`** for prompt/token throughput at configurable depths
   and thread counts, and samples peak VRAM.
6. Optionally checks **determinism** (two identical `temp=0` requests) and
   compares against a previous run to flag regressions.

Results are written after every model to `results.json`, `results.tsv` and
`results.md`, plus per-task transcripts in `transcripts/`.

## Requirements

- Python 3.8+ (standard library only).
- [`llama-server`](https://github.com/ggml-org/llama.cpp) and
  [`llama-bench`](https://github.com/ggml-org/llama.cpp) on `PATH`
  (or via `--server-bin` / `--bench-bin`).
- A directory of `.gguf` files — one file per model.
- **Go toolchain** (`go`, `gofmt`) to run the Go and agent tasks. Without it,
  those categories are skipped with a warning.
- `nvidia-smi` is optional — only used to sample VRAM and pick GPU layers.

## Quick start

```bash
# sanity check the graders and infrastructure (no model needed)
./gguf_skill_bench.py --self-test

# list the built-in tasks
./gguf_skill_bench.py --list-tasks

# full run against a model directory
./gguf_skill_bench.py ~/GGUF

# quick run, custom server args, labelled results
LLAMA_EXTRA_ARGS="-c 16384 -np 1 --reasoning off" \
./gguf_skill_bench.py ~/GGUF --quick --label "run A"

# only Go and agent tasks, capped at 10 agent steps
./gguf_skill_bench.py ~/GGUF --only go,agent --max-steps 8
```

## Task categories

| Category | What it tests | Graded by |
|---|---|---|
| `go` | Generate / fix Go code that compiles and passes hidden tests | local `go test -race` |
| `html` | Build semantic, accessible, well-formed HTML | DOM checks |
| `agent` | Multi-step tool use: read/edit files, run `go test`, fix bugs | sandbox + grader |
| `struct` | Return strictly schema-valid JSON (`response_format=json_schema`) | JSON-Schema validation |
| `tools` | Single-call function calling with correct tool + arguments | tool/arg matching |
| `needle` | Retrieve a fact from a long context | exact-match |

Categories are filtered with `--only` (comma list of names or task ids) and
`--only-difficulty` (`easy,medium,hard`).

## Metrics

- **Skill** — mean score across categories that produced a result.
- **SkillW** — difficulty-weighted score (weights `easy:medium:hard`, default
  `1:2:3`, via `--weights`).
- **compile_rate** — fraction of Go tasks that compiled.
- **Repeats** — `--repeats` runs at a non-zero `--temperature` give
  mean±std and an unbiased `pass@k`.
- **Determinism** — two identical `temp=0` requests; hashes must match.
- **Speed** — median tok/s (native `/completion`, fallback to streaming) and
  TTFT from streaming.
- **Regressions** — `--compare previous/results.tsv --regress-threshold 5`
  highlights pp/tg/tok/s drops deeper than the threshold.

## Reproducibility

Every run records a fingerprint and full environment (script version, server
argv, Go version, GPU/driver, timestamps, raw `llama-bench` rows) in
`results.json`. Use `--resume` to reuse completed models from a previous run
when the model file and settings match.

## Configuration

Every flag has an environment-variable override (see `--help`). Highlights:

| Flag | Default | Meaning |
|---|---|---|
| `--port` | `8080` | `llama-server` port |
| `--server-args` | `-c 16384 -np 1 --reasoning off` | extra `llama-server` args |
| `--bench-bin` | `llama-bench` | `llama-bench` binary |
| `--pp` / `--tg` | `512` / `128` | prompt / generation length for `llama-bench` |
| `--ngl-ladder` | `999 64 48 40 32 24 16 8 0` | GPU-layer ladder to try |
| `--bench-depths` | `0,4096,8192` | `llama-bench` context depths (`0` = shallow) |
| `--repeats` | `0` | extra seeded runs over greedy |
| `--weights` | `1,2,3` | easy:medium:hard weights for SkillW |
| `--limit` | `0` | cap on number of models (`0` = all) |
| `--shuffle` | off | shuffle models (seed 42) |

Run `./gguf_skill_bench.py --help` for the full, documented list.

## License

See [LICENSE](./LICENSE).
