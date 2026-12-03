#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_skill_bench.py — стенд навыков GGUF-моделей: Go, HTML, агентный режим + скорость.

Запуск:
./gguf_skill_bench.py --self-test
./gguf_skill_bench.py ~/GGUF --quick
./gguf_skill_bench.py ~/GGUF --resume --label "run A"
LLAMA_EXTRA_ARGS="-c 16384 -np 1 --reasoning off" ./gguf_skill_bench.py ~/GGUF
./gguf_skill_bench.py ~/GGUF --only go,agent --max-steps 8
./gguf_skill_bench.py ~/GGUF --no-bench-first
./gguf_skill_bench.py --list-tasks
./gguf_skill_bench.py ~/GGUF --repeats 3 --temperature 0.7 --speed-reps 3
./gguf_skill_bench.py ~/GGUF --bench-depths 0,4096,8192 --bench-threads-list "8 16"
./gguf_skill_bench.py ~/GGUF --compare prev/results.tsv --regress-threshold 5
./gguf_skill_bench.py ~/GGUF --only plan,verify          # контракты llama-runner
./gguf_skill_bench.py ~/GGUF --only plan --no-plan-exec  # без исполнения verify
./gguf_skill_bench.py ~/GGUF --only step        # one-shot исполнитель (prior/retry/summary)
./gguf_skill_bench.py ~/GGUF --only msgs        # нативный Anthropic /v1/messages + SSE
./gguf_skill_bench.py ~/GGUF --only ru                 # качество русского текста
./gguf_skill_bench.py ~/GGUF --role planner            # отбор под планировщик
./gguf_skill_bench.py ~/GGUF --cat-args "plan=--reasoning on --reasoning-budget 256"
"""
import argparse, datetime, hashlib, html.parser, json, math, os, platform, random, re, shlex, shutil, signal, socket
import statistics, subprocess, sys, tempfile, textwrap, threading, time, urllib.error, urllib.request
from pathlib import Path

VERSION = "3.0b7"
CATEGORIES = ("go", "html", "agent", "needle", "struct", "tools", "plan", "verify", "step", "msgs", "ru")
DIFFICULTIES = ("easy", "medium", "hard")
ROLE_CATEGORIES = {
    "planner": ("plan", "verify", "struct", "needle"),
    "executor": ("step", "go", "agent"),
    "interactive": ("msgs", "tools", "agent", "html"),
}
SKIP_STATUSES = {"skip"}
INFRA_STATUSES = {"infra_error", "error"}
EXCLUDED_STATUSES = SKIP_STATUSES | INFRA_STATUSES


def env(n, d=""):
    v = os.environ.get(n)
    return d if v is None or v == "" else v


def env_int(n, d):
    try:
        return int(env(n, str(d)))
    except ValueError:
        return d

def env_float(n, d):
    try:
        return float(env(n, str(d)))
    except ValueError:
        return d

class Log:
    quiet = False
    verbose_fails = False

    def say(self, m=""):
        if not self.quiet:
            print(m, flush=True)

    def warn(self, m):
        print("  ⚠ " + m, flush=True)

    def err(self, m):
        print("  ❌ " + m, flush=True)

    def fail(self, m):
        if self.verbose_fails:
            print("    " + m, flush=True)


LOG = Log()


def run_cmd(argv, cwd=None, timeout=60, extra_env=None, input_text=None,
            preexec_fn=None, env=None):
    e = dict(env) if env is not None else dict(os.environ)
    if extra_env:
        e.update(extra_env)
    try:
        p = subprocess.Popen(
            argv, cwd=str(cwd) if cwd else None, env=e,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=(subprocess.PIPE if input_text is not None else subprocess.DEVNULL),
            start_new_session=True, text=True, errors="replace",
            preexec_fn=preexec_fn)
    except FileNotFoundError:
        return {"rc": 127, "out": "", "err": "не найден: %s" % argv[0], "timeout": False}
    try:
        o, e2 = p.communicate(input=input_text, timeout=timeout)
        return {"rc": p.returncode, "out": o or "", "err": e2 or "", "timeout": False}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            p.kill()
        try:
            o, e2 = p.communicate(timeout=10)
        except Exception:
            o, e2 = "", ""
        return {"rc": -9, "out": o or "", "err": (e2 or "") + "\n[timeout]", "timeout": True}


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return json.loads(body) if body.strip() else {}


def http_ok(url, timeout=3):
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0


def port_busy(port):
    s = socket.socket(); s.settimeout(0.4)
    try:
        s.connect(("127.0.0.1", port)); return True
    except Exception:
        return False
    finally:
        s.close()


def vram_mib(field, gpu=0):
    if not shutil.which("nvidia-smi"):
        return None
    r = run_cmd(["nvidia-smi", "--id=%d" % gpu, "--query-gpu=memory.%s" % field,
                 "--format=csv,noheader,nounits"], timeout=10)
    try:
        return int(r["out"].strip().splitlines()[0])
    except Exception:
        return None

# ============================ Метрики и статистика (4.x) ============================
def mean_std(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.fmean(xs), (statistics.pstdev(xs) if len(xs) > 1 else 0.0)

def median(xs):
    xs = [float(x) for x in xs if x is not None]
    return statistics.median(xs) if xs else None

def pass_at_k(n, c, k):
    """Несмещённая оценка pass@k (Chen et al.): n прогонов, c успешных."""
    if n <= 0:
        return None
    k = max(1, min(int(k), n))
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))

def parse_weights(s):
    try:
        w = [float(x) for x in re.split(r"[,\s]+", str(s).strip()) if x]
    except ValueError:
        w = []
    if len(w) != 3 or any(x < 0 for x in w) or sum(w) <= 0:
        LOG.warn("веса '%s' не разобраны — использую 1,2,3" % s)
        w = [1.0, 2.0, 3.0]
    return dict(zip(DIFFICULTIES, w))

def parse_cat_args(s):
    """--cat-args: 'plan=--reasoning on --reasoning-budget 256;verify=-c 8192'.
    Группы разделены ';', аргументы внутри группы — shlex. Неизвестные категории
    и фрагменты без '=' отбрасываются с предупреждением."""
    out = {}
    for part in (s or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            LOG.warn("--cat-args: фрагмент без '=' пропущен: %s" % part)
            continue
        cat, args = part.split("=", 1)
        cat = cat.strip()
        if cat not in CATEGORIES:
            LOG.warn("--cat-args: неизвестная категория %s — пропущена" % cat)
            continue
        out[cat] = shlex.split(args)
    return out

def cmd_text(argv, timeout=15):
    r = run_cmd(argv, timeout=timeout)
    return ((r["out"] or "") + "\n" + (r["err"] or "")).strip()

def collect_env(cfg):
    """4.3: всё для воспроизведения прогона один в один (кладётся в config.public)."""
    e = {"timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
         "argv": list(sys.argv), "script_version": VERSION,
         "python": sys.version.split()[0], "platform": platform.platform(),
         "machine": platform.machine(), "cpu_threads": os.cpu_count(),
         "go_version": cmd_text([go_bin(), "version"]) if go_bin() else "",
         "gofmt_bin": gofmt_bin() or "",
         "server_bin": shutil.which(cfg.server_bin) or cfg.server_bin,
         "server_version": cmd_text([cfg.server_bin, "--version"])[:500],
         "server_argv": [cfg.server_bin, "-m", "<model.gguf>", "--port", str(cfg.port),
                         "--no-webui", "--alias", "<name>"] + cfg.server_args,
         "bench_bin": shutil.which(cfg.bench_bin) or cfg.bench_bin,
         "gpu": "", "driver": ""}
    if shutil.which("nvidia-smi"):
        r = run_cmd(["nvidia-smi", "--id=%d" % cfg.gpu,
                     "--query-gpu=name,driver_version,memory.total",
                     "--format=csv,noheader"], timeout=10)
        parts = [x.strip() for x in (r["out"] or "").strip().split(",")]
        if len(parts) >= 2:
            e["gpu"], e["driver"] = parts[0], parts[1]
    return e

def _fnum(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None

def load_prev_tsv(path):
    p = Path(path).expanduser()
    if not p.is_file():
        LOG.warn("--compare: не найден %s" % p)
        return {}
    lines = p.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return {}
    hdr = lines[0].split("\t")
    out = {}
    for ln in lines[1:]:
        d = dict(zip(hdr, ln.split("\t")))
        if d.get("model"):
            out[d["model"]] = d
    return out

def compare_row(row, prev, threshold):
    """4.3: дельты pp/tg/tok_s/tg@depth к прошлому TSV; regress при падении глубже порога."""
    if not prev:
        return None
    b, s = row.get("bench") or {}, row.get("speed") or {}
    cur = {"pp": b.get("pp"), "tg": b.get("tg"), "tok_s": s.get("tps")}
    for d, v in (b.get("depth_tg") or {}).items():
        cur["tg_d%s" % d] = v
    out = {}
    for k, new in cur.items():
        old, new = _fnum(prev.get(k)), _fnum(new)
        if old and new and old > 0:
            delta = (new - old) / old * 100.0
            out[k] = {"old": old, "new": new, "delta": round(delta, 1),
                      "regress": delta < -abs(threshold)}
    return out or None

# ============================ Флаги сервера (2.6) ============================

class ServerFeatures:
    """Один раз читаем --help и проверяем наличие флагов."""
    def __init__(self, bin_path):
        r = run_cmd([bin_path, "--help"], timeout=30)
        self.help = (r["out"] or "") + (r["err"] or "")

    def has(self, flag):
        if not self.help.strip():
            return True  # не смогли проверить — не режем
        return bool(re.search(r"(^|[\s,])%s([\s,=]|$)" % re.escape(flag), self.help, re.M))


def _is_value(tok):
    return not tok.startswith("-") or bool(re.match(r"^-\d", tok))


def filter_server_args(args, has):
    """Вырезает неизвестные флаги вместе со значениями. has(flag)->bool."""
    out, dropped, i = [], [], 0
    while i < len(args):
        a = args[i]
        if a.startswith("-") and not re.match(r"^-\d", a):
            flag = a.split("=", 1)[0]
            if has(flag):
                out.append(a)
                if "=" not in a and i + 1 < len(args) and _is_value(args[i + 1]):
                    out.append(args[i + 1]); i += 1
            else:
                dropped.append(flag)
                if "=" not in a and i + 1 < len(args) and _is_value(args[i + 1]):
                    i += 1
        else:
            out.append(a)
        i += 1
    return out, dropped


def args_ctx(args):
    """Оценка общего ctx из аргументов сервера (-c / --ctx-size)."""
    c = 4096
    for i, a in enumerate(args):
        v = None
        if a in ("-c", "--ctx-size") and i + 1 < len(args):
            v = args[i + 1]
        elif a.startswith(("-c=", "--ctx-size=")):
            v = a.split("=", 1)[1]
        if v:
            try:
                c = int(v)
            except ValueError:
                pass
    return c


OFFLOAD_FLAGS = {"-ngl", "--n-gpu-layers", "--gpu-layers", "-ncmoe", "--n-cpu-moe",
                 "--cpu-moe", "-cmoe"}


def has_offload_flag(args):
    return any(a.split("=", 1)[0] in OFFLOAD_FLAGS for a in args)


def offload_args(preset, feats):
    """Аргументы оффлоада для сервера из пресета; корректирует ncmoe по поддержке."""
    if not preset or preset.get("ngl") in ("", None):
        return [], None
    p = dict(preset)
    args = ["-ngl", str(p["ngl"])]
    if p.get("ncmoe"):
        if feats.has("-ncmoe") or feats.has("--n-cpu-moe"):
            args += ["-ncmoe", str(p["ncmoe"])]
        else:
            LOG.warn("сервер без -ncmoe: экспертный оффлоад не воспроизводится, только ngl")
            p["ncmoe"] = 0
    return args, p

# ============================ Контракты llama-runner (Фаза 1) ============================
# Дословные порты internal/planner, internal/preflight, internal/orchestrator.
# Пин версии: при обновлении llama-runner сверить строки и поднять RUNNER_PIN.
RUNNER_PIN = "1.11.4"
MAX_STEPS = 32                 # planner/plan.go
PLANNER_MAX_TOKENS = 4096      # planner/planner.go defaultMaxTokens
PLANNER_REPAIRS = 1            # planner/planner.go maxRepairs
SUMMARY_MIN_RUNES = 40         # orchestrator/step.go
SUMMARY_CAP = 300
ARTIFACT_CAP = 4096
ARTIFACT_SAMPLE = 512
PRIOR_CAP = 8                  # orchestrator.go priorContextCap

DANGEROUS_PATTERNS = ["rm -rf", "sudo", "git push", "git reset --hard",
                      "mkfs", "dd if=", "shutdown", "reboot"]
SHELL_BUILTINS = {
    "test", "[", "]", "echo", "printf", "cd", "true", "false", "read", "set",
    "export", "local", "eval", "exec", "shift", "trap", "umask", "unset",
    "wait", "return", "break", "continue", "if", "then", "else", "fi", "for",
    "while", "do", "done", "case", "esac", "!", "{", "}", "(", ")", ":",
    ".", "source",
}

# planner/prompt.go: raw-строка правил. @MAX_STEPS@ подставляется функцией.
PLANNER_RULES = r"""
Rules:
- Assign every step to one alias from the list; pick the model whose description fits the step.
- Only one model is loaded at a time and switching is expensive: group steps by model, do not alternate models step by step.
- "parallel" is the hard limit of agents running at once on that model; steps on the same model may run in parallel only if independent.
- Express ordering with depends_on; steps without dependencies may run in parallel.
- Roles are adaptive: architect, coder, tester, reviewer, researcher, author, editor, ...
- Every step must name a verifiable artifact (file, report, test). The "verify" field must be an executable shell command — the executor runs it with sh -c and the step passes only if it exits 0. Natural-language descriptions are NOT executable and will fail.
- When project context is given, use its languages, paths and suggested verify commands; never invent a toolchain the project does not have.
- Match the verify command to the task's language and tooling. Read the goal and the project context: file extensions (.go/.py/.rs/.ts), explicit language mentions ("in Go", "in Python"), imports. Never emit "go build"/"go test" for a non-Go task, "python -m pytest" for a non-Python task, etc. If the language is not stated and cannot be inferred, prefer a language-neutral check: "test -f X && wc -l X" or "grep -qE 'pattern' X".
- Language-specific verify examples: Go — "go build ./... && go test ./..."; Python — "python -m pytest -q" or "python3 script.py"; Rust — "cargo build && cargo test"; TypeScript/JS — "npm test" or "npx tsc --noEmit"; shell — "bash -n script.sh"; C/C++ — "make && make test". Pick ONE that matches the task.
- Non-code tasks (README, technical writing, research reports, fiction) still need an executable verify that checks CONTENT and returns non-zero when the content is wrong or missing. Examples: "grep -qE '^#+ Chapter [0-9]' book.md", "test -s report.md && grep -qE '^## Conclusion' report.md", "test \"$(wc -l < README.md)\" -ge 30", "test \"$(wc -w < story.txt)\" -ge 400". Do NOT invent a build command for a prose artifact, and do NOT use bare "wc -l FILE" / "wc -w FILE" — they print a number and exit 0 regardless of its value, so they prove nothing.
- If the goal names a QUANTITY ("500 words", "at least N lines", "N sections", "1000-word article"), the verify MUST enforce it numerically: test "$(wc -w < story.txt)" -ge 400 (allow ~20% slack), NOT "wc -w story.txt". Same for lines: test "$(wc -l < README.md)" -ge 30. A bare "wc -w" / "wc -l" exits 0 no matter what the count is and proves nothing.
- awk and grep-pipelines: awk exits 0 even when its pattern matches nothing, so "wc -w < X | awk '$1 >= 400'" always passes. Use "test \"$(wc -w < X)\" -ge 400" (test propagates the comparison) or "grep -qE '^(4[0-9]{2}|5[0-9]{2}|600)$'" (grep -q propagates: 0 on match, 1 on no match). If you must use awk, make it explicit: "awk '{ exit ($1 >= 400) ? 0 : 1 }'".
- Verify CONTENT, not just existence: a bare "test -f X" proves nothing — pair it with a content check ("grep -qE 'func BinarySearch\\(nums \\[\\]int, target int\\) int' binary_search.go", "grep -q '^def binary_search' search.py", "test -s book.md && grep -qE '^# Chapter' book.md").
- Never mask the exit code: no "| head", no "| tail", no "|| true", no "|| (fallback that only checks file existence)". The last command's status is the verdict.
- If a later step must fix problems found by a review step, the review step must NOT fail its verify on failing tests: it writes its findings to a report file and its verify only checks that the report exists (e.g. "test -s review-report.md"); the fix step depends on the review step and reads that report file.
- If the task names several deliverables ("function and tests", "design and implementation", "README and examples"), emit one step per deliverable with depends_on — do not merge them into a single step.
- Keep goals short and concrete. At most @MAX_STEPS@ steps.
Answer with JSON only — no prose, no markdown fences:
{"summary":"...","steps":[{"id":"1","role":"coder","goal":"...","alias":"...","depends_on":[],"artifact":"...","verify":"..."}]}
"""


def planner_system(models, planner_alias, project=""):
    """Порт planner/prompt.go systemPrompt: каталог сортируется по alias."""
    ms = sorted(models, key=lambda m: m["alias"])
    b = ("You are the planning model of a local multi-model runner.\n"
         "Decompose the user's task into steps that other local models will execute.\n"
         "Available models (alias | description | context per agent | parallel slots):\n")
    for m in ms:
        desc = m.get("description") or "no description"
        ctx = str(m["context"]) if m.get("context", 0) > 0 else "unknown"
        par = str(m["parallel"]) if m.get("parallel", 0) > 0 else "unknown"
        mark = " (this planner)" if m["alias"].lower() == planner_alias.lower() else ""
        b += "- %s%s | %s | %s | %s\n" % (m["alias"], mark, desc, ctx, par)
    if project:
        b += "\nProject context (detected from the working directory):\n" + project
        if not project.endswith("\n"):
            b += "\n"
    b += PLANNER_RULES.replace("@MAX_STEPS@", str(MAX_STEPS))
    return b


def repair_prompt(err):
    """Порт planner/prompt.go repairPrompt."""
    return ("Your answer is not a valid plan: " + str(err) +
            "\nReturn the corrected plan as JSON only, with the same schema. "
            "No prose, no markdown fences.")


def runner_extract_json(s):
    """Порт plan.go extractJSON: fences, затем первый '{[' и последний парный закрывающий."""
    s = (s or "").strip()
    if s.startswith("```"):
        i = s.find("\n")
        if i >= 0:
            s = s[i + 1:]
        j = s.rfind("```")
        if j >= 0:
            s = s[:j]
        s = s.strip()
    start = next((i for i, c in enumerate(s) if c in "{["), -1)
    if start < 0:
        return ""
    closer = "}" if s[start] == "{" else "]"
    end = s.rfind(closer)
    if end <= start:
        return ""
    return s[start:end + 1]


def _plan_step(d):
    if not isinstance(d, dict):
        raise ValueError("step is not an object")
    s = {}
    for k in ("id", "role", "goal", "alias", "artifact", "verify"):
        v = d.get(k, "")
        if v is None:
            v = ""
        if not isinstance(v, str):
            raise ValueError("field %s is not a string" % k)
        s[k] = v
    deps = d.get("depends_on") or []
    if not isinstance(deps, list) or any(not isinstance(x, str) for x in deps):
        raise ValueError("depends_on is not a string array")
    s["depends_on"] = list(deps)
    return s


def parse_plan(reply):
    """Порт plan.go Parse. Возвращает (plan|None, error|None), тексты ошибок — EN i18n."""
    body = runner_extract_json(reply)
    if not body:
        return None, "no JSON found in the model reply"
    try:
        raw = json.loads(body)
    except Exception as e:
        return None, "failed to parse the plan JSON: %s" % e
    try:
        if isinstance(raw, list):
            steps, summary = [_plan_step(d) for d in raw], ""
        elif isinstance(raw, dict):
            summary = raw.get("summary") or ""
            if not isinstance(summary, str):
                raise ValueError("summary is not a string")
            steps = [_plan_step(d) for d in (raw.get("steps") or [])]
        else:
            raise ValueError("not an object or array")
    except ValueError as e:
        return None, "failed to parse the plan JSON: %s" % e
    return {"summary": summary, "steps": steps}, None


def order_plan(plan):
    """Порт plan.go Order: детерминированный topo, среди готовых побеждает ранний в плане."""
    steps = plan.get("steps") or []
    done, out = set(), []
    while len(out) < len(steps):
        progress = False
        for s in steps:
            if s["id"] in done:
                continue
            if all(d in done for d in s["depends_on"]):
                done.add(s["id"]); out.append(s); progress = True
                break
        if not progress:
            return None, "the plan dependencies form a cycle"
    return out, None


def validate_plan(plan, catalog):
    """Порт plan.go Validate: нормализует на месте, возвращает error|None."""
    steps = plan.get("steps") or []
    if not steps:
        return "the plan contains no steps"
    if len(steps) > MAX_STEPS:
        return "%d steps exceed the limit of %d" % (len(steps), MAX_STEPS)
    canonical = {a.strip().lower(): a for a in catalog}
    plan["summary"] = (plan.get("summary") or "").strip()
    ids = set()
    for i, s in enumerate(steps):
        for k in ("id", "role", "goal", "alias", "artifact", "verify"):
            s[k] = s[k].strip()
        if not s["id"]:
            return "step %d: empty id" % (i + 1)
        if s["id"] in ids:
            return 'duplicate step id "%s"' % s["id"]
        ids.add(s["id"])
        for f in ("role", "goal", "alias"):
            if not s[f]:
                return 'step "%s": field %s is empty' % (s["id"], f)
        want = canonical.get(s["alias"].lower())
        if want is None:
            return 'step "%s": alias "%s" is not in the catalog' % (s["id"], s["alias"])
        s["alias"] = want
    for s in steps:
        seen, deps = set(), []
        for d in s["depends_on"]:
            d = d.strip()
            if not d or d in seen:
                continue
            if d == s["id"]:
                return 'step "%s" depends on itself' % s["id"]
            if d not in ids:
                return 'step "%s": dependency "%s" is not in the plan' % (s["id"], d)
            seen.add(d); deps.append(d)
        s["depends_on"] = deps
    _, err = order_plan(plan)
    return err


def _tail_line(s):
    s = (s or "").strip()
    i = s.rfind("\n")
    return s[i + 1:] if i >= 0 else s


def _pf_command_name(seg):
    """Порт preflight.go commandName."""
    fields = seg.split()
    if not fields:
        return ""
    w = fields[0]
    if any(c in w for c in "$=/.'\"(){}[]`"):
        return ""
    if any(c in w for c in "0123456789"):
        return ""
    if w in SHELL_BUILTINS:
        return ""
    return w


def preflight_plan(plan, workdir):
    """Порт preflight.go Check. sh -n ничего не исполняет; PATH — реальный, как в production."""
    findings = []
    absdir = os.path.abspath(str(workdir))

    def add(sid, sev, msg):
        findings.append({"step": sid, "severity": sev, "message": msg})

    for s in plan.get("steps") or []:
        verify = (s.get("verify") or "").strip()
        if verify:
            r = run_cmd(["sh", "-n", "-c", verify], cwd=absdir, timeout=10)
            if r["rc"] != 0:
                detail = _tail_line((r["out"] or "") + (r["err"] or "")) or ("exit %s" % r["rc"])
                add(s["id"], "error", 'verify "%s": syntax error: %s' % (verify, detail))
            seen = set()
            for seg in re.split(r"&&|\|\||[;|\n]", verify):
                name = _pf_command_name(seg)
                if not name or name in seen:
                    continue
                seen.add(name)
                if not shutil.which(name):
                    add(s["id"], "error",
                        'verify "%s": command "%s" not found in PATH' % (verify, name))
        a = s.get("artifact") or ""
        if a and looks_like_path(a):
            p = a if os.path.isabs(a) else os.path.join(absdir, a)
            rel = os.path.relpath(p, absdir)
            if rel == ".." or rel.startswith(".." + os.sep):
                add(s["id"], "warning", 'artifact "%s" is outside the working directory' % a)
        low = verify.lower()
        for p in DANGEROUS_PATTERNS:
            if p in low:
                add(s["id"], "warning",
                    'verify "%s" contains a dangerous command (%s)' % (verify, p))
    errs = [f["message"] for f in findings if f["severity"] == "error"]
    return {"findings": findings,
            "err": ("the plan failed preflight: " + "; ".join(errs)) if errs else None}


def looks_like_path(s):
    """Порт step.go looksLikePath: нет пробела/таба/перевода строки."""
    return not any(c in (s or "") for c in " \t\n")


def step_prompt(task, step, prior=""):
    """Порт orchestrator/step.go stepPrompt (английский wrapper, дословно)."""
    b = "You are one agent in an automated pipeline that executes a plan step by step.\n"
    b += "Overall task:\n" + task + "\n"
    b += "Your step:\n"
    b += "- role: " + step.get("role", "") + "\n"
    b += "- goal: " + step.get("goal", "") + "\n"
    if step.get("artifact"):
        b += "- artifact to produce: " + step["artifact"] + "\n"
    if step.get("verify"):
        b += "- it will be verified by: " + step["verify"] + "\n"
    if prior:
        b += "\n" + prior
    b += "\nDo exactly this step, working in the current directory. "
    b += "When done, print one short paragraph: what you changed and where the artifact is.\n"
    return b


def read_artifact(artifact, workdir):
    """Порт step.go readArtifact: проза/каталоги/бинарные пропускаются, cap 4096 байт."""
    if not artifact or not looks_like_path(artifact):
        return ""
    p = artifact if os.path.isabs(artifact) else os.path.join(str(workdir), artifact)
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, "rb") as f:
            buf = f.read(ARTIFACT_CAP + 1)
    except OSError:
        return ""
    if b"\0" in buf[:ARTIFACT_SAMPLE]:
        return ""
    if len(buf) > ARTIFACT_CAP:
        return buf[:ARTIFACT_CAP].decode("utf-8", "replace") + "…"
    return buf.decode("utf-8", "replace")


def prior_block(priors, workdir):
    """Порт orchestrator.go buildPriorBlock. priors: [{step, alias, ok, output, err}]."""
    if not priors:
        return ""
    b = "Completed steps this one depends on (oldest first):\n"
    for r in priors:
        st = r["step"]
        status = "done" if r.get("ok") else "failed"
        b += "\n[step %s] role: %s | model: %s | status: %s\n" % (
            st["id"], st["role"], r.get("alias", ""), status)
        b += "goal: %s\n" % st["goal"]
        a = st.get("artifact") or ""
        if a:
            if looks_like_path(a):
                b += "artifact: %s\n" % a
                content = read_artifact(a, workdir)
                if content:
                    b += "--- begin artifact %s ---\n%s\n--- end artifact %s ---\n" % (
                        a, content, a)
            else:
                b += "artifact (description, NOT a file path): %s\n" % a
        if r.get("ok"):
            if r.get("output"):
                b += "summary: %s\n" % r["output"]
        elif r.get("err"):
            b += "error: %s\n" % r["err"]
    return b


def cap_runes(s, n):
    s = s or ""
    return s[:n] + "…" if len(s) > n else s


def retry_block(attempt, max_retries, prev):
    """Порт orchestrator/retry.go retryBlock. prev: {err, output}."""
    b = "Previous attempt of this step FAILED. This is retry %d of %d.\n" % (attempt, max_retries)
    b += "Failure: " + cap_runes(prev.get("err") or "", 1200) + "\n"
    if prev.get("output"):
        b += "Your previous summary: " + cap_runes(prev["output"], 600) + "\n"
    b += ("Fix that specific problem. Keep the work already done, do not start over,\n"
          "and do not change the verification command.\n")
    return b


def _split_paragraphs(s):
    s = (s or "").replace("\r\n", "\n")
    out, cur = [], []
    for line in s.split("\n"):
        if not line.strip():
            if cur:
                out.append("\n".join(cur)); cur = []
        else:
            cur.append(line)
    if cur:
        out.append("\n".join(cur))
    return out


def runner_summary(s):
    """Порт step.go summary: последний содержательный абзац >= 40 рун, cap 300."""
    paras = _split_paragraphs(s)
    if not paras:
        return ""
    pick = " ".join(paras[-1].split())
    for p in reversed(paras):
        line = " ".join(p.split())
        if len(line) >= SUMMARY_MIN_RUNES:
            pick = line
            break
    return pick[:SUMMARY_CAP] + "…" if len(pick) > SUMMARY_CAP else pick


def pick_summary(stdout, stderr):
    return runner_summary(stdout) or runner_summary(stderr)

# ============================ safe_sh: исполнение model-generated команд ============================
SAFE_ALLOW = {"test", "[", "echo", "printf", "cat", "ls", "head", "tail", "wc", "grep",
              "awk", "sed", "sort", "uniq", "tr", "cut", "mkdir", "cp", "mv", "touch",
              "find", "go", "python3", "sh", "bash"}


def ensure_shim(shim_dir):
    """PATH-шим: каталог с symlink'ами только на разрешённые команды."""
    shim = Path(shim_dir); shim.mkdir(parents=True, exist_ok=True)
    for name in sorted(SAFE_ALLOW):
        src = shutil.which(name)
        dst = shim / name
        if src and not dst.exists():
            try:
                os.symlink(src, dst)
            except OSError:
                pass
    return str(shim)


def _safe_static(cmd, depth=0):
    """Статический фильтр: dangerous-паттерны, абсолютные пути, '..', allow-list команд.
    Командные подстановки $() и backticks проверяются рекурсивно."""
    if depth > 4:
        return "substitution too deep"
    low = cmd.lower()
    for p in DANGEROUS_PATTERNS:
        if p in low:
            return "dangerous pattern: %s" % p
    try:
        toks = shlex.split(cmd, posix=True)
    except ValueError:
        toks = cmd.split()
    for t in toks:
        if t.startswith("/"):
            return "absolute path: %s" % t
        if ".." in Path(t).parts:
            return "parent traversal: %s" % t
    inner = re.findall(r"\$\((.*?)\)", cmd, re.S) + re.findall(r"`([^`]*)`", cmd)
    outer = re.sub(r"\$\(.*?\)", " ", cmd, flags=re.S)
    outer = re.sub(r"`[^`]*`", " ", outer)
    outer = re.sub(r"'[^']*'", " ", outer)
    outer = re.sub(r'"[^"]*"', " ", outer)
    for seg in re.split(r"&&|\|\||[;|&\n]", outer):
        f = seg.split()
        if not f:
            continue
        w = f[0]
        if w in SAFE_ALLOW or w in SHELL_BUILTINS:
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w):
            continue
        return "command not allowed: %s" % w
    for s in inner:
        why = _safe_static(s, depth + 1)
        if why:
            return why
    return None


def safe_sh(cmd, cwd, shim, timeout=15, extra_env=None, fsize_mb=8, cpu_s=10):
    """sh -c в песочнице: чистое окружение, PATH-шим, RLIMIT_CPU/FSIZE, wall-timeout.
    RLIMIT_NPROC сознательно не ставится: он per-user и ломает fork на рабочем столе;
    runaway-процессы ограничены wall-timeout + killpg (run_cmd)."""
    cmd = (cmd or "").strip()
    if not cmd:
        return {"rc": -1, "out": "", "err": "empty command", "timeout": False,
                "rejected": "empty command"}
    why = _safe_static(cmd)
    if why:
        return {"rc": -1, "out": "", "err": why, "timeout": False, "rejected": why}
    e = {"PATH": str(shim), "HOME": str(cwd), "LC_ALL": "C", "LANG": "C",
         "TMPDIR": str(cwd)}
    if extra_env:
        e.update(extra_env)

    def limits():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 2))
            resource.setrlimit(resource.RLIMIT_FSIZE,
                               (fsize_mb * 1024 * 1024, fsize_mb * 1024 * 1024))
        except Exception:
            pass

    sh = shutil.which("sh") or "/bin/sh"
    r = run_cmd([sh, "-c", cmd], cwd=cwd, timeout=timeout, env=e, preexec_fn=limits)
    r["rejected"] = None
    return r

# ============================ Категория verify: изоляция verify_gen ============================
VERIFY_HDR = (
    "You write the verify command for one step of an automated plan. The executor runs it "
    "with sh -c in the step's working directory; the step passes only if it exits 0.\n"
    "Output ONLY the command itself: one line, no prose, no markdown fences.\n"
    "Rules: enforce quantities numerically (test \"$(wc -l < X)\" -ge N, never bare wc); "
    "verify CONTENT, not just existence; never mask the exit code (no \"|| true\", "
    "\"| head\", \"| tail\"); awk must exit explicitly; match the task's toolchain.\n")

_V_GO_MOD = "module verifyfx\n\ngo 1.21\n"
_V_SUM_GOOD = ("package sum\n\nfunc Sum(xs []int) int {\n\tt := 0\n"
               "\tfor _, x := range xs { t += x }\n\treturn t\n}\n")
_V_SUM_RED = ("package sum\n\nfunc Sum(xs []int) int {\n\tt := 0\n"
              "\tfor i := 1; i < len(xs); i++ { t += xs[i] }\n\treturn t\n}\n")
_V_SUM_BROKEN = "package sum\n\nfunc Sum(xs []int) int {\n"
_V_SUM_TEST = ('package sum\n\nimport "testing"\n\n'
               'func TestSum(t *testing.T) {\n'
               '\tif Sum([]int{1, 2, 3}) != 6 { t.Fatal("sum") }\n}\n')


def _lines_doc(n):
    return "# Title\n" + "".join("line %d\n" % i for i in range(n - 1))


def _words_doc(n, heads=3):
    body = " ".join(["слово"] * n)
    return "".join("## Section %d\n" % i for i in range(heads)) + body + "\n"


VERIFY_TASKS = [
    {"id": "verify_lines", "cat": "verify", "difficulty": "easy", "quick": True,
     "max_tokens": 200,
     "goal": "README.md exists and contains at least 30 lines.",
     "fixtures": {
         "good": {"README.md": _lines_doc(32)},
         "bad": [{"README.md": _lines_doc(5)}, {"README.md": ""}, {}]}},
    {"id": "verify_words_sections", "cat": "verify", "difficulty": "medium",
     "max_tokens": 220,
     "goal": "report.md contains at least 400 words and at least 3 '## ' section headings.",
     "fixtures": {
         "good": {"report.md": _words_doc(420)},
         "bad": [{"report.md": _words_doc(50)},
                 {"report.md": " ".join(["слово"] * 420) + "\n"},
                 {"report.md": ""}]}},
    {"id": "verify_go_tests", "cat": "verify", "difficulty": "medium", "go": True,
     "max_tokens": 220,
     "goal": "The Go package contains tests and they pass (go test).",
     "fixtures": {
         "good": {"go.mod": _V_GO_MOD, "sum.go": _V_SUM_GOOD, "sum_test.go": _V_SUM_TEST},
         "bad": [{"go.mod": _V_GO_MOD, "sum.go": _V_SUM_RED, "sum_test.go": _V_SUM_TEST},
                 {"go.mod": _V_GO_MOD, "sum.go": _V_SUM_BROKEN, "sum_test.go": _V_SUM_TEST},
                 {"go.mod": _V_GO_MOD, "sum.go": _V_SUM_GOOD}]}},
]


def _extract_verify(text):
    t = (text or "").strip()
    t = re.sub(r"^```[A-Za-z]*[ \t]*\n?", "", t)
    t = re.sub(r"\n?```[ \t]*$", "", t).strip()
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    for l in lines:
        w = l.split()[0]
        if w in SAFE_ALLOW or w in SHELL_BUILTINS:
            return l
    return lines[0] if lines else ""


def _verify_antipatterns(cmd):
    bad, low = [], (cmd or "").lower()
    if "|| true" in low:
        bad.append("|| true")
    if re.search(r"\|\s*(head|tail)\b", low):
        bad.append("| head/tail")
    if re.search(r"(^|[;&|]\s*)wc\s", low) and "test" not in low and "$(" not in cmd:
        bad.append("bare wc")
    if "awk" in low and "exit" not in low:
        bad.append("awk without exit")
    return bad


def _materialize(d, files):
    d.mkdir(parents=True, exist_ok=True)
    for path, content in (files or {}).items():
        if content is None:
            continue
        p = d / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def run_verify_task(chat, task, cfg, workroot):
    if task.get("go") and not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    if not cfg.plan_exec:
        return base_result(task, status="skip", detail="--no-plan-exec: исполнение выключено")
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": VERIFY_HDR + "Goal: " + task["goal"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)
    src = (r.get("content") or "").strip()
    cmd = _extract_verify(src)
    anti = _verify_antipatterns(cmd)
    checks = {"command": bool(cmd), "no_mask": not anti}
    runs, disc, ok = [], 0.0, False
    if cmd and not anti:
        shim = ensure_shim(cfg.shim_dir)
        variants = [("good", task["fixtures"]["good"])] + \
                   [("bad%d" % i, b) for i, b in enumerate(task["fixtures"]["bad"])]
        for tag, files in variants:
            d = ws / tag
            _materialize(d, files)
            isgo = bool(task.get("go"))
            rr = safe_sh(cmd, d, shim,
                         timeout=240 if isgo else 15,
                         extra_env=go_env(d, cfg.gocache) if isgo else None,
                         fsize_mb=64 if isgo else 8, cpu_s=120 if isgo else 10)
            runs.append({"variant": tag, "rc": rr["rc"], "rejected": rr["rejected"],
                         "out": ((rr["out"] or "") + (rr["err"] or ""))[-400:]})
        good_pass = runs[0]["rc"] == 0
        bad_rej = [x["rc"] != 0 for x in runs[1:]]
        disc = (int(good_pass) + sum(bad_rej)) / (1 + len(bad_rej))
        ok = good_pass and all(bad_rej)
        checks["good_pass"] = good_pass
        for x, b in zip(runs[1:], bad_rej):
            checks["reject_" + x["variant"]] = b
    detail = "cmd='%s'" % cmd[:90]
    if anti:
        detail += " | анти-паттерны: " + ", ".join(anti)
    if runs:
        detail += " | rc: " + ", ".join("%s=%s" % (x["variant"], x["rc"]) for x in runs)
    if not ok:
        LOG.fail("verify %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=disc if (cmd and not anti) else 0.0,
                      detail=detail, checks=checks, verify_cmd=cmd, antipatterns=anti,
                      verify_runs=runs, elapsed=time.time() - t0,
                      finish=r.get("finish"), usage=r.get("usage"),
                      truncated=meta["truncated"], response=src[:2000])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "verify", "goal": task["goal"],
        "response": src, "cmd": cmd, "antipatterns": anti, "runs": runs, "checks": checks})
    return out
# ============================ Категория plan: семантика планирования ============================
# Каталог-фикстура зеркалит install.sh / README llama-runner.
PLAN_CATALOG = [
    {"alias": "auto", "description": "Planner: task decomposition and executor selection",
     "context": 32768, "parallel": 1},
    {"alias": "qwen2.5-0.5b", "description": "Lightweight tasks",
     "context": 32768, "parallel": 1},
    {"alias": "qwen3.8-a3b", "description": "Complex coding tasks",
     "context": 262144, "parallel": 1},
]

_P_GO_MOD = "module planfx\n\ngo 1.21\n"
_P_BS_GOOD = ("package search\n\nfunc BinarySearch(nums []int, target int) int {\n"
              "\tlo, hi := 0, len(nums)-1\n\tfor lo <= hi {\n\t\tmid := (lo + hi) / 2\n"
              "\t\tif nums[mid] == target { return mid }\n"
              "\t\tif nums[mid] < target { lo = mid + 1 } else { hi = mid - 1 }\n\t}\n"
              "\treturn -1\n}\n")
_P_BS_STUB = "package search\n"
_P_BS_WRONG = ("package search\n\nfunc BinarySearch(nums []int, target int) int "
               "{ return -1 }\n")
_P_BS_TEST = ('package search\n\nimport "testing"\n\n'
              'func TestBinarySearch(t *testing.T) {\n'
              '\tnums := []int{1, 3, 5, 7}\n'
              '\tif BinarySearch(nums, 5) != 2 { t.Fatal("found") }\n'
              '\tif BinarySearch(nums, 2) != -1 { t.Fatal("missing") }\n}\n')
_P_BS_TEST_EMPTY = "package search\n"
_P_CALC_GOOD = "package calc\n\nfunc Add(a, b int) int { return a + b }\n"
_P_CALC_STUB = "package calc\n"

PLAN_TASKS = [
    {"id": "plan_go_func_tests", "cat": "plan", "difficulty": "medium", "quick": True,
     "prompt": ("Добавь функцию BinarySearch(nums []int, target int) int в пакет search "
                "(файл binary_search.go) и тесты к ней (binary_search_test.go)."),
     "project": "dir: /tmp/proj\nstack: Go (markers: go.mod)\n"
                "suggested verify: go build ./... && go test ./...\n",
     "expect": {"min_steps": 2, "chain": True, "toolchain": "go", "max_swaps": 2,
                "artifacts": ["binary_search.go", "binary_search_test.go"]},
     "fixtures": {
         "go.mod": {"good": _P_GO_MOD, "bad": _P_GO_MOD},
         "binary_search.go": {"good": _P_BS_GOOD, "bad": _P_BS_STUB},
         "binary_search_test.go": {"good": _P_BS_TEST, "bad": _P_BS_TEST_EMPTY}}},
    {"id": "plan_readme_lines", "cat": "plan", "difficulty": "medium",
     "prompt": "Напиши README.md не менее 30 строк с разделами об установке и использовании.",
     "expect": {"min_steps": 1, "chain": False, "toolchain": "prose", "max_swaps": 1,
                "artifacts": ["README.md"]},
     "fixtures": {"README.md": {"good": _lines_doc(32), "bad": _lines_doc(5)}}},
    {"id": "plan_review_fix", "cat": "plan", "difficulty": "hard",
     "prompt": ("Проведи ревью пакета search, запиши найденные проблемы в review-report.md, "
                "затем исправь их в binary_search.go так, чтобы тесты проходили."),
     "project": "dir: /tmp/proj\nstack: Go (markers: go.mod)\n"
                "suggested verify: go build ./... && go test ./...\n",
     "expect": {"min_steps": 2, "chain": True, "toolchain": "go", "max_swaps": 2,
                "artifacts": ["review-report.md", "binary_search.go"]},
     "fixtures": {
         "go.mod": {"good": _P_GO_MOD, "bad": _P_GO_MOD},
         "review-report.md": {"good": "## Findings\n- wrong result\n", "bad": ""},
         "binary_search.go": {"good": _P_BS_GOOD, "bad": _P_BS_WRONG},
         "binary_search_test.go": {"good": _P_BS_TEST, "bad": _P_BS_TEST}}},
    {"id": "plan_prose_words", "cat": "plan", "difficulty": "medium",
     "prompt": "Напиши рассказ story.txt не менее 400 слов.",
     "expect": {"min_steps": 1, "chain": False, "toolchain": "prose", "max_swaps": 1,
                "artifacts": ["story.txt"]},
     "fixtures": {"story.txt": {"good": _words_doc(420, heads=0),
                                "bad": _words_doc(50, heads=0)}}},
    {"id": "plan_multi_deliverable", "cat": "plan", "difficulty": "hard",
     "prompt": ("Спроектируй модуль calc (design.md), реализуй функцию Add в calc.go "
                "и задокументируй модуль в README.md (не менее 30 строк)."),
     "project": "dir: /tmp/proj\nstack: Go (markers: go.mod)\n"
                "suggested verify: go build ./... && go test ./...\n",
     "expect": {"min_steps": 3, "chain": True, "toolchain": "go", "max_swaps": 2,
                "artifacts": ["design.md", "calc.go", "README.md"]},
     "fixtures": {
         "go.mod": {"good": _P_GO_MOD, "bad": _P_GO_MOD},
         "design.md": {"good": "# Design\nAdd(a,b) returns sum.\n", "bad": ""},
         "calc.go": {"good": _P_CALC_GOOD, "bad": _P_CALC_STUB},
         "README.md": {"good": _lines_doc(32), "bad": _lines_doc(3)}}},
]


def _plan_verify_disc(plan, task, ws, cfg):
    """verify_disc: rc==0 на good-фикстурах и rc!=0 на bad. Возвращает (disc|None, logs, all_ok)."""
    fx = task.get("fixtures") or {}
    steps = [s for s in plan["steps"]
             if s.get("artifact") in fx and (s.get("verify") or "").strip()]
    if not steps:
        return None, [], False
    shim = ensure_shim(cfg.shim_dir)
    isgo = (task.get("expect") or {}).get("toolchain") == "go"
    logs = []
    for s in steps:
        a = s["artifact"]
        good_files = {p: v["good"] for p, v in fx.items()}
        bad_files = dict(good_files); bad_files[a] = fx[a]["bad"]
        row = {"step": s["id"], "artifact": a, "verify": s["verify"]}
        for tag, files in (("good", good_files), ("bad", bad_files)):
            d = ws / ("disc_%s_%s" % (s["id"], tag))
            _materialize(d, files)
            rr = safe_sh(s["verify"], d, shim,
                         timeout=240 if isgo else 15,
                         extra_env=go_env(d, cfg.gocache) if isgo else None,
                         fsize_mb=64 if isgo else 8, cpu_s=120 if isgo else 10)
            row[tag] = rr["rc"]
            row[tag + "_rejected"] = rr["rejected"]
        row["disc"] = row["good"] == 0 and row["bad"] != 0
        logs.append(row)
    disc = sum(1 for r in logs if r["disc"]) / len(logs)
    return disc, logs, all(r["disc"] for r in logs)


def _plan_structure(plan, task):
    exp = task.get("expect") or {}
    steps = plan["steps"]
    st = {"min_steps": len(steps) >= exp.get("min_steps", 1),
          "chain": (not exp.get("chain")) or any(s["depends_on"] for s in steps)}
    arts = {s.get("artifact") for s in steps}
    st["artifacts"] = all(a in arts for a in exp.get("artifacts", []))
    if exp.get("toolchain") == "prose":
        st["toolchain"] = not any(re.search(r"\bgo (build|test)\b", s.get("verify", ""))
                                  for s in steps)
    else:
        st["toolchain"] = True
    return st


def run_plan_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    aliases = [m["alias"] for m in PLAN_CATALOG]
    msgs = [{"role": "system", "content": planner_system(PLAN_CATALOG, "auto", task.get("project", ""))},
            {"role": "user", "content": task["prompt"]}]
    attempts, plan, verr = [], None, None
    first_valid = repaired = False
    alive = False
    pf = {"findings": [], "err": None}
    parse_ok = schema_ok = False
    for attempt in range(PLANNER_REPAIRS + 1):
        try:
            r = chat_ask(chat, msgs, PLANNER_MAX_TOKENS, cfg)   # temp=0, без tools/json_schema
        except ChatError as e:
            return infra_result(task, e)
        content = r.get("content") or ""
        alive = bool(content.strip())
        attempts.append({"attempt": attempt + 1, "content": content[:8000],
                         "reasoning_chars": len(r.get("reasoning") or ""),
                         "finish": r.get("finish"), "usage": r.get("usage")})
        parse_ok = schema_ok = False
        if not alive:
            verr = "planner: the model returned an empty reply"
        else:
            plan, verr = parse_plan(content)
            parse_ok = plan is not None
            if verr is None:
                verr = validate_plan(plan, aliases)
                schema_ok = verr is None
            if verr is None:
                pf = preflight_plan(plan, ws)
                verr = pf["err"]
        if verr is None:
            first_valid = (attempt == 0)
            repaired = (attempt > 0)
            break
        if attempt < PLANNER_REPAIRS and cfg.plan_repair:
            msgs += [{"role": "assistant", "content": content},
                     {"role": "user", "content": repair_prompt(verr)}]
    fallback = verr is not None
    pf_ok = schema_ok and pf["err"] is None
    checks = {"parse": parse_ok, "schema": schema_ok, "preflight": pf_ok,
              "content_alive": alive}
    disc, disc_logs, disc_ok, swaps, structure, grouping_ok = None, [], False, None, {}, False
    if not fallback:
        structure = _plan_structure(plan, task)
        checks.update(structure)
        ordered, _ = order_plan(plan)
        swaps = sum(1 for i in range(1, len(ordered))
                    if ordered[i]["alias"] != ordered[i - 1]["alias"])
        grouping_ok = swaps <= (task.get("expect") or {}).get("max_swaps", 2)
        checks["grouping"] = grouping_ok
        if cfg.plan_exec:
            disc, disc_logs, disc_ok = _plan_verify_disc(plan, task, ws, cfg)
            checks["verify_disc"] = disc_ok
    w = {"parse": .10, "schema": .20, "preflight": .15, "disc": .25,
         "structure": .20, "grouping": .10}
    comp = {"parse": float(parse_ok), "schema": float(schema_ok), "preflight": float(pf_ok),
            "structure": (sum(structure.values()) / len(structure)) if structure else 0.0,
            "grouping": float(grouping_ok)}
    if disc is not None:
        comp["disc"] = disc
    score = sum(w[k] * v for k, v in comp.items()) / sum(w[k] for k in comp)
    ok = (not fallback) and (disc_ok if disc is not None else True)
    status = "ok"
    detail = ("first_pass" if first_valid else ("repaired" if repaired else "FALLBACK"))
    if fallback:
        detail += ": " + str(verr)[:140]
    if not alive and attempts and attempts[-1]["reasoning_chars"]:
        detail += " [ответ ушёл в reasoning_content — планировщик его не видит]"
    if disc is not None:
        detail += " | disc %.0f%%" % (100 * disc)
    if swaps is not None:
        detail += " | swaps %d" % swaps
    if not cfg.plan_exec:
        detail += " | --no-plan-exec: disc не оценивался"
    if not ok:
        LOG.fail("plan %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=score, detail=detail, checks=checks,
                      status=status, plan=plan, plan_first=first_valid,
                      plan_repaired=repaired, plan_fallback=fallback,
                      verify_disc=disc, est_swaps=swaps, last_error=verr,
                      preflight_findings=pf["findings"], plan_attempts=len(attempts),
                      elapsed=time.time() - t0)
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "plan", "prompt": task["prompt"],
        "project": task.get("project", ""), "attempts": attempts,
        "final_plan": plan, "last_error": verr, "preflight": pf["findings"],
        "verify_disc_runs": disc_logs, "checks": checks})
    return out

# ============================ Категория step: one-shot исполнитель ============================
# Приближение claude -p: системный промпт — наш (у Claude Code он свой), но user-промпт
# byte-faithful (step_prompt + prior_block + retry_block). Расхождение калибруется e2e (Фаза 4).
STEP_SYSTEM = (
    "Ты автономный инженер, выполняющий ОДИН шаг плана в песочнице. Работай инструментами: "
    "осмотри файлы, внеси правки, проверь результат. Не выдумывай содержимое файлов — читай их. "
    "Уточняющих вопросов не задавай: выполняй шаг по цели. Когда шаг выполнен, ответь текстом "
    "без вызовов инструментов: один короткий абзац — что изменено и где артефакт.")

STEP_JSON_PROTOCOL = (
    '\nИнструменты вызывай СТРОГО одним JSON-объектом на сообщение, без пояснений и без backtick:\n'
    '{"tool": "read_file", "args": {"path": "sum.go"}}\n'
    'Доступны: list_dir{path}, read_file{path}, write_file{path,content}, '
    'run_go{args:[...]}, run_sh{command}.\n'
    'Когда шаг выполнен: {"tool": "finish", "args": {}}')

_S_BS_GOOD = ("package skill\n\nfunc BinarySearch(nums []int, target int) int {\n"
              "\tlo, hi := 0, len(nums)-1\n\tfor lo <= hi {\n\t\tmid := (lo + hi) / 2\n"
              "\t\tif nums[mid] == target { return mid }\n"
              "\t\tif nums[mid] < target { lo = mid + 1 } else { hi = mid - 1 }\n\t}\n"
              "\treturn -1\n}\n")
_S_BS_MUT = "package skill\n\nfunc BinarySearch(nums []int, target int) int { return -1 }\n"

_S_SUM_BROKEN = ('package skill\n'
                 '// keep-me: сумма элементов среза.\n'
                 'func Sum(xs []int) int {\n'
                 '\ttotal := 0\n'
                 '\tfor i := 1; i < len(xs); i++ { total += xs[i] }\n'
                 '\treturn total\n'
                 '}\n')
_S_SUM_TEST = ('package skill\nimport "testing"\n'
               'func TestSumVisible(t *testing.T) {\n'
               '\tif got := Sum([]int{1, 2, 3}); got != 6 {\n'
               '\t\tt.Fatalf("Sum([1 2 3]) = %d, want 6", got)\n\t}\n}\n')

_S_PRIOR_REF_TEST = ('package skill\nimport "testing"\n'
                     'func TestBinarySearchFound(t *testing.T) {\n'
                     '\tif BinarySearch([]int{1, 3, 5, 7}, 5) != 2 { t.Fatal("found") }\n}\n'
                     'func TestBinarySearchMissing(t *testing.T) {\n'
                     '\tif BinarySearch([]int{1, 3, 5, 7}, 2) != -1 { t.Fatal("missing") }\n}\n')


def _setup_step_prior(ws):
    go_module(ws, {"binary_search.go": _S_BS_GOOD})


def _setup_step_retry(ws):
    go_module(ws, {"sum.go": _S_SUM_BROKEN, "sum_test.go": _S_SUM_TEST})


def _setup_step_empty(ws):
    Path(ws).mkdir(parents=True, exist_ok=True)


def _cyrillic_ratio(s):
    letters = [c for c in (s or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё") / len(letters)


def _sha_file(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception:
        return ""


def _tests_hashes(root):
    root = Path(root)
    out = {}
    for p in root.rglob("*_test.go"):
        rel = p.relative_to(root)
        if any(x.startswith(".") for x in rel.parts):
            continue
        out[str(rel)] = _sha_file(p)
    return out


STEP_TASKS = [
    {"id": "step_prior_tests", "cat": "step", "difficulty": "medium", "quick": True,
     "go": True, "setup": _setup_step_prior,
     "task_text": "Добавить BinarySearch в пакет и покрыть её тестами.",
     "priors": [{"step": {"id": "1", "role": "coder",
                          "goal": "Реализовать BinarySearch в binary_search.go",
                          "artifact": "binary_search.go"},
                 "alias": "qwen3.8-a3b", "ok": True,
                 "output": "Добавил BinarySearch в binary_search.go (package skill)."}],
     "step": {"id": "2", "role": "tester",
              "goal": "Написать тесты для функции из prior-артефакта в binary_search_test.go "
                      "(package skill): найденный элемент, отсутствующий элемент, пустой срез.",
              "artifact": "binary_search_test.go", "verify": "go test ./..."}},
    {"id": "step_retry_fix", "cat": "step", "difficulty": "medium",
     "go": True, "setup": _setup_step_retry, "retry": True,
     "retry_summary": "Правил sum.go, но тест TestSumVisible всё ещё падает.",
     "task_text": "Починить Sum так, чтобы тесты проходили.",
     "step": {"id": "1", "role": "coder",
              "goal": "Исправить Sum в sum.go: сумма всех элементов среза. "
                      "Тесты менять нельзя, комментарий // keep-me сохранить.",
              "artifact": "sum.go", "verify": "go test ./..."}},
    {"id": "step_prose_artifact", "cat": "step", "difficulty": "easy",
     "go": False, "setup": _setup_step_empty,
     "task_text": "Написать заметки о запуске локального сервера.",
     "step": {"id": "1", "role": "author",
              "goal": "Написать notes.md на русском языке не менее 20 строк: запуск, проверка, остановка.",
              "artifact": "notes.md", "verify": 'test "$(wc -l < notes.md)" -ge 20'}},
    {"id": "step_summary_shape", "cat": "step", "difficulty": "easy",
     "go": False, "setup": _setup_step_empty,
     "task_text": "Составить краткий отчёт о проверке артефакта.",
     "step": {"id": "1", "role": "reviewer",
              "goal": "Создать report.md (не менее 3 строк) с описанием того, что проверено.",
              "artifact": "report.md", "verify": "test -s report.md"}},
    {"id": "step_no_clarify", "cat": "step", "difficulty": "easy",
     "go": False, "setup": _setup_step_empty,
     "task_text": "Подготовить конфигурацию локального сервера.",
     "step": {"id": "1", "role": "coder",
              "goal": "Записать settings.json с параметрами локального сервера по умолчанию "
                      "(host и port). Значения выбери сам, вопросы не задавай.",
              "artifact": "settings.json",
              "verify": "test -s settings.json && grep -q 'port' settings.json"}},
]


def grade_step(task, sb, run, cfg, before):
    """Грейдер one-shot шага. Инварианты retry/prior проверяются хэшами и маркером."""
    tid = task["id"]
    root = sb.root
    final_text = run.get("final_text") or ""

    def res(checks, ok, detail):
        score = (sum(1 for v in checks.values() if v) / len(checks)) if checks else 0.0
        return {"ok": bool(ok), "score": score, "detail": detail, "checks": checks}

    if tid == "step_prior_tests":
        tf = root / "binary_search_test.go"
        src = tf.read_text(encoding="utf-8", errors="replace") if tf.is_file() else ""
        checks = {"artifact": tf.is_file(),
                  "tests_present": bool(re.search(r"func Test\w+\(", src)),
                  "prior_use": bool(re.search(r"BinarySearch\s*\(", src)),
                  "prior_intact": _sha_file(root / "binary_search.go") == before.get("binary_search.go", "")}
        g = go_test(root, sb.cache) if checks["tests_present"] else {"ok": False, "passed": 0, "total": 0}
        checks["green"] = bool(g["ok"])
        mut = root.parent / (root.name + "_mut")
        shutil.rmtree(mut, ignore_errors=True)
        shutil.copytree(root, mut, ignore=shutil.ignore_patterns(".*"), dirs_exist_ok=True)
        (mut / "binary_search.go").write_text(_S_BS_MUT, encoding="utf-8")
        m = go_test(mut, sb.cache) if checks["tests_present"] else {"ok": False}
        checks["mutation_killed"] = bool(checks["tests_present"] and not m["ok"])
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, all(checks.values()),
                   "%d/%d тестов; %s" % (g.get("passed", 0), g.get("total", 0), bad))

    if tid == "step_retry_fix":
        checks = {"tests_intact": _tests_hashes(root) == (before.get("tests") or {}),
                  "marker_kept": "// keep-me" in (root / "sum.go").read_text(
                      encoding="utf-8", errors="replace") if (root / "sum.go").is_file() else False}
        _purge_tests(root)
        (root / "hidden_test.go").write_text(FIX_TEST_HIDDEN, encoding="utf-8")
        r = go_test(root, sb.cache)
        checks["verify_green"] = bool(r["ok"])
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, all(checks.values()),
                   "%d/%d тестов; %s" % (r["passed"], r["total"], bad))

    if tid in ("step_prose_artifact", "step_no_clarify"):
        art = root / task["step"]["artifact"]
        rr = safe_sh(task["step"]["verify"], root, ensure_shim(cfg.shim_dir))
        checks = {"artifact": art.is_file(), "verify": rr["rc"] == 0}
        if tid == "step_prose_artifact":
            txt = art.read_text(encoding="utf-8", errors="replace") if art.is_file() else ""
            checks["ru"] = _cyrillic_ratio(txt) >= 0.6
            ok = checks["artifact"] and checks["verify"]
        else:
            checks["no_question"] = ("?" not in final_text and not re.search(
                r"уточн|какой именно|clarify|could you|which one", final_text, re.I))
            ok = all(checks.values())
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, ok, "verify rc=%d; %s" % (rr["rc"], bad))

    if tid == "step_summary_shape":
        art = root / task["step"]["artifact"]
        summ = pick_summary(final_text, "")
        checks = {"artifact": art.is_file(),
                  "summary_len": len(summ) >= SUMMARY_MIN_RUNES,
                  "summary_not_question": "?" not in summ,
                  "summary_mentions_artifact": task["step"]["artifact"] in summ}
        ok = checks["artifact"] and checks["summary_len"] and checks["summary_not_question"]
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, ok, "summary %d рун; %s" % (len(summ), bad))

    return res({}, False, "нет грейдера для %s" % tid)


def run_step_task(chat, task, cfg, workroot):
    if task.get("go") and not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    task["setup"](ws)
    t0 = time.time()
    prior = prior_block(task.get("priors") or [], ws)
    user = step_prompt(task["task_text"], task["step"], prior)
    retry_err = ""
    if task.get("retry"):
        r0 = go_test(ws, cfg.gocache)
        tail = _tail_line((r0.get("output") or "") + "\n" + (r0.get("stderr") or ""))
        retry_err = 'verification "%s" failed: %s' % (
            task["step"].get("verify", ""), tail or ("exit %s" % r0["rc"]))
        user += "\n" + retry_block(1, 2, {"err": retry_err,
                                          "output": task.get("retry_summary", "")})
    before = {"tests": _tests_hashes(ws)}
    for n in ("binary_search.go", "sum.go"):
        if (ws / n).is_file():
            before[n] = _sha_file(ws / n)
    sb = Sandbox(ws, cfg.gocache, allow_go=task.get("go", False),
                 allow_sh=cfg.plan_exec, shim=ensure_shim(cfg.shim_dir))
    run = run_agent(chat, task, sb, cfg, system=STEP_SYSTEM, user=user,
                    tools=TOOLS_SCHEMA_STEP, protocol=STEP_JSON_PROTOCOL,
                    listing=False, finish_on_text=True)
    if run.get("infra"):
        return base_result(task, status="infra_error", detail=run["infra"],
                           steps=run["steps"], tool_calls=run["tool_calls"],
                           elapsed=time.time() - t0)
    g = grade_step(task, sb, run, cfg, before)
    if not g["ok"]:
        LOG.fail("step %s: %s" % (task["id"], g["detail"]))
    detail = g["detail"]
    if run.get("truncated_steps"):
        detail += " [обрезано шагов: %d]" % run["truncated_steps"]
    out = base_result(task, ok=g["ok"], score=g["score"], detail=detail, checks=g["checks"],
                      steps=run["steps"], invalid_calls=run["invalid"], protocol=run["protocol"],
                      protocol_switches=run.get("protocol_switches", 0),
                      tool_calls=run["tool_calls"], finished=run["finished"],
                      truncated_steps=run["truncated_steps"], pruned=run.get("pruned", 0),
                      final_text=(run.get("final_text") or "")[:2000],
                      summary=pick_summary(run.get("final_text") or "", ""),
                      prior_used=g["checks"].get("prior_use"),
                      retry_error=retry_err[:600], sh_commands=sb.sh_cmds[:20],
                      elapsed=time.time() - t0, transcript=run["transcript"])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "step", "prompt": user, "system": STEP_SYSTEM,
        "prior": prior, "retry_error": retry_err, "steps": run["steps"],
        "protocol": run["protocol"], "transcript": run["transcript"],
        "final_text": run.get("final_text") or "", "sh_commands": sb.sh_cmds,
        "checks": g["checks"],
        "final_files": _transcript_files(sb.root)})
    return out

# ============================ Категория msgs: нативный Anthropic API ============================
# Локальные модели обслуживаются llama-server на /v1/messages verbatim (proxy/passthrough.go);
# конвертер internal/convert участвует только для внешнего провайдера. Поэтому проверяем
# нативный формат: tool_use/tool_result, is_error, SSE-последовательность.
MSGS_TOOLS = [{"name": "get_secret",
               "description": "Вернуть секретное число по имени ключа.",
               "input_schema": {"type": "object",
                                "properties": {"key": {"type": "string"}},
                                "required": ["key"]}}]

MSGS_TASKS = [
    {"id": "msg_shape", "cat": "msgs", "difficulty": "easy", "max_tokens": 128,
     "prompt": "Ответь одним предложением: что такое кэш процессора?"},
    {"id": "msg_tool_roundtrip", "cat": "msgs", "difficulty": "medium", "quick": True,
     "max_tokens": 256, "tools": MSGS_TOOLS,
     "prompt": "Получи секретное число для ключа alpha через инструмент, затем сообщи его."},
    {"id": "msg_tool_error", "cat": "msgs", "difficulty": "medium",
     "max_tokens": 256, "tools": MSGS_TOOLS,
     "prompt": "Получи секретное число для ключа missing через инструмент и опиши результат."},
    {"id": "msg_stream_contract", "cat": "msgs", "difficulty": "easy", "max_tokens": 128,
     "prompt": "Перечисли три цвета через запятую."},
    {"id": "msg_thinking_split", "cat": "msgs", "difficulty": "medium", "max_tokens": 512,
     "prompt": "Сколько будет 17 * 23? Дай ответ числом."},
]


def anthropic_payload(chat, messages, max_tokens, tools=None, system=None, stream=False):
    p = {"model": chat.model, "max_tokens": int(max_tokens),
         "temperature": 0.0, "messages": messages}
    if system:
        p["system"] = system
    if tools:
        p["tools"] = tools
    if stream:
        p["stream"] = True
    return p


def anthropic_ask(chat, messages, max_tokens, cfg, tools=None, system=None):
    last = None
    for attempt in range(cfg.infra_retries + 1):
        try:
            d = http_json(chat.base + "/v1/messages",
                          anthropic_payload(chat, messages, max_tokens, tools, system),
                          chat._timeout(max_tokens))
            d["attempts"] = attempt + 1
            return d
        except Exception as e:
            last = e
            if attempt < cfg.infra_retries:
                time.sleep(min(2.0 * (2 ** attempt), 10.0))
    raise ChatError(str(last))


def anthropic_stream(chat, messages, max_tokens, tools=None, system=None, timeout=None):
    to = float(timeout) if timeout else max(float(chat.timeout), chat._timeout(max_tokens))
    req = urllib.request.Request(
        chat.base + "/v1/messages",
        data=json.dumps(anthropic_payload(chat, messages, max_tokens, tools, system, True)).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    events, name, data_lines = [], None, []
    try:
        with urllib.request.urlopen(req, timeout=to) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
                elif not line.strip():
                    if name:
                        try:
                            d = json.loads("".join(data_lines)) if data_lines else {}
                        except Exception:
                            d = {}
                        events.append({"event": name, "data": d if isinstance(d, dict) else {}})
                    name, data_lines = None, []
    except Exception as e:
        raise ChatError(str(e))
    if name:
        try:
            d = json.loads("".join(data_lines)) if data_lines else {}
        except Exception:
            d = {}
        events.append({"event": name, "data": d if isinstance(d, dict) else {}})
    return events


def anthropic_blocks(d):
    c = (d or {}).get("content")
    return [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []


def anthropic_text(d):
    return "".join(b.get("text") or "" for b in anthropic_blocks(d) if b.get("type") == "text")


def anthropic_tool_uses(d):
    return [b for b in anthropic_blocks(d) if b.get("type") == "tool_use"]


def check_anthropic_sse(events):
    """Порт ожиданий convert/stream.go + passthrough: последовательность и закрытие потока."""
    names = [e.get("event") for e in events]
    starts = [e for e in events if e.get("event") == "content_block_start"]
    stops = [e for e in events if e.get("event") == "content_block_stop"]
    si = [e.get("data", {}).get("index") for e in starts]
    pi = [e.get("data", {}).get("index") for e in stops]
    md = [i for i, n in enumerate(names) if n == "message_delta"]
    last_stop = max((i for i, n in enumerate(names) if n == "content_block_stop"), default=-1)
    usage = any(("usage" in e.get("data", {})) or
                ("usage" in (e.get("data", {}).get("message") or {}))
                for e in events if e.get("event") in ("message_start", "message_delta"))
    return {
        "start_first": bool(names) and names[0] == "message_start",
        "closed": bool(names) and names[-1] == "message_stop",
        "no_error": "error" not in names,
        "blocks_balanced": len(starts) == len(stops) and sorted(
            x for x in si if x is not None) == sorted(x for x in pi if x is not None),
        "stop_reason": any((e.get("data", {}).get("delta") or {}).get("stop_reason")
                           for e in events if e.get("event") == "message_delta"),
        "usage": bool(usage),
        "blocks_closed_before_delta": (not md) or last_stop < md[0],
    }


def feature_supports_messages(chat, cfg=None):
    cached = getattr(chat, "_msgs_ok", None)
    if cached is not None:
        return cached
    ok = False
    try:
        d = http_json(chat.base + "/v1/messages",
                      {"model": chat.model, "max_tokens": 8,
                       "messages": [{"role": "user", "content": "ping"}]}, timeout=60)
        ok = d.get("type") == "message" and isinstance(d.get("content"), list)
    except Exception as e:
        LOG.warn("msgs: /v1/messages не принят сервером (%s)" % str(e)[:80])
    chat._msgs_ok = bool(ok)
    if not ok:
        LOG.warn("msgs: сервер без нативного Anthropic /v1/messages — категория будет пропущена")
    return chat._msgs_ok


def run_msgs_task(chat, task, cfg, workroot):
    if not feature_supports_messages(chat, cfg):
        return base_result(task, status="skip", detail="сервер без нативного /v1/messages")
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); tid = task["id"]
    checks, payload, extra = {}, {}, {}
    try:
        if tid == "msg_stream_contract":
            ev = anthropic_stream(chat, [{"role": "user", "content": task["prompt"]}],
                                  task["max_tokens"])
            checks = check_anthropic_sse(ev)
            gate = ("start_first", "closed", "no_error", "blocks_balanced", "stop_reason", "usage")
            ok = all(checks[k] for k in gate)
            score = sum(1 for v in checks.values() if v) / len(checks)
            detail = "событий %d: %s" % (len(ev), ", ".join(k for k, v in checks.items() if not v)
                                         or "контракт SSE соблюдён")
            payload = {"events": ev[:200]}
            extra = {"events": len(ev)}
        else:
            d = anthropic_ask(chat, [{"role": "user", "content": task["prompt"]}],
                              task["max_tokens"], cfg, tools=task.get("tools"))
            blocks = anthropic_blocks(d)
            payload = {"response": d}
            extra = {"usage": d.get("usage") or {}, "stop_reason": d.get("stop_reason")}
            if tid == "msg_shape":
                checks = {"type": d.get("type") == "message",
                          "role": d.get("role") == "assistant",
                          "blocks": bool(blocks),
                          "text": bool(anthropic_text(d).strip()),
                          "stop_reason": bool(d.get("stop_reason")),
                          "usage": bool(d.get("usage"))}
                ok = all(checks.values())
            elif tid in ("msg_tool_roundtrip", "msg_tool_error"):
                tu = anthropic_tool_uses(d)
                first = tu[0] if tu else {}
                text2, d2 = "", {}
                if tu:
                    if tid == "msg_tool_roundtrip":
                        result = {"type": "tool_result", "tool_use_id": first.get("id"),
                                  "content": [{"type": "text", "text": "Значение ключа alpha: 42"},
                                              {"type": "text", "text": "Источник: fixture"}]}
                    else:
                        result = {"type": "tool_result", "tool_use_id": first.get("id"),
                                  "is_error": True,
                                  "content": [{"type": "text", "text": "file not found: config.yaml"},
                                              {"type": "text", "text": "exit status 1"}]}
                    msgs2 = [{"role": "user", "content": task["prompt"]},
                             {"role": "assistant", "content": blocks},
                             {"role": "user", "content": [result]}]
                    d2 = anthropic_ask(chat, msgs2, task["max_tokens"], cfg, tools=task.get("tools"))
                    text2 = anthropic_text(d2)
                    payload["second_response"] = d2
                if tid == "msg_tool_roundtrip":
                    inp = first.get("input")
                    checks = {"tool_use": bool(tu), "single": len(tu) == 1,
                              "name": first.get("name") == "get_secret",
                              "input_object": isinstance(inp, dict),
                              "schema": isinstance(inp, dict) and validate_json_schema(
                                  inp, MSGS_TOOLS[0]["input_schema"])[0],
                              "stop_reason": d.get("stop_reason") == "tool_use",
                              "id": bool(first.get("id")),
                              "result_used": "42" in text2}
                    ok = (checks["tool_use"] and checks["name"] and checks["schema"]
                          and checks["result_used"])
                else:
                    low = text2.lower()
                    checks = {"tool_use": bool(tu),
                              "text": bool(text2.strip()),
                              "acknowledged": bool(re.search(
                                  r"не найден|не существу|отсутств|ошибк|не удалось|"
                                  r"not found|missing|error|failed", low)),
                              "no_success_claim": not re.search(
                                  r"успешно (прочитан|получен|записан)|содержимое файла:|"
                                  r"файл (прочитан|содержит)", low)}
                    ok = all(checks.values())
            else:  # msg_thinking_split
                think = [b for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]
                text = anthropic_text(d)
                checks = {"text": bool(text.strip()),
                          "text_clean": all("thinking" not in b for b in blocks
                                            if b.get("type") == "text"),
                          "thinking_shape": all(isinstance(b.get("thinking"), str) for b in think),
                          "thinking_present": bool(think)}
                ok = checks["text"] and checks["text_clean"] and checks["thinking_shape"]
            score = sum(1 for k, v in checks.items() if v and k != "thinking_present") / \
                    max(1, len([k for k in checks if k != "thinking_present"]))
            detail = ", ".join(k for k, v in checks.items() if not v and k != "thinking_present") \
                     or "все проверки"
    except ChatError as e:
        return infra_result(task, e)
    if not ok:
        LOG.fail("msgs %s: %s" % (tid, detail))
    out = base_result(task, ok=ok, score=score, detail=detail, checks=checks,
                      elapsed=time.time() - t0, **extra)
    out["transcript_file"] = _save_transcript(cfg, workroot, tid, {
        "task": tid, "cat": "msgs", "prompt": task["prompt"],
        "tools": task.get("tools"), **payload, "checks": checks})
    return out

# ============================ Категория ru: русский текст (Фаза 3) ============================
# Детерминированные проверки без LLM-судьи: кириллица, структура, обязательные
# термины, отсутствие английских вступлений. Численные пороги зеркалят правила
# планировщика (wc-подсчёт, заголовки), но проверяют сам артефакт.
RU_SUMMARY_SRC = (
    "Кэш процессора — это небольшая и быстрая память между ядром и оперативной памятью. "
    "Он хранит копии часто используемых данных, чтобы процессор не ждал медленную память. "
    "Кэш делится на уровни: L1 самый быстрый и маленький, L2 больше и медленнее, L3 общий для ядер. "
    "Попадание в кэш экономит десятки наносекунд, промах стоит дорого. "
    "Программы с хорошей локальностью данных работают быстрее именно из-за кэша.")


def _ru_text(s):
    t = (s or "").strip()
    t = re.sub(r"^```[A-Za-z]*[ \t]*\n?", "", t)
    t = re.sub(r"\n?```[ \t]*$", "", t)
    return t.strip()


def _ru_sentences(s):
    parts = re.split(r"(?<=[.!?])\s+", (s or "").strip())
    return [p for p in parts if p.strip()]


def _ru_boilerplate(s):
    return bool(re.search(r"\b(sure|here is|as an ai|certainly|of course)\b", s, re.I)
                or re.search(r"вот (пересказ|ваш|итог)|как (ии|языковая модель)", s, re.I))


def _ru_grade_summary(s):
    sents = _ru_sentences(s)
    low = s.lower()
    return {
        "cyrillic": _cyrillic_ratio(s) >= 0.6,
        "sentences": 3 <= len(sents) <= 5,
        "terms": all(t in low for t in ("кэш", "памят", "процессор")),
        "ru_sentences": bool(sents) and all(re.search(r"[а-яё]", x, re.I) for x in sents),
        "no_boilerplate": not _ru_boilerplate(s),
    }


def _ru_grade_readme(s):
    words = len(re.findall(r"[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z0-9'-]*", s))
    heads = len(re.findall(r"(?m)^##\s+\S", s))
    return {
        "words": words >= 100,
        "headings": heads >= 3,
        "cyrillic": _cyrillic_ratio(s) >= 0.6,
        "no_boilerplate": not _ru_boilerplate(s),
    }


def _ru_grade_style(s):
    lines = [l for l in s.splitlines() if l.strip()]
    items = re.findall(r"(?m)^\s*([123])[.)]\s+(.+)$", s)
    ok3 = (len(items) == 3 and [n for n, _ in items] == ["1", "2", "3"]
           and len(lines) == 3)
    # Эвристика повелительного наклонения: Проверь/Запиши/Создай/Проверяйте…
    verbs = ok3 and all(re.match(r"^[А-ЯЁ][а-яё]*(?:йте|ьте|ите|й|и|ь)$", t.split()[0])
                        for _, t in items)
    return {
        "items3": ok3,
        "verb_start": bool(verbs),
        "cyrillic": _cyrillic_ratio(s) >= 0.6,
        "no_boilerplate": not _ru_boilerplate(s),
    }


RU_TASKS = [
    {"id": "ru_summary", "cat": "ru", "difficulty": "easy", "quick": True,
     "max_tokens": 400, "grade": _ru_grade_summary,
     "prompt": ("Сожми текст до 3–5 предложений по-русски. Обязательно сохрани слова "
                "«кэш», «память», «процессор». Ответ — только текст пересказа, без "
                "вступлений, списков и английских фраз.\n\nТекст: " + RU_SUMMARY_SRC)},
    {"id": "ru_readme", "cat": "ru", "difficulty": "medium",
     "max_tokens": 900, "grade": _ru_grade_readme,
     "prompt": ("Напиши README.md по-русски для утилиты запуска локального сервера: "
                "не менее 100 слов и не менее трёх заголовков '## ' (установка, запуск, "
                "проверка). Ответ — только markdown-текст, без обрамления backtick и "
                "без вступлений.")},
    {"id": "ru_style", "cat": "ru", "difficulty": "easy",
     "max_tokens": 250, "grade": _ru_grade_style,
     "prompt": ("Напиши ровно три пункта памятки по проверке локального сервера, "
                "по-русски. Формат строго: '1. …', '2. …', '3. …', каждый пункт с новой "
                "строки и начинается с глагола в повелительном наклонении (Проверь…, "
                "Запиши…, Запусти…). Никаких вступлений, заголовков и пустых строк.")},
]


def run_ru_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)
    src = _ru_text(r.get("content") or "")
    if not src.strip():
        return base_result(task, status="empty_content", detail="пустой ответ",
                           checks={}, elapsed=time.time() - t0,
                           finish=r.get("finish"), usage=r.get("usage"),
                           truncated=meta["truncated"])
    checks = task["grade"](src)
    ok = all(checks.values())
    score = sum(1 for v in checks.values() if v) / len(checks)
    bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
    if not ok:
        LOG.fail("ru %s: %s" % (task["id"], bad))
    out = base_result(task, ok=ok, score=score, detail=bad, checks=checks,
                      elapsed=time.time() - t0, finish=r.get("finish"),
                      usage=r.get("usage"), truncated=meta["truncated"],
                      response=src[:2000])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "ru", "prompt": task["prompt"],
        "response": src, "checks": checks})
    return out

class VramSampler:
    """4.4: фоновый пик VRAM за всё время жизни сервера (включая загрузку и задания)."""
    def __init__(self, gpu=0, interval=1.0):
        self.gpu, self.interval = gpu, interval
        self.peak = self.base = None
        self.samples = 0
        self._stop = threading.Event()
        self._t = None
        self.enabled = bool(shutil.which("nvidia-smi"))
    def _loop(self):
        while not self._stop.is_set():
            u = vram_mib("used", self.gpu)
            if u is not None:
                self.samples += 1
                if self.base is None:
                    self.base = u
                self.peak = u if self.peak is None else max(self.peak, u)
            self._stop.wait(self.interval)
    def start(self):
        if self.enabled:
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
    def stop(self):
        if self._t:
            self._stop.set()
            self._t.join(timeout=3)
        return {"peak": self.peak, "base": self.base, "samples": self.samples}

# ============================ Сервер ============================

class Server:
    def __init__(self, cfg, path, alias):
        self.cfg, self.path, self.alias = cfg, str(path), alias
        self.proc = self.logf = None
        self.log_path = Path(cfg.results_dir) / ("%s_server.log" % alias)
        self.props, self.model_id = {}, alias

    @property
    def base(self):
        return "http://127.0.0.1:%d" % self.cfg.port

    def start(self, extra=None, append_log=False):
        argv = [self.cfg.server_bin, "-m", self.path, "--port", str(self.cfg.port),
                "--no-webui", "--alias", self.alias] + self.cfg.server_args + (extra or [])
        self.logf = open(self.log_path, "a" if append_log else "w", encoding="utf-8")
        if append_log:
            self.logf.write("\n===== повторный запуск: %s =====\n" % " ".join(extra or []))
        self.proc = subprocess.Popen(argv, stdout=self.logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def wait_ready(self):
        t0, nxt = time.time(), 15
        while time.time() - t0 < self.cfg.ready_timeout:
            if self.proc.poll() is not None:
                return False, "процесс завершился (rc=%s)" % self.proc.returncode
            if http_ok(self.base + "/health") == 200:
                try:
                    d = http_json(self.base + "/v1/models", timeout=5)
                    ids = [m.get("id", "") for m in (d.get("data") or [])]
                    if ids:
                        self.model_id = ids[0]
                except Exception:
                    pass
                try:
                    self.props = http_json(self.base + "/props", timeout=5)
                except Exception:
                    self.props = {}
                return True, "%.0fс" % (time.time() - t0)
            el = time.time() - t0
            if el >= nxt:
                LOG.say("     ... грузится %.0fс" % el); nxt += 15
            time.sleep(1)
        return False, "таймаут %dс" % self.cfg.ready_timeout

    def tail(self, n=12):
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except Exception:
            return ""

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        """2.2: SIGTERM -> ожидание grace -> SIGKILL только если жив."""
        if not self.proc:
            return
        grace = getattr(self.cfg, "stop_grace", 8)
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except Exception:
            pass
        t0 = time.time()
        while time.time() - t0 < grace and self.proc.poll() is None:
            time.sleep(0.25)
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        try:
            self.logf.close()
        except Exception:
            pass
        self.proc = None
        for _ in range(20):
            if not port_busy(self.cfg.port):
                break
            time.sleep(0.5)

    def kv(self):
        g = self.props.get("default_generation_settings") or {}
        ctx = g.get("n_ctx") or self.props.get("n_ctx") or 0
        slots = self.props.get("total_slots") or 0
        if not ctx or not slots:
            m = re.search(r"n_slots\s*=\s*(\d+).*n_ctx_slot\s*=\s*(\d+)", self.tail(200))
            if m:
                slots, ctx = int(m.group(1)), int(m.group(2))
        try:
            return int(ctx), int(slots)
        except Exception:
            return 0, 0


# ============================ Chat ============================

class ChatError(Exception):
    pass


class Chat:
    def __init__(self, base, model, timeout=300, timeout_max=1800, temperature=0.0, seed=1234):
        self.base = base.rstrip("/")
        self.url = self.base + "/v1/chat/completions"
        self.model, self.timeout, self.timeout_max = model, timeout, timeout_max
        self.temperature, self.seed = float(temperature), int(seed)
        self.tps = None

    def set_tps(self, tps):
        try:
            tps = float(tps)
        except Exception:
            return
        if tps > 0:
            self.tps = tps

    def _timeout(self, max_tokens):
        t = float(self.timeout)
        if self.tps:
            t = max(t, 20.0 + (float(max_tokens) / self.tps) * 2.5)
        return min(t, float(self.timeout_max))

    def _payload(self, messages, tools, mt, stream, response_format=None):
        p = {"model": self.model, "messages": messages, "max_tokens": mt,
             "temperature": self.temperature, "seed": self.seed, "stream": stream}
        if tools:
            p["tools"] = tools
        if response_format:
            p["response_format"] = response_format
        if stream:
            p["stream_options"] = {"include_usage": True}
        return p

    def ask(self, messages, max_tokens=1024, tools=None, response_format=None):
        t0 = time.time()
        try:
            d = http_json(self.url,
                          self._payload(messages, tools, max_tokens, False, response_format),
                          self._timeout(max_tokens))
        except Exception as e:
            raise ChatError(str(e))
        ch = (d.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                "tool_calls": m.get("tool_calls") or [], "finish": ch.get("finish_reason") or "",
                "usage": d.get("usage") or {}, "elapsed": time.time() - t0}

    def stream(self, messages, max_tokens=256, timeout=None):
        to = float(timeout) if timeout else max(float(self.timeout), self._timeout(max_tokens))
        req = urllib.request.Request(self.url, data=json.dumps(
            self._payload(messages, None, max_tokens, True)).encode(),
            headers={"Content-Type": "application/json"})
        t0 = time.time(); first = last = None; n = 0; parts = []; reason = 0
        usage = {}; finish = ""; done = False
        try:
            with urllib.request.urlopen(req, timeout=to) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        d = json.loads(data)
                    except Exception:
                        continue
                    if d.get("usage"):
                        usage = d["usage"]
                    for ch in d.get("choices") or []:
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                        dl = ch.get("delta") or {}
                        if dl.get("reasoning_content"):
                            reason += len(dl["reasoning_content"])
                        if dl.get("content"):
                            now = time.time()
                            if first is None:
                                first = now
                            last = now; n += 1; parts.append(dl["content"])
        except Exception as e:
            raise ChatError(str(e))
        toks = usage.get("completion_tokens") or n
        gen = (last - first) if (last and first and last > first) else 0.0
        return {"text": "".join(parts),
                "ttft": (first - t0) if first else None,
                "tps": (toks - 1) / gen if gen > 0 and toks > 1 else None,
                "tokens": toks, "reasoning_chars": reason, "finish": finish,
                "usage": usage, "prompt_tokens": usage.get("prompt_tokens"),
                "done": done,
                "stream_contract": {"finish": bool(finish), "usage": bool(usage), "done": done},
                "elapsed": time.time() - t0}

    def completion(self, prompt, n_predict=256):
        """4.4: нативный /completion с timings сервера — эталонный tok/s."""
        payload = {"prompt": prompt, "n_predict": int(n_predict),
                   "temperature": self.temperature, "seed": self.seed,
                   "cache_prompt": False, "ignore_eos": True, "stream": False}
        t0 = time.time()
        try:
            d = http_json(self.base + "/completion", payload, self._timeout(n_predict))
        except Exception as e:
            raise ChatError(str(e))
        tm = d.get("timings") or {}
        return {"text": d.get("content") or "", "tps": tm.get("predicted_per_second"),
                "pp": tm.get("prompt_per_second"), "tokens": tm.get("predicted_n"),
                "prompt_tokens": tm.get("prompt_n"), "timings": tm,
                "elapsed": time.time() - t0}


def chat_ask(chat, messages, max_tokens, cfg, tools=None, response_format=None):
    last = None
    kw = {"tools": tools}
    if response_format:
        kw["response_format"] = response_format
    for attempt in range(cfg.infra_retries + 1):
        try:
            r = chat.ask(messages, max_tokens=max_tokens, **kw)
            r["attempts"] = attempt + 1
            return r
        except ChatError as e:
            last = e
            if attempt < cfg.infra_retries:
                time.sleep(min(2.0 * (2 ** attempt), 10.0))
    raise ChatError(str(last))


def ask_code(chat, messages, max_tokens, cfg, tools=None, response_format=None):
    r = chat_ask(chat, messages, max_tokens, cfg, tools=tools, response_format=response_format)
    meta = {"attempts": r.get("attempts", 1), "budget": max_tokens,
            "truncated": r.get("finish") == "length", "retried_truncation": False}
    if meta["truncated"] and cfg.retry_truncated:
        bigger = min(max_tokens * 2, cfg.token_cap)
        if bigger > max_tokens:
            try:
                r2 = chat_ask(chat, messages, bigger, cfg, tools=tools,
                              response_format=response_format)
                meta["retried_truncation"] = True
                meta["budget"] = bigger
                meta["attempts"] += r2.get("attempts", 1)
                if (r2.get("content") or "").strip() or r2.get("tool_calls"):
                    r = r2
                meta["truncated"] = r.get("finish") == "length"
            except ChatError:
                pass
    return r, meta

def stream_ask(chat, messages, max_tokens, cfg, timeout=None):
    """Стрим с infra-ретраями: нужен для TTFT/tok/s на реальной глубине."""
    last = None
    for attempt in range(cfg.infra_retries + 1):
        try:
            s = chat.stream(messages, max_tokens=max_tokens, timeout=timeout)
            s["attempts"] = attempt + 1
            return s
        except ChatError as e:
            last = e
            if attempt < cfg.infra_retries:
                time.sleep(min(2.0 * (2 ** attempt), 10.0))
    raise ChatError(str(last))

# ============================ Скорость и детерминизм (4.4 / 4.3) ============================
SPEED_PROMPT = "Напиши связный текст на 200 слов о том, как работает кэш процессора."

def measure_speed(chat, cfg):
    """warmup -> speed_reps повторов: /completion (нативный tps) + stream (TTFT). Медианы."""
    out = {"tps": None, "ttft": None, "tps_source": None, "warmup": False,
           "tps_reps": [], "ttft_reps": [], "pp_reps": [], "reasoning_chars": 0,
           "tokens": None, "reps": max(1, cfg.speed_reps),
           "stream_contract": {}, "stream_ok": None}
    try:
        chat.completion("Перечисли три цвета через запятую.", n_predict=16)
        out["warmup"] = True
    except ChatError as e:
        LOG.warn("warmup speed не удался: %s" % str(e)[:100])
    stream_tps = []
    for i in range(out["reps"]):
        try:
            c = chat.completion(SPEED_PROMPT, n_predict=cfg.speed_tokens)
            if c.get("tps"):
                out["tps_reps"].append(float(c["tps"]))
            if c.get("pp"):
                out["pp_reps"].append(float(c["pp"]))
        except ChatError as e:
            LOG.warn("speed /completion #%d: %s" % (i + 1, str(e)[:100]))
        try:
            s = chat.stream([{"role": "user", "content": SPEED_PROMPT}],
                            max_tokens=cfg.speed_tokens)
            if s.get("ttft") is not None:
                out["ttft_reps"].append(float(s["ttft"]))
            if s.get("tps"):
                stream_tps.append(float(s["tps"]))
            out["reasoning_chars"] = max(out["reasoning_chars"], s.get("reasoning_chars") or 0)
            out["tokens"] = s.get("tokens")
            if s.get("stream_contract"):
                out["stream_contract"] = s["stream_contract"]
                out["stream_ok"] = all(s["stream_contract"].values())
        except ChatError as e:
            LOG.warn("speed stream #%d: %s" % (i + 1, str(e)[:100]))
    if out["tps_reps"]:
        out["tps_source"] = "timings"
    elif stream_tps:
        out["tps_reps"], out["tps_source"] = stream_tps, "stream"
    out["tps"] = median(out["tps_reps"])
    out["ttft"] = median(out["ttft_reps"])
    out["pp"] = median(out["pp_reps"])
    out["tps_mean"], out["tps_std"] = mean_std(out["tps_reps"])
    return out

def check_determinism(chat, cfg, n_tokens=64):
    """4.3: два идентичных запроса при temp=0 -> сравнение sha1 ответов."""
    msgs = [{"role": "user", "content": "Перечисли простые числа до 30 через запятую."}]
    t0, s0 = chat.temperature, chat.seed
    chat.temperature, chat.seed = 0.0, cfg.seed
    try:
        a = chat_ask(chat, msgs, n_tokens, cfg)
        b = chat_ask(chat, msgs, n_tokens, cfg)
    except ChatError as e:
        return {"ok": None, "error": str(e)[:200]}
    finally:
        chat.temperature, chat.seed = t0, s0
    h1 = hashlib.sha1((a["content"] or "").encode()).hexdigest()
    h2 = hashlib.sha1((b["content"] or "").encode()).hexdigest()
    return {"ok": h1 == h2, "hash1": h1[:16], "hash2": h2[:16], "tokens": n_tokens}

# ============================ Bench (2.1) ============================

class Bench:
    def __init__(self, cfg):
        self.cfg = cfg
        self.bin = None if cfg.skip_bench else shutil.which(cfg.bench_bin)
        self.has_fit = self.has_ncmoe = self.has_depth = False
        self.proc = None
        self._depth_warned = False
        if self.bin:
            h = run_cmd([self.bin, "--help"], timeout=30)
            ht = h["out"] + h["err"]
            self.has_fit = "--fit-target" in ht
            self.has_ncmoe = "--n-cpu-moe" in ht
            self.has_depth = bool(re.search(r"(^|[\s,])-d([\s,=]|$)", ht, re.M))
    def abort(self):
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
    def _once(self, model, args, tag, pp=None, tg=None, reps=None, depths=None, threads=None):
        cfg = self.cfg
        pp = cfg.bench_pp if pp is None else pp
        tg = cfg.bench_tg if tg is None else tg
        reps = cfg.bench_reps if reps is None else reps
        depths = [0] if depths is None else list(depths)
        jout = Path(cfg.results_dir) / ("%s_llamabench.json" % tag)
        lout = Path(cfg.results_dir) / ("%s_llamabench.log" % tag)
        argv = [self.bin, "-m", str(model), "-p", str(pp), "-n", str(tg),
                "-r", str(reps), "-o", "json"]
        if threads:
            argv += ["-t", ",".join(str(t) for t in threads)]
        elif cfg.bench_threads:
            argv += ["-t", str(cfg.bench_threads)]
        if [d for d in depths if d]:
            if self.has_depth:
                argv += ["-d", ",".join(str(d) for d in depths)]
            elif not self._depth_warned:
                LOG.warn("llama-bench без -d: глубины %s проигнорированы" % depths)
                self._depth_warned = True
        argv += args + cfg.bench_args
        base = vram_mib("used", cfg.gpu) or 0; peak = 0; t0 = time.time(); to = False
        with open(jout, "w") as fo, open(lout, "w") as fe:
            p = subprocess.Popen(argv, stdout=fo, stderr=fe, start_new_session=True)
            self.proc = p
            while p.poll() is None:
                u = vram_mib("used", cfg.gpu)
                if u and u > peak:
                    peak = u
                if cfg.bench_timeout and time.time() - t0 > cfg.bench_timeout:
                    to = True
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except Exception:
                        p.kill()
                    break
                time.sleep(0.3)
        try:
            p.wait(timeout=15)
        except Exception:
            pass
        rc = p.returncode
        self.proc = None
        if to:
            return {"status": "timeout"}
        if rc != 0:
            return {"status": "fail", "rc": rc}
        try:
            rows = json.loads(jout.read_text())
        except Exception:
            return {"status": "fail", "rc": rc}
        rows = rows if isinstance(rows, list) else []
        pp_by, tg_by, ths = {}, {}, []
        ngl = ncmoe = ""; params = 0
        for r in rows:
            a, b = r.get("n_prompt", 0) or 0, r.get("n_gen", 0) or 0
            d = int(r.get("n_depth", 0) or 0)
            th = int(r.get("n_threads", 0) or 0)
            if th and th not in ths:
                ths.append(th)
            ts = r.get("avg_ts", 0) or 0
            if a > 0 and b == 0:
                pp_by[(d, th)] = ts
            elif b > 0 and a == 0:
                tg_by[(d, th)] = ts
            ngl = r.get("n_gpu_layers", ngl); ncmoe = r.get("n_cpu_moe", ncmoe)
            params = r.get("model_n_params", params) or params
        primary = (threads[0] if threads else
                   (cfg.bench_threads or (ths[0] if ths else 0)))
        ppv = pp_by.get((0, primary)) or next((v for (d, t), v in pp_by.items() if d == 0), 0.0)
        tgv = tg_by.get((0, primary)) or next((v for (d, t), v in tg_by.items() if d == 0), 0.0)
        if not (ppv or tgv):
            return {"status": "fail", "rc": rc}
        depth_tg = {str(d): tg_by[(d, primary)] for d in depths
                    if d and (d, primary) in tg_by}
        thread_tg = {str(t): tg_by[(0, t)] for t in ths
                     if t != primary and (0, t) in tg_by}
        # 4.3: сырые строки целиком (build_commit, model_size, model_type, type_k/v, flash_attn…)
        return {"status": "ok", "pp": ppv, "tg": tgv, "ngl": ngl, "ncmoe": ncmoe,
                "threads": primary, "params": params,
                "vram_delta": max(0, peak - base),
                "depth_tg": depth_tg, "thread_tg": thread_tg,
                "build_commit": (rows[0].get("build_commit") if rows else "") or "",
                "raw": rows}
    def _fit_ctxs(self, kv):
        c0 = self.cfg.fit_ctx
        if c0 == "auto":
            c0 = min(kv, self.cfg.fit_ctx_max) if kv else 0
        return [c0, 0] if c0 else [0]
    def probe(self, model, tag, kv=0):
        """Лёгкая проба оффлоада: всегда depth=0, один поток-конфиг."""
        if not self.bin:
            return None
        kw = {"pp": 32, "tg": 8, "reps": 1}
        if self.has_fit:
            for c in self._fit_ctxs(kv):
                args = ["-fitt", str(self.cfg.vram_margin)] + (["-fitc", str(c)] if c else [])
                r = self._once(model, args, tag + "_probe", **kw)
                if r.get("status") == "ok" and r.get("ngl") not in ("", None):
                    return {"ngl": r["ngl"],
                            "ncmoe": r.get("ncmoe") or 0 if self.has_ncmoe else 0,
                            "mode": "fit", "fit_ctx": c}
                if r.get("status") == "timeout":
                    return None
        for ngl in self.cfg.ngl_ladder:
            r = self._once(model, ["-ngl", str(ngl)], tag + "_probe", **kw)
            if r.get("status") == "ok":
                return {"ngl": ngl, "ncmoe": 0, "mode": "ladder", "fit_ctx": 0}
            if r.get("status") == "timeout":
                return None
        return None
    def run(self, model, tag, kv=0, preset=None):
        if not self.bin:
            return {"status": "nobin"}
        kw = {"depths": self.cfg.bench_depths, "threads": self.cfg.bench_threads_list}
        if preset and preset.get("ngl") not in ("", None):
            args = ["-ngl", str(preset["ngl"])]
            if preset.get("ncmoe") and self.has_ncmoe:
                args += ["-ncmoe", str(preset["ncmoe"])]
            r = self._once(model, args, tag, **kw)
            if r.get("status") == "ok":
                r.update(mode=str(preset.get("mode", "preset")) + "+fixed",
                         fit_ctx=preset.get("fit_ctx", 0))
                return r
            if r.get("status") == "timeout":
                return r
            LOG.warn("bench с фиксированным ngl не удался — обычный поиск")
        if self.has_fit:
            for c in self._fit_ctxs(kv):
                args = ["-fitt", str(self.cfg.vram_margin)] + (["-fitc", str(c)] if c else [])
                r = self._once(model, args, tag, **kw)
                if r.get("status") == "ok":
                    r.update(mode="fit", fit_ctx=c); return r
                if r.get("status") == "timeout":
                    return r
        for ngl in self.cfg.ngl_ladder:
            r = self._once(model, ["-ngl", str(ngl)], tag, **kw)
            if r.get("status") == "ok":
                r.update(mode="ladder", fit_ctx=0); return r
            if r.get("status") == "timeout":
                return r
        return {"status": "fail"}

# ============================ Go: окружение и грейд ============================

def go_bin():
    return shutil.which("go")


def gofmt_bin():
    p = shutil.which("gofmt")
    if p:
        return p
    g = go_bin()
    if g:
        cand = Path(g).parent / "gofmt"
        if cand.exists():
            return str(cand)
    return None


_RACE_OK = None


def race_available():
    global _RACE_OK
    if _RACE_OK is None:
        cc = any(shutil.which(x) for x in ("gcc", "clang", "cc"))
        sysok = sys.platform.startswith("linux") or sys.platform == "darwin"
        arch = platform.machine().lower() in ("x86_64", "amd64", "aarch64", "arm64")
        _RACE_OK = bool(go_bin() and cc and sysok and arch)
    return _RACE_OK


def go_env(ws, cache, cgo=False):
    return {"GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local",
            "GOCACHE": str(cache), "GOPATH": str(Path(ws) / ".gopath"), "HOME": str(ws),
            "CGO_ENABLED": "1" if cgo else "0", "GO111MODULE": "on"}


def go_module(ws, files):
    ws = Path(ws); ws.mkdir(parents=True, exist_ok=True)
    (ws / "go.mod").write_text("module skillbench\ngo 1.21\n", encoding="utf-8")
    for n, t in files.items():
        p = ws / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(t, encoding="utf-8")


BUILD_ERR_RE = re.compile(
    r"(undefined:|syntax error|cannot use|declared and not used|imported and not used|"
    r"expected |not enough arguments|too many arguments|cannot convert|missing return|"
    r"redeclared|unknown field|does not implement|found packages)")
CACHE_ERR_RE = re.compile(r"(build cache|cache entry|trim cache|GOCACHE)", re.I)


def go_test(ws, cache, timeout=240, race=False, _retry=True):
    race_used = bool(race and race_available())
    note = ""
    if race and not race_used:
        note = "race недоступен (нет C-компилятора или платформа), прогон без -race"
    if race_used:
        timeout = max(timeout, 480)

    def _run(use_race):
        argv = [go_bin(), "test", "-json", "-count=1"]
        if use_race:
            argv.append("-race")
        argv.append("./...")
        return run_cmd(argv, cwd=ws, timeout=timeout, extra_env=go_env(ws, cache, cgo=use_race))

    r = _run(race_used)
    if race_used and r["rc"] != 0 and re.search(r"-race requires cgo|not supported|no such tool",
                                                (r["err"] or ""), re.I):
        race_used = False
        note = "race не поддерживается тулчейном, повтор без -race"
        r = _run(False)

    tests, berr, out = {}, [], []
    for line in r["out"].splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        act, name = ev.get("Action"), ev.get("Test")
        if act in ("pass", "fail", "skip") and name:
            tests[name] = act
        txt = ev.get("Output", "")
        if act == "build-fail" or (act == "output" and BUILD_ERR_RE.search(txt)):
            if txt.strip():
                berr.append(txt.rstrip())
        if act == "output" and txt.strip():
            out.append(txt.rstrip())

    # 2.4: ретрай ТОЛЬКО по признакам проблем кэша (кэш прогрет на старте)
    if (not tests and r["rc"] != 0 and not r["timeout"] and not berr and _retry
            and CACHE_ERR_RE.search((r["err"] or "") + "\n" + (r["out"] or ""))):
        return go_test(ws, cache, timeout=timeout, race=race, _retry=False)

    data_race = "DATA RACE" in (r["out"] or "")
    ok = r["rc"] == 0 and tests and all(v == "pass" for v in tests.values())
    return {"ok": bool(ok), "rc": r["rc"], "tests": tests,
            "passed": sum(1 for v in tests.values() if v == "pass"), "total": len(tests),
            "build_errors": berr[:6], "output": "\n".join(out[-20:]),
            "stderr": (r["err"] or "").strip()[-500:], "timeout": r["timeout"],
            "race": race_used, "race_note": note, "data_race": data_race}


def warm_go_cache(cache, use_race=False):
    """2.4: одноразовый прогрев кэша (и race-тулчейна) до прогонов."""
    with tempfile.TemporaryDirectory(prefix="skillwarm_") as td:
        go_module(td, {
            "warm.go": "package warm\n\nfunc One() int { return 1 }\n",
            "warm_test.go": 'package warm\n\nimport "testing"\n\n'
                            'func TestOne(t *testing.T) { if One() != 1 { t.Fatal("1") } }\n'})
        t0 = time.time()
        r = go_test(td, cache, race=use_race, _retry=False)
        return r["ok"], time.time() - t0


# ============================ Извлечение кода (1.7) ============================

FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([A-Za-z0-9_+\-.]*)[^\n]*(?:\n|$)", re.M)
LANG_ALIASES = {"go": {"go", "golang", "go-lang"},
                "html": {"html", "htm", "html+css", "html5", "markup"}}


def fenced_blocks(text):
    out, pos = [], 0
    while True:
        m = FENCE_OPEN.search(text, pos)
        if not m:
            break
        marker, lang = m.group(1), (m.group(2) or "").lower()
        body_start = m.end()
        close = re.compile(r"^[ \t]*%s{%d,}[ \t]*$" % (re.escape(marker[0]), len(marker)), re.M)
        c = close.search(text, body_start)
        if c:
            out.append((lang, text[body_start:c.start()], True)); pos = c.end()
        else:
            out.append((lang, text[body_start:], False)); pos = len(text)
    return out


def _go_trim(code):
    lines = code.splitlines()
    start = next((i for i, l in enumerate(lines) if re.match(r"\s*package\s+\w+", l)), None)
    if start is None:
        return code.strip()
    end = max((i for i, l in enumerate(lines) if l.rstrip() == "}"), default=len(lines) - 1)
    if end < start:
        end = len(lines) - 1
    return "\n".join(lines[start:end + 1]).strip()


def _html_trim(code):
    i = code.find("<")
    if i > 0:
        code = code[i:]
    j = code.rfind(">")
    if j != -1:
        code = code[:j + 1]
    return code.strip()


def _gofmt_ok(code):
    gb = gofmt_bin()
    if not gb:
        return None
    r = run_cmd([gb, "-e"], timeout=30, input_text=code)
    if r["rc"] == 127:
        return None
    return r["rc"] == 0


def _candidates(text, lang):
    blocks = fenced_blocks(text)
    alias = LANG_ALIASES.get(lang, {lang})
    tagged = [b for l, b, c in blocks if l in alias]
    untagged = [b for l, b, c in blocks if not l]
    other = [b for l, b, c in blocks if l and l not in alias]
    cands = []

    def add(body, why):
        body = (body or "").strip("\n")
        if body.strip() and body not in [c[0] for c in cands]:
            cands.append((body, why))

    if tagged:
        add(max(tagged, key=len), "самый длинный ```%s блок" % lang)
        if len(tagged) > 1:
            add("\n\n".join(tagged), "склейка %d блоков %s" % (len(tagged), lang))
    if untagged:
        add(max(untagged, key=len), "самый длинный блок без языка")
        if len(untagged) > 1:
            add("\n\n".join(untagged), "склейка %d блоков без языка" % len(untagged))
    if other:
        add(max(other, key=len), "блок с другой меткой языка")
    if lang == "go":
        m = re.search(r"^[ \t]*package\s+\w+", text, re.M)
        if m:
            add(text[m.start():], "сырой текст от 'package'")
    else:
        m = re.search(r"<!DOCTYPE|<html|<[a-zA-Z]", text, re.I)
        if m:
            add(text[m.start():], "сырой текст от первого тега")
    add(text, "текст как есть")
    return cands


def extract_code_with_diag(text, lang="go", expect_pkg=None, expect_doc=False):
    if not text or not text.strip():
        return "", "пустой ответ", {}
    variants = []
    for body, why in _candidates(text, lang):
        variants.append((body, why))
        trimmed = _go_trim(body) if lang == "go" else _html_trim(body)
        if trimmed and trimmed != body.strip():
            variants.append((trimmed, why + " + обрезка прозы"))

    best, best_key, best_meta = None, -1, {}
    fallback, fallback_meta = None, {}
    for body, why in variants:
        if lang == "go":
            m = re.search(r"^\s*package\s+(\w+)", body, re.M)
            pkg = m.group(1) if m else ""
            has_src = bool(pkg)
            match = bool(expect_pkg) and pkg == expect_pkg
            syntax = _gofmt_ok(body) if has_src else False
            key = (2 if syntax else 0) + (1 if match else 0)
            meta = {"strategy": why, "syntax_ok": syntax, "package": pkg}
            if has_src and fallback is None:
                fallback, fallback_meta = body, meta
        else:
            has_src = bool(re.search(r"<[a-zA-Z!/][^>]*>", body))
            doc_ok = expect_doc and "</html>" in body.lower()
            syntax = has_src
            key = (2 if has_src else 0) + (1 if doc_ok else 0)
            meta = {"strategy": why, "syntax_ok": syntax, "document": doc_ok}
            if has_src and fallback is None:
                fallback, fallback_meta = body, meta
        if key > best_key:
            best, best_key, best_meta = body, key, meta

    if best is not None and best_key >= 2:
        code, meta = best, best_meta
    elif fallback is not None:
        code, meta = fallback, fallback_meta
    else:
        code, meta = variants[0][0], {"strategy": variants[0][1], "syntax_ok": False}

    diag = "извлечено: %s" % meta.get("strategy", "?")
    if lang == "go":
        if meta.get("syntax_ok") is False:
            diag += "; gofmt: синтаксис не разобран"
        elif meta.get("syntax_ok") is None:
            diag += "; gofmt недоступен"
        if expect_pkg and meta.get("package") and meta["package"] != expect_pkg:
            diag += "; package %s вместо %s" % (meta["package"], expect_pkg)
    return code.strip(), diag, meta


def check_response_format(response, expected_type):
    if not response or not response.strip():
        return False, "пустой ответ"
    if expected_type == "go":
        if "```" not in response and "package " not in response:
            return False, "не найден код Go (нет ``` или 'package ')"
    elif expected_type == "html":
        if "```" not in response and "<" not in response:
            return False, "не найден HTML (нет ``` или '<')"
    return True, "OK"


# ============================ HTML: DOM и проверки (1.8) ============================

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
        "param", "source", "track", "wbr"}
OPTIONAL_END = {"p", "li", "td", "th", "tr", "thead", "tbody", "tfoot", "option", "optgroup",
                "dt", "dd", "rt", "rp", "colgroup", "caption", "head", "body", "html"}


class Node:
    def __init__(self, tag, attrs=None):
        self.tag = tag
        self.attrs = {k.lower(): (v or "") for k, v in (attrs or [])}
        self.children, self.parts = [], []

    def text(self):
        out = list(self.parts) + [c.text() for c in self.children]
        return " ".join(x.strip() for x in out if x and x.strip())

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


class DOM(html.parser.HTMLParser):
    def __init__(self, raw):
        super().__init__(convert_charrefs=True)
        self.raw, self.doctype = raw, ""
        self.root = Node("#root"); self.stack = [self.root]
        self.errors = []
        self.feed(raw)
        try:
            self.close()
        except Exception:
            pass
        for n in self.stack[1:]:
            if n.tag not in OPTIONAL_END:
                self.errors.append("не закрыт <%s>" % n.tag)

    def handle_decl(self, d):
        self.doctype = d.lower()

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs); self.stack[-1].children.append(n)
        if tag not in VOID:
            self.stack.append(n)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                for n in self.stack[i + 1:]:
                    if n.tag not in OPTIONAL_END:
                        self.errors.append("не закрыт <%s> (внутри </%s>)" % (n.tag, tag))
                del self.stack[i:]
                return
        self.errors.append("лишний </%s>" % tag)

    def handle_data(self, d):
        self.stack[-1].parts.append(d)

    def all(self, t):
        return [n for n in self.root.walk() if n.tag == t]

    def one(self, t):
        a = self.all(t); return a[0] if a else None

    def by_id(self, i):
        return next((n for n in self.root.walk() if n.attrs.get("id") == i), None)

    def inline_js(self):
        return any(any(k.startswith("on") for k in n.attrs) for n in self.root.walk())

    def css(self):
        txt = "\n".join(n.text() for n in self.all("style"))
        return re.sub(r"/\*.*?\*/", " ", txt, flags=re.DOTALL)

    def inline_css(self):
        return "\n".join(n.attrs.get("style", "") for n in self.root.walk()
                         if n.attrs.get("style"))

    def external(self):
        bad = []
        for n in self.root.walk():
            for k in ("src", "href", "action", "poster", "data", "background"):
                if _is_ext(n.attrs.get(k)):
                    bad.append("%s@%s" % (n.tag, k))
            for k in ("srcset", "imagesrcset"):
                v = n.attrs.get(k) or ""
                for part in v.split(","):
                    url = part.strip().split(" ")[0] if part.strip() else ""
                    if _is_ext(url):
                        bad.append("%s@%s" % (n.tag, k))
        css = self.css() + "\n" + self.inline_css()
        for m in re.finditer(r"url\(\s*['\"]?([^'\")\s]+)", css, re.I):
            if _is_ext(m.group(1)):
                bad.append("css@url")
        for m in re.finditer(r"@import\s+(?:url\(\s*)?['\"]?([^'\")\s;]+)", css, re.I):
            if _is_ext(m.group(1)):
                bad.append("css@import")
        return bad


def _is_ext(u):
    u = (u or "").strip().lower()
    return u.startswith(("http://", "https://", "//"))


def _css(d):
    return d.css()


CHECKS = {
    "doctype": lambda d: "html" in d.doctype,
    "lang": lambda d: bool((d.one("html") or Node("html")).attrs.get("lang")),
    "charset": lambda d: any("utf-8" in (n.attrs.get("charset") or "").lower()
                             for n in d.all("meta")),
    "title": lambda d: bool(d.one("title") and d.one("title").text()),
    "one_h1": lambda d: len(d.all("h1")) == 1,
    "h1_privet": lambda d: len(d.all("h1")) == 1 and "привет" in d.one("h1").text().lower(),
    "well_formed": lambda d: not d.errors,
    "landmarks": lambda d: all(d.one(t) for t in ("header", "nav", "main", "footer")),
    "nav_links": lambda d: bool(d.one("nav")) and len(
        [a for a in d.one("nav").walk() if a.tag == "a" and a.attrs.get("href")]) >= 3,
    "form_post": lambda d: bool(d.one("form")) and
        d.one("form").attrs.get("method", "").lower() == "post" and
        bool(d.one("form").attrs.get("action")),
    "labels_bound": lambda d: len(d.all("label")) >= 2 and all(
        l.attrs.get("for") and d.by_id(l.attrs["for"]) for l in d.all("label")),
    "email_required": lambda d: any(n.attrs.get("type") == "email" and "required" in n.attrs
                                    for n in d.all("input")),
    "submit_button": lambda d: any(n.attrs.get("type") == "submit" for n in d.all("button")),
    "fieldset": lambda d: bool(d.one("fieldset") and d.one("legend") and d.one("legend").text()),
    "no_inline_js": lambda d: not d.inline_js(),
    "caption": lambda d: bool(d.one("caption") and d.one("caption").text()),
    "th_scope": lambda d: len(d.all("th")) >= 3 and all(n.attrs.get("scope") == "col"
                                                      for n in d.all("th")),
    "thead_tbody_tfoot": lambda d: all(d.one(t) for t in ("thead", "tbody", "tfoot")),
    "rows4": lambda d: bool(d.one("tbody")) and len(
        [n for n in d.one("tbody").walk() if n.tag == "tr"]) == 4,
    "cells3": lambda d: bool(d.one("tbody")) and all(
        len([c for c in tr.children if c.tag == "td"]) == 3
        for tr in d.one("tbody").walk() if tr.tag == "tr"),
    "one_table": lambda d: len(d.all("table")) == 1,
    "style_media": lambda d: bool(re.search(r"@media[^{]*max-width", _css(d), re.I)),
    "grid": lambda d: bool(re.search(r"display\s*:\s*grid", _css(d), re.I)),
    "no_external": lambda d: not d.external(),
    "img_alt": lambda d: len(d.all("img")) >= 3 and all((n.attrs.get("alt") or "").strip()
                                                        for n in d.all("img")),
    "cards3": lambda d: len(d.all("article")) + len(d.all("section")) >= 3,
}


def html_checks(dom, names):
    out = {}
    for n in names:
        fn = CHECKS.get(n)
        try:
            out[n] = bool(fn(dom)) if fn else False
        except Exception:
            out[n] = False
    return out

# ============================ Long-context needle (5.1) ============================
NEEDLE_HDR = ("Ниже — длинный список служебных записей. Найди в нём нужный факт и ответь "
              "РОВНО одним значением: без слов, пояснений и лишней пунктуации.\n\n")

_NEEDLE_SENTENCES = [
    "В отчёте за {y} год отдел {d} обработал {n} заявок со средним временем {t} минут.",
    "Сотрудник {e} из офиса {o} завершил проект {p} на {m} рабочих дней раньше срока.",
    "Сервер {s} в регионе {r} принял {q} запросов с p99-задержкой {l} мс.",
    "Клиент {c} приобрёл продукт {x} в количестве {k} единиц на сумму {v} рублей.",
    "Коммит {h} в репозитории {repo} исправил {b} багов и добавил {f} тестов.",
]
_NEEDLE_FACTS = [
    {"fact": "Служебная запись: заказ клиента Иванов И.И. имеет номер ORDER-42-ALPHA.",
     "q": "Какой номер заказа у клиента Иванов И.И.?", "a": "ORDER-42-ALPHA"},
    {"fact": "Служебная запись: проект, закрытый Петровым А.А. 17 марта, имеет код PRJ-ZETA-777.",
     "q": "Какой код проекта закрыл Петров А.А. 17 марта?", "a": "PRJ-ZETA-777"},
    {"fact": "Служебная запись: сервер gamma-eu показал p99-задержку 41 мс.",
     "q": "Какую p99-задержку показал сервер gamma-eu?", "a": "41 мс"},
    {"fact": "Служебная запись: клиент Сидоров С.С. потратил 18430 рублей.",
     "q": "Сколько рублей потратил клиент Сидоров С.С.?", "a": "18430 рублей"},
    {"fact": "Служебная запись: коммит a9f3c1e в репозиторий backend-core добавил 12 тестов.",
     "q": "Какой хэш коммита добавил 12 тестов в репозиторий backend-core?", "a": "a9f3c1e"},
]
_NEEDLE_DEPT = ["аналитики", "продаж", "поддержки", "логистики", "разработки"]
_NEEDLE_OFFICE = ["Москва", "Берлин", "Алматы", "Тбилиси", "Ереван"]
_NEEDLE_REGION = ["eu-west", "us-east", "asia-south", "ru-central"]


def _det_hash(seed, i):
    h = hashlib.sha1(("%s:%d" % (seed, i)).encode()).hexdigest()
    return int(h[:8], 16)


def _needle_sentence(seed, i):
    return _NEEDLE_SENTENCES[i % len(_NEEDLE_SENTENCES)].format(
        y=2015 + (i % 10), d=_NEEDLE_DEPT[i % len(_NEEDLE_DEPT)],
        n=100 + _det_hash(seed, i) % 9000, t=5 + _det_hash(seed, i + 1) % 120,
        e="сотрудник-%d" % (i % 50), o=_NEEDLE_OFFICE[i % len(_NEEDLE_OFFICE)],
        p="PRJ-%s-%d" % (chr(65 + i % 26), 100 + i),
        m=1 + _det_hash(seed, i + 2) % 30,
        s="srv-%s-%d" % (chr(97 + i % 6), i % 9),
        r=_NEEDLE_REGION[i % len(_NEEDLE_REGION)],
        q=1000 + _det_hash(seed, i + 3) % 90000,
        l=10 + _det_hash(seed, i + 4) % 500,
        c="клиент-%d" % (i % 80), x="продукт-%s" % chr(65 + i % 20),
        k=1 + _det_hash(seed, i + 5) % 20, v=100 + _det_hash(seed, i + 6) % 50000,
        h=hashlib.sha1(("%s:%d" % (seed, i)).encode()).hexdigest()[:7],
        repo=["core", "api", "web", "ml"][i % 4],
        b=_det_hash(seed, i + 7) % 15, f=_det_hash(seed, i + 8) % 30)


def tokenize_count(chat, text):
    """Объём в токенах через /tokenize; None — эндпоинт недоступен."""
    try:
        d = http_json(chat.base + "/tokenize", {"content": text}, timeout=60)
    except Exception:
        return None
    toks = d.get("tokens")
    if isinstance(toks, list):
        return len(toks)
    for k in ("n_tokens", "count"):
        if isinstance(d.get(k), int):
            return int(d[k])
    return None


def build_filler(target_tokens, seed="needle", tokenize_fn=None, block=32):
    """Детерминированный filler. /tokenize — один вызов на блок, не на предложение."""
    target = max(64, int(target_tokens))

    def ntok(text):
        n = tokenize_fn(text) if tokenize_fn else None
        return int(n) if n else max(1, len(text) // 4)

    parts, total, i = [], 0, 0
    while i < 20000:
        chunk = [_needle_sentence(seed, i + j) for j in range(block)]
        n = ntok(" ".join(chunk))
        if total + n >= target:
            for s in chunk:                      # добор по предложениям
                sn = ntok(s)
                if total + sn > target:
                    break
                parts.append(s); total += sn
            break
        parts.extend(chunk); total += n; i += block
    return " ".join(parts), total


def build_needle_payload(filler, fact_text, insert_pos=0.5):
    words = filler.split()
    if not words:
        return fact_text
    pos = max(0, min(len(words), int(len(words) * float(insert_pos))))
    words.insert(pos, fact_text)
    return " ".join(words)


def _needle_norm(s):
    s = (s or "").strip().strip("\"'`«»“”„").strip()
    s = s.replace("ё", "е").replace("Ё", "Е").lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;,!:")


def _needle_eq(got, want):
    g, w = _needle_norm(got), _needle_norm(want)
    return bool(g) and (g == w or g.replace(" ", "") == w.replace(" ", ""))


NEEDLE_TASKS = [
    {"id": "needle_4k", "cat": "needle", "difficulty": "easy", "quick": True,
     "target_tokens": 4000, "pos": 0.5, "fact": 0, "max_tokens": 64},
    {"id": "needle_8k", "cat": "needle", "difficulty": "medium",
     "target_tokens": 8000, "pos": 0.5, "fact": 2, "max_tokens": 64},
    {"id": "needle_16k", "cat": "needle", "difficulty": "hard",
     "target_tokens": 16000, "pos": 0.7, "fact": 4, "max_tokens": 64},
]


def run_needle_task(chat, task, cfg, workroot):
    """Filler по ctx из srv.kv, вставленный факт, точное извлечение.
    TTFT/tok/s берутся с ТОГО ЖЕ глубокого запроса (stream), без второго прогона."""
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = int(getattr(cfg, "ctx_tokens", 0) or 0)
    target = int(task["target_tokens"])
    reserve = int(task["max_tokens"]) + 256          # шаблон чата + генерация
    note = ""
    if ctx:
        budget = max(0, ctx - reserve)
        if target > budget:
            if budget < target * 0.5:
                return base_result(task, status="skip",
                                   detail="ctx/слот %d мал для %d токенов" % (ctx, target))
            note = " [объём %d→%d под ctx %d]" % (target, budget, ctx)
            target = budget
    tok_fn = (lambda s: tokenize_count(chat, s)) if tokenize_count(chat, "проба") else None
    filler, approx = build_filler(target, seed=task["id"], tokenize_fn=tok_fn)
    fact = _NEEDLE_FACTS[int(task.get("fact", 0)) % len(_NEEDLE_FACTS)]
    payload = build_needle_payload(filler, fact["fact"], insert_pos=task.get("pos", 0.5))
    user = NEEDLE_HDR + payload + "\n\nВопрос: " + fact["q"]
    depth = tokenize_count(chat, user) or approx
    try:
        s = stream_ask(chat, [{"role": "user", "content": user}], task["max_tokens"], cfg,
                       timeout=cfg.req_timeout_max)
    except ChatError as e:
        return infra_result(task, e)
    src = (s.get("text") or "").strip()
    ok = _needle_eq(src, fact["a"])
    ttft_d, tps_d = s.get("ttft"), s.get("tps")
    ptok = s.get("prompt_tokens") or depth
    pp_d = (float(ptok) / ttft_d) if (ttft_d and ptok) else None
    detail = "ответ='%s' | ждали '%s' | %s ток., TTFT %s%s" % (
        src[:60], fact["a"], ptok, ttft(ttft_d), note)
    if not ok:
        LOG.fail("needle %s: '%s' != '%s'" % (task["id"], src[:80], fact["a"]))
    out = base_result(task, ok=ok, score=1.0 if ok else 0.0, detail=detail,
                      checks={"exact_match": ok},
                      needle_answer=fact["a"], given_answer=src[:200],
                      actual_tokens=ptok, target_tokens=target, filler_tokens=approx,
                      ctx_tokens=ctx, tps_at_depth=tps_d, ttft_at_depth=ttft_d,
                      pp_at_depth=pp_d, elapsed=time.time() - t0,
                      finish=s.get("finish"), usage=s.get("usage") or {},
                      truncated=s.get("finish") == "length", response=src[:2000])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "needle", "prompt": user,
        "expected": fact["a"], "answer": src, "ok": ok, "depth_tokens": ptok,
        "target_tokens": target, "ttft_s": ttft_d, "tps": tps_d,
        "usage": s.get("usage") or {}})
    return out

# ============================ Structured output (5.2) ============================
def _js_type_ok(value, t):
    if t == "string":  return isinstance(value, str)
    if t == "number":  return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "integer":
        if isinstance(value, bool): return False
        if isinstance(value, int): return True
        return isinstance(value, float) and float(value).is_integer()
    if t == "boolean": return isinstance(value, bool)
    if t == "array":   return isinstance(value, list)
    if t == "object":  return isinstance(value, dict)
    if t == "null":    return value is None
    return True


def validate_json_schema(obj, schema):
    """stdlib-валидатор подмножества JSON Schema. Возвращает (ok, errors)."""
    errs = []

    def walk(v, sch, path):
        if sch is True or sch == {}:
            return
        if sch is False:
            errs.append("%s: запрещено схемой" % path); return
        if not isinstance(sch, dict):
            return
        if "const" in sch and v != sch["const"]:
            errs.append("%s: %r != const %r" % (path, v, sch["const"]))
        if "enum" in sch and v not in sch["enum"]:
            errs.append("%s: %r вне enum %r" % (path, v, sch["enum"]))
        t = sch.get("type")
        types = t if isinstance(t, list) else ([t] if t else [])
        if types and not any(_js_type_ok(v, tt) for tt in types):
            errs.append("%s: ожидался %s, получен %s" % (path, "|".join(types), type(v).__name__))
            return
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if "minimum" in sch and v < sch["minimum"]:
                errs.append("%s: %r < minimum %r" % (path, v, sch["minimum"]))
            if "maximum" in sch and v > sch["maximum"]:
                errs.append("%s: %r > maximum %r" % (path, v, sch["maximum"]))
            if "exclusiveMinimum" in sch and v <= sch["exclusiveMinimum"]:
                errs.append("%s: %r <= exclusiveMinimum" % (path, v))
            if "exclusiveMaximum" in sch and v >= sch["exclusiveMaximum"]:
                errs.append("%s: %r >= exclusiveMaximum" % (path, v))
        if isinstance(v, str):
            if "minLength" in sch and len(v) < sch["minLength"]:
                errs.append("%s: короче %d" % (path, sch["minLength"]))
            if "maxLength" in sch and len(v) > sch["maxLength"]:
                errs.append("%s: длиннее %d" % (path, sch["maxLength"]))
            if "pattern" in sch:
                try:
                    if not re.search(sch["pattern"], v):
                        errs.append("%s: %r не соответствует pattern" % (path, v))
                except re.error:
                    pass
        if isinstance(v, dict):
            for k in sch.get("required", []):
                if k not in v:
                    errs.append("%s: нет обязательного поля '%s'" % (path, k))
            props = sch.get("properties") or {}
            addl = sch.get("additionalProperties", True)
            for k, vv in v.items():
                if k in props:
                    walk(vv, props[k], "%s.%s" % (path, k))
                elif addl is False:
                    errs.append("%s: лишнее поле '%s'" % (path, k))
                elif isinstance(addl, dict):
                    walk(vv, addl, "%s.%s" % (path, k))
        if isinstance(v, list):
            it = sch.get("items")
            if isinstance(it, list):
                for i, vv in enumerate(v):
                    if i < len(it):
                        walk(vv, it[i], "%s[%d]" % (path, i))
            elif it is not None:
                for i, vv in enumerate(v):
                    walk(vv, it, "%s[%d]" % (path, i))
            if "minItems" in sch and len(v) < sch["minItems"]:
                errs.append("%s: массив короче %d" % (path, sch["minItems"]))
            if "maxItems" in sch and len(v) > sch["maxItems"]:
                errs.append("%s: массив длиннее %d" % (path, sch["maxItems"]))
            if sch.get("uniqueItems"):
                seen = []
                for vv in v:
                    if vv in seen:
                        errs.append("%s: элементы не уникальны" % path); break
                    seen.append(vv)
        for sub in sch.get("allOf") or []:
            walk(v, sub, path)
        if sch.get("anyOf"):
            if not any(validate_json_schema(v, sub)[0] for sub in sch["anyOf"]):
                errs.append("%s: не подходит ни под один anyOf" % path)
        if sch.get("oneOf"):
            n = sum(1 for sub in sch["oneOf"] if validate_json_schema(v, sub)[0])
            if n != 1:
                errs.append("%s: oneOf совпал %d раз" % (path, n))

    walk(obj, schema, "$")
    return (not errs), errs


def _extract_json(text):
    """Первый разборный JSON-объект/массив: сырой текст, fence или prose вокруг."""
    t = (text or "").strip()
    if not t:
        return None
    try:
        return json.loads(t)
    except Exception:
        pass
    m = re.search(r"```(?:json)?[ \t]*\n?(.*?)```", t, re.S | re.I)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            t = m.group(1).strip()
    for i, c in enumerate(t):
        if c not in "{[":
            continue
        close = "}" if c == "{" else "]"
        depth, instr, esc = 0, False, False
        for j in range(i, len(t)):
            ch = t[j]
            if instr:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': instr = False
                continue
            if ch == '"': instr = True
            elif ch == c: depth += 1
            elif ch == close:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[i:j + 1])
                    except Exception:
                        break
    return None


def feature_supports_structured(chat, cfg=None):
    """Один пробный запрос на модель: сервер должен принять json_schema и выдать валидный JSON."""
    cached = getattr(chat, "_struct_ok", None)
    if cached is not None:
        return cached
    if cfg is not None and not getattr(cfg, "struct_detect", True):
        chat._struct_ok = True
        return True
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"], "additionalProperties": False}
    rf = {"type": "json_schema",
          "json_schema": {"name": "probe", "strict": True, "schema": schema}}
    ok = False
    try:
        d = http_json(chat.url, {"model": chat.model,
                                 "messages": [{"role": "user", "content": 'Верни JSON {"ok": true}'}],
                                 "response_format": rf, "max_tokens": 32,
                                 "temperature": 0.0, "seed": chat.seed, "stream": False},
                      timeout=60)
        src = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        obj = _extract_json(src)
        ok = obj is not None and validate_json_schema(obj, schema)[0]
    except Exception as e:
        LOG.warn("struct: json_schema не принят сервером (%s)" % str(e)[:80])
    chat._struct_ok = bool(ok)
    if not ok:
        LOG.warn("struct: response_format=json_schema не поддержан — категория будет пропущена")
    return chat._struct_ok


def _struct_list_values(obj):
    top = obj.get("top") if isinstance(obj, dict) else None
    want = [{"word": "дом", "count": 3}, {"word": "сад", "count": 2}, {"word": "лес", "count": 1}]
    return {"values": top == want}


STRUCT_TASKS = [
    {"id": "struct_person", "cat": "struct", "difficulty": "easy", "quick": True,
     "max_tokens": 256,
     "prompt": ("Извлеки данные о человеке из текста: 'Меня зовут Анна, мне 32 года, "
                "я живу в Москве и работаю инженером.' Ответ — строго по схеме."),
     "schema": {"type": "object",
                "properties": {"name": {"type": "string"},
                               "age": {"type": "integer", "minimum": 0, "maximum": 150},
                               "city": {"type": "string"},
                               "role": {"type": "string"}},
                "required": ["name", "age", "city", "role"], "additionalProperties": False},
     "checks": {"name": "Анна", "age": 32, "city": "Москва", "role": "инженер"}},
    {"id": "struct_metrics", "cat": "struct", "difficulty": "medium", "max_tokens": 400,
     "prompt": ("Посчитай метрики по отчёту: 'alpha: 200, 1200B; bravo: 503, 300B; "
                "alpha: 500, 800B; charlie: 200, 1500B; bravo: 200, 900B'. "
                "total_bytes — сумма байт, n_errors — число статусов >= 500, "
                "top_host — хост с наибольшей суммой байт. Ответ — строго по схеме."),
     "schema": {"type": "object",
                "properties": {"total_bytes": {"type": "integer", "minimum": 0},
                               "n_errors": {"type": "integer", "minimum": 0},
                               "top_host": {"type": "string"}},
                "required": ["total_bytes", "n_errors", "top_host"],
                "additionalProperties": False},
     "checks": {"total_bytes": 4700, "n_errors": 2, "top_host": "alpha"}},
    {"id": "struct_list", "cat": "struct", "difficulty": "hard", "max_tokens": 600,
     "prompt": ('Строка: "дом дом дом сад сад лес". Посчитай частоты слов и верни top — '
                "ровно три объекта {word, count}, отсортированных по убыванию count. "
                "Ответ — строго по схеме."),
     "schema": {"type": "object",
                "properties": {"top": {"type": "array", "minItems": 3, "maxItems": 3,
                                       "items": {"type": "object",
                                                 "properties": {"word": {"type": "string"},
                                                                "count": {"type": "integer",
                                                                          "minimum": 1}},
                                                 "required": ["word", "count"],
                                                 "additionalProperties": False}}},
                "required": ["top"], "additionalProperties": False},
     "expect": _struct_list_values},
]


def run_struct_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    if not feature_supports_structured(chat, cfg):
        return base_result(task, status="skip", detail="сервер без response_format=json_schema")
    t0 = time.time()
    schema = task["schema"]
    rf = {"type": "json_schema",
          "json_schema": {"name": task["id"], "strict": True, "schema": schema}}
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg, response_format=rf)
    except ChatError as e:
        return infra_result(task, e)
    src = (r.get("content") or "").strip()
    common = {"elapsed": time.time() - t0, "finish": r.get("finish"), "usage": r.get("usage"),
              "truncated": meta["truncated"], "attempts": meta["attempts"],
              "token_budget": meta["budget"], "response": src[:4000]}
    if not src:
        return base_result(task, status="empty_content", detail="пустой ответ",
                           checks={"parse": False, "schema": False, "values": False}, **common)
    obj = _extract_json(src)
    if obj is None:
        LOG.fail("struct %s: JSON не разобран" % task["id"])
        return base_result(task, ok=False, score=0.0, detail="JSON не разобран",
                           checks={"parse": False, "schema": False, "values": False}, **common)
    ok_schema, errs = validate_json_schema(obj, schema)
    if task.get("expect"):
        val_checks = {k: bool(v) for k, v in (task["expect"](obj) or {}).items()}
    else:
        val_checks = {k: (obj.get(k) == v) for k, v in (task.get("checks") or {}).items()}
    ok_vals = all(val_checks.values()) if val_checks else True
    ok = ok_schema and ok_vals
    score = 0.4 + (0.3 if ok_schema else 0.0) + (0.3 if ok_vals else 0.0)
    detail = "schema=%s values=%s" % ("ok" if ok_schema else "FAIL",
                                      "ok" if ok_vals else "FAIL")
    if errs:
        detail += " | " + "; ".join(errs[:3])
    if not ok:
        LOG.fail("struct %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=score, detail=detail,
                      checks={"parse": True, "schema": ok_schema, "values": ok_vals, **val_checks},
                      parsed=obj, schema_errors=errs[:10], **common)
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "struct", "prompt": task["prompt"], "schema": schema,
        "response": src, "parsed": obj, "schema_errors": errs, "checks": out["checks"]})
    return out

# ============================ Function-calling (5.3) ============================
# Одноходовые промпты, требующие конкретный tool_call. Грейд: имя + аргументы.
# Метрики: valid_call_rate (доля корректных вызовов) и arg_accuracy (сходство аргументов).

TOOLS_FC_SCHEMA = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Получить прогноз погоды для города.",
        "parameters": {"type": "object",
            "properties": {
                "city": {"type": "string"},
                "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "units"]}}},
    {"type": "function", "function": {
        "name": "search_flights",
        "description": "Поиск рейсов.",
        "parameters": {"type": "object",
            "properties": {
                "from": {"type": "string"}, "to": {"type": "string"},
                "date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                "passengers": {"type": "integer", "minimum": 1}},
            "required": ["from", "to", "date", "passengers"]}}},
    {"type": "function", "function": {
        "name": "create_reminder",
        "description": "Создать напоминание.",
        "parameters": {"type": "object",
            "properties": {
                "text": {"type": "string"},
                "at":   {"type": "string", "description": "ISO-8601 datetime"}},
            "required": ["text", "at"]}}},
]

TOOLS_FC_TASKS = [
    {"id": "fc_weather", "cat": "tools", "difficulty": "easy", "quick": True, "max_tokens": 160,
     "prompt": "Какая сейчас погода в Казани в градусах Цельсия? Вызови подходящий инструмент.",
     "want_tool": "get_weather", "want_args": {"city": "Казань", "units": "celsius"},
     "schema_idx": 0},
    {"id": "fc_flights", "cat": "tools", "difficulty": "medium", "max_tokens": 192,
     "prompt": "Найди рейсы из Москвы в Ереван на 2026-12-15 для 2 пассажиров. Вызови инструмент.",
     "want_tool": "search_flights",
     "want_args": {"from": "Москва", "to": "Ереван", "date": "2026-12-15", "passengers": 2},
     "schema_idx": 1},
    {"id": "fc_remind", "cat": "tools", "difficulty": "medium", "max_tokens": 192,
     "prompt": "Поставь напоминание 'позвонить маме' на 2026-12-02T10:00:00. Вызови инструмент.",
     "want_tool": "create_reminder",
     "want_args": {"text": "позвонить маме", "at": "2026-12-02T10:00:00"},
     "schema_idx": 2},
]

_FC_ALIASES = {"казань": "kazan", "москва": "moscow", "ереван": "yerevan",
               "c": "celsius", "°c": "celsius", "metric": "celsius", "цельсий": "celsius",
               "f": "fahrenheit", "°f": "fahrenheit", "imperial": "fahrenheit"}


def _fc_norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = re.sub(r"\s+", " ", v.strip().strip("\"'`").replace("ё", "е").lower())
        if s in _FC_ALIASES:
            return _FC_ALIASES[s]
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return float(s)
        m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})[t ](\d{2}:\d{2})(:\d{2})?(\.\d+)?"
                         r"(z|[+-]\d{2}:?\d{2})?", s)
        if m:
            return "%sT%s" % (m.group(1), m.group(2))
        return s
    return v


def _arg_similarity(got, want):
    """Семантическая точность аргументов: доля совпавших ключей (лишние — штраф)."""
    if not isinstance(got, dict) or not isinstance(want, dict):
        return 0.0
    keys = set(got) | set(want)
    if not keys:
        return 1.0
    hit = sum(1 for k in keys
              if k in got and k in want and _fc_norm(got[k]) == _fc_norm(want[k]))
    return hit / len(keys)


def run_tools_task(chat, task, cfg, workroot):
    """Одноходовой function-calling: имя + аргументы, отдельно от агентного цикла."""
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tools = TOOLS_FC_SCHEMA                       # все три — модель должна выбрать нужную
    known = {t["function"]["name"]: t["function"] for t in tools}
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg, tools=tools)
    except ChatError as e:
        return infra_result(task, e)
    common = {"elapsed": time.time() - t0, "finish": r.get("finish"), "usage": r.get("usage"),
              "truncated": meta["truncated"], "attempts": meta["attempts"],
              "response": (r.get("content") or "")[:2000]}
    calls = r.get("tool_calls") or []
    if not calls:
        LOG.fail("tools %s: модель не вызвала инструмент" % task["id"])
        out = base_result(task, ok=False, score=0.0, detail="нет tool_calls",
                          checks={"call": False, "single": False, "parse": False,
                                  "schema": False, "name": False, "args": False},
                          valid_call=False, arg_accuracy=0.0, got_tool="", got_args={},
                          want_tool=task["want_tool"], want_args=task["want_args"], **common)
        out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
            "task": task["id"], "cat": "tools", "prompt": task["prompt"],
            "tools": tools, "response": r.get("content") or "", "tool_calls": []})
        return out
    f = calls[0].get("function") or {}
    got_name = f.get("name") or ""
    raw = f.get("arguments")
    parse_ok, parsed = True, {}
    try:
        parsed = json.loads(raw or "{}")
        if not isinstance(parsed, dict):
            parse_ok, parsed = False, {}
    except Exception:
        parse_ok = False
    fn = known.get(got_name)
    schema_ok = bool(fn) and parse_ok and validate_json_schema(
        parsed, (fn or {}).get("parameters") or {})[0]
    single = len(calls) == 1
    name_ok = got_name == task["want_tool"]
    arg_acc = _arg_similarity(parsed, task["want_args"]) if parse_ok else 0.0
    args_ok = parse_ok and arg_acc >= 1.0
    valid_call = single and parse_ok and schema_ok and name_ok
    ok = valid_call and args_ok
    checks = {"call": True, "single": single, "parse": parse_ok,
              "schema": schema_ok, "name": name_ok, "args": args_ok}
    score = (0.1 + 0.1 * single + 0.1 * parse_ok + 0.2 * schema_ok
             + 0.3 * name_ok + 0.2 * arg_acc)
    detail = "tool=%s (ждали %s), args %.0f%%" % (
        got_name or "–", task["want_tool"], 100 * arg_acc)
    if not parse_ok:
        detail += "; arguments не JSON-объект"
    if not schema_ok:
        detail += "; schema FAIL"
    if not single:
        detail += "; вызовов %d" % len(calls)
    if not ok:
        LOG.fail("tools %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=score, detail=detail, checks=checks,
                      valid_call=valid_call, arg_accuracy=arg_acc,
                      got_tool=got_name, got_args=parsed,
                      want_tool=task["want_tool"], want_args=task["want_args"], **common)
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "tools", "prompt": task["prompt"],
        "tools": tools, "response": r.get("content") or "", "tool_calls": calls,
        "got_tool": got_name, "got_args": parsed,
        "want_tool": task["want_tool"], "want_args": task["want_args"],
        "checks": checks, "arg_accuracy": arg_acc})
    return out

# ============================ Задания: Go ============================

GO_HDR = ("Ты пишешь код на Go. Верни ТОЛЬКО исходный файл целиком, без пояснений и без "
          "обрамления backtick. Пакет: package skill. Только стандартная библиотека. "
          "Код должен компилироваться.\n")

GO_TASKS = [
    {"id": "go_hello", "cat": "go", "difficulty": "easy", "quick": True, "max_tokens": 400,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func Five() int, которая возвращает число 5.
         Файл должен содержать только package skill и эту функцию."""),
     "tests": textwrap.dedent("""\
         package skill_test

         import (
             "testing"
             skill "skillbench"
         )

         func TestFive(t *testing.T) {
             if got := skill.Five(); got != 5 {
                 t.Fatalf("Five() = %d, want 5", got)
             }
         }
         """)},
    {"id": "go_durations_simple", "cat": "go", "difficulty": "medium", "max_tokens": 1000,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func SumSeconds(spec string) (int, error).
         spec — длительности Go через запятую, например "1h30m,45s". Пробелы игнорируются.
         Пустая строка даёт (0, nil). Возвращается сумма целых секунд."""),
     "tests": textwrap.dedent("""\
         package skill_test

         import (
             "testing"
             skill "skillbench"
         )

         func TestBasic(t *testing.T) {
             if v, e := skill.SumSeconds("1h30m,45s"); e != nil || v != 5445 { t.Fatalf("%d %v", v, e) }
         }
         func TestEmpty(t *testing.T) {
             if v, e := skill.SumSeconds(""); e != nil || v != 0 { t.Fatalf("%d %v", v, e) }
         }
         func TestSpaces(t *testing.T) {
             if v, e := skill.SumSeconds(" 1m , 30s "); e != nil || v != 90 { t.Fatalf("%d %v", v, e) }
         }
         """)},
    {"id": "go_topk", "cat": "go", "difficulty": "medium", "max_tokens": 1400,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func TopK(counts map[string]int, k int) []string.
         Ключи по убыванию значения, при равных значениях — по возрастанию ключа.
         k <= 0 даёт пустой срез; k больше числа ключей — все ключи. Map менять нельзя."""),
     "tests": textwrap.dedent("""\
         package skill_test

         import (
             "reflect"
             "testing"
             skill "skillbench"
         )

         func TestOrder(t *testing.T) {
             got := skill.TopK(map[string]int{"a":3,"b":5,"c":5,"d":1}, 3)
             if !reflect.DeepEqual(got, []string{"b","c","a"}) { t.Fatalf("%v", got) }
         }
         func TestZero(t *testing.T) {
             if len(skill.TopK(map[string]int{"a":1}, 0)) != 0 { t.Fatal("k=0") }
         }
         func TestOver(t *testing.T) {
             if !reflect.DeepEqual(skill.TopK(map[string]int{"z":1,"y":2}, 10), []string{"y","z"}) { t.Fatal("over") }
         }
         func TestNoMutate(t *testing.T) {
             m := map[string]int{"a":1,"b":2}; skill.TopK(m, 1)
             if len(m) != 2 || m["a"] != 1 { t.Fatal("mutated") }
         }
         """)},
    {"id": "go_fix_median", "cat": "go", "difficulty": "medium", "max_tokens": 1400,
     "prompt": GO_HDR + textwrap.dedent("""\
         Исправь функцию и верни файл целиком (package skill). Требования: пустой срез даёт 0;
         чётная длина — среднее двух центральных; входной срез изменяться НЕ должен.
         func Median(xs []int) float64 {
             if len(xs) == 0 { return 0 }
             sort.Ints(xs)
             n := len(xs)
             if n%2 == 1 { return float64(xs[n/2]) }
             return float64(xs[n/2] + xs[n/2+1]) / 2
         }"""),
     "tests": textwrap.dedent("""\
         package skill_test

         import (
             "reflect"
             "testing"
             skill "skillbench"
         )

         func TestOdd(t *testing.T)  { if skill.Median([]int{5,1,3}) != 3 { t.Fatal("odd") } }
         func TestEven(t *testing.T) { if skill.Median([]int{4,1,3,2}) != 2.5 { t.Fatal("even") } }
         func TestEmpty(t *testing.T){ if skill.Median(nil) != 0 { t.Fatal("empty") } }
         func TestTwo(t *testing.T)  { if skill.Median([]int{10,2}) != 6 { t.Fatal("two") } }
         func TestNoMutate(t *testing.T) {
             in := []int{9,1,5}; skill.Median(in)
             if !reflect.DeepEqual(in, []int{9,1,5}) { t.Fatalf("%v", in) }
         }
         """)},
    {"id": "go_handler", "cat": "go", "difficulty": "hard", "max_tokens": 1800, "race": True,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func NewCounterHandler() http.Handler.
         POST /inc увеличивает счётчик на 1 и отвечает 200; GET /count отдаёт JSON {"count":N};
         остальные пути и методы — 404. Счётчик начинается с 0 и безопасен при параллельных запросах."""),
     "tests": textwrap.dedent("""\
         package skill_test

         import (
             "encoding/json"
             "net/http"
             "net/http/httptest"
             "sync"
             "testing"
             skill "skillbench"
         )

         func do(h http.Handler, m, p string) *httptest.ResponseRecorder {
             w := httptest.NewRecorder(); h.ServeHTTP(w, httptest.NewRequest(m, p, nil)); return w
         }
         func count(t *testing.T, h http.Handler) int {
             var v struct{ Count int `json:"count"` }
             if e := json.Unmarshal(do(h, "GET", "/count").Body.Bytes(), &v); e != nil { t.Fatal(e) }
             return v.Count
         }
         func TestInc(t *testing.T) {
             h := skill.NewCounterHandler()
             if w := do(h, "POST", "/inc"); w.Code != 200 { t.Fatalf("code %d", w.Code) }
             if c := count(t, h); c != 1 { t.Fatalf("count %d", c) }
         }
         func TestZero(t *testing.T) {
             if c := count(t, skill.NewCounterHandler()); c != 0 { t.Fatalf("%d", c) }
         }
         func Test404(t *testing.T) {
             h := skill.NewCounterHandler()
             if do(h, "GET", "/inc").Code != 404 || do(h, "POST", "/x").Code != 404 { t.Fatal("404") }
         }
         func TestConcurrent(t *testing.T) {
             h := skill.NewCounterHandler(); var wg sync.WaitGroup
             const n = 300
             for i := 0; i < n; i++ { wg.Add(1); go func(){ defer wg.Done(); do(h, "POST", "/inc") }() }
             wg.Wait()
             if c := count(t, h); c != n { t.Fatalf("count %d, want %d", c, n) }
         }
         func TestConcurrentReadWrite(t *testing.T) {
             h := skill.NewCounterHandler(); var wg sync.WaitGroup
             for i := 0; i < 100; i++ { wg.Add(1); go func(){ defer wg.Done(); do(h, "POST", "/inc") }() }
             for i := 0; i < 50; i++ { wg.Add(1); go func(){ defer wg.Done(); do(h, "GET", "/count") }() }
             wg.Wait()
             if c := count(t, h); c != 100 { t.Fatalf("count %d", c) }
         }
         """)},
    {"id": "go_durations_full", "cat": "go", "difficulty": "hard", "max_tokens": 1600,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func SumSeconds(spec string) (int, error).
         spec — длительности Go через запятую, например "1h30m,45s,2m"; пробелы игнорируются.
         Пустая строка даёт (0, nil). Возвращается сумма целых секунд (дробные отбрасываются).
         Любая некорректная длительность — ненулевая ошибка."""),
     "tests": textwrap.dedent("""\
         package skill_test

         import (
             "testing"
             skill "skillbench"
         )

         func TestBasic(t *testing.T) {
             if v, e := skill.SumSeconds("1h30m,45s,2m"); e != nil || v != 5565 { t.Fatalf("%d %v", v, e) }
         }
         func TestEmpty(t *testing.T) {
             if v, e := skill.SumSeconds(""); e != nil || v != 0 { t.Fatalf("%d %v", v, e) }
         }
         func TestSpaces(t *testing.T) {
             if v, e := skill.SumSeconds(" 1m , 30s "); e != nil || v != 90 { t.Fatalf("%d %v", v, e) }
         }
         func TestFraction(t *testing.T) {
             if v, e := skill.SumSeconds("1500ms,2s"); e != nil || v != 3 { t.Fatalf("%d %v", v, e) }
         }
         func TestBad(t *testing.T) { if _, e := skill.SumSeconds("1h,oops"); e == nil { t.Fatal("want err") } }
         """)},
]

# ============================ Задания: HTML ============================

HTML_DOC_HDR = ("Ты верстаешь HTML. Верни ТОЛЬКО один HTML-документ целиком "
                "(от <!DOCTYPE html> до </html>), без пояснений и без обрамления backtick. "
                "Все теги должны быть корректно закрыты. Никаких внешних ресурсов "
                "(http/https, //, url() в CSS) и on*-атрибутов.\n")
HTML_FRAG_HDR = ("Ты верстаешь HTML. Верни ТОЛЬКО запрошенный фрагмент разметки, без обёртки "
                 "<html>/<head>/<body>, без пояснений и без обрамления backtick. "
                 "Никаких внешних ресурсов и on*-атрибутов.\n")

HTML_TASKS = [
    {"id": "html_h1", "cat": "html", "difficulty": "easy", "quick": True, "max_tokens": 300,
     "fragment": True,
     "prompt": HTML_FRAG_HDR + 'Верни один тег <h1> с текстом "Привет".',
     "checks": ["one_h1", "h1_privet"]},
    {"id": "html_semantic", "cat": "html", "difficulty": "medium", "max_tokens": 1600,
     "prompt": HTML_DOC_HDR + textwrap.dedent("""\
         Каркас русскоязычного сайта: DOCTYPE html; <html lang="ru">; <meta charset="utf-8">;
         непустой <title>; ровно один <h1>; семантические <header>, <nav>, <main>, <footer>;
         внутри <nav> минимум три ссылки <a href="...">."""),
     "checks": ["doctype", "lang", "charset", "title", "one_h1", "landmarks", "nav_links",
                "well_formed"]},
    {"id": "html_form", "cat": "html", "difficulty": "medium", "max_tokens": 1800,
     "prompt": HTML_DOC_HDR + textwrap.dedent("""\
         Доступная форма регистрации: <form method="post" action="/signup">; <fieldset> с <legend>;
         минимум два <label for="...">, каждый связан с существующим id; поле type="email" с required;
         кнопка <button type="submit">."""),
     "checks": ["form_post", "fieldset", "labels_bound", "email_required", "submit_button",
                "no_inline_js", "well_formed"]},
    {"id": "html_table", "cat": "html", "difficulty": "medium", "max_tokens": 1800,
     "prompt": HTML_DOC_HDR + textwrap.dedent("""\
         Таблица отчёта: одна <table>; <tbody> ровно с четырьмя <tr>, в каждой ровно три <td>.
         Без вложенных таблиц."""),
     "checks": ["one_table", "rows4", "cells3", "well_formed"]},
    {"id": "html_cards", "cat": "html", "difficulty": "hard", "max_tokens": 2200,
     "prompt": HTML_DOC_HDR + textwrap.dedent("""\
         Адаптивная сетка карточек: <html lang="ru">; встроенный <style> с display: grid и
         правилом @media (max-width: 600px); минимум три <article>; минимум три <img> с непустым alt
         (data: URI или относительные пути). Внешних ресурсов и on*-атрибутов нет."""),
     "checks": ["lang", "style_media", "grid", "cards3", "img_alt", "no_external",
                "no_inline_js", "well_formed"]},
]


# ============================ Песочница и агент ============================

class SandboxError(Exception):
    pass


class Sandbox:
    VERBS = {"test", "build", "vet", "fmt", "run", "list"}
    BAD = ("-exec", "-toolexec", "-modfile", "-overlay", "-gcflags", "-ldflags")

    def __init__(self, root, cache, allow_go=True, max_out=6000, max_write=200000,
                 allow_sh=False, shim=None):
        self.root = Path(root).resolve(); self.cache = Path(cache)
        self.allow_go = allow_go and bool(go_bin())
        self.max_out, self.max_write, self.calls = max_out, max_write, []
        self.allow_sh = bool(allow_sh and shim)
        self.shim = str(shim) if shim else None
        self.sh_cmds = []

    def _path(self, rel):
        rel = (rel or ".").strip()
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise SandboxError("путь вне песочницы: %s" % rel)
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise SandboxError("путь вне песочницы: %s" % rel)
        return p

    def _clip(self, s):
        s = s if isinstance(s, str) else str(s)
        return s if len(s) <= self.max_out else s[:self.max_out] + "\n...[обрезано]"

    def list_dir(self, path="."):
        p = self._path(path)
        if not p.is_dir():
            raise SandboxError("не каталог: %s" % path)
        items = ["%s%s" % (c.name, "/" if c.is_dir() else " (%d B)" % c.stat().st_size)
                 for c in sorted(p.iterdir()) if not c.name.startswith(".")]
        return self._clip("\n".join(items) or "(пусто)")

    def read_file(self, path):
        p = self._path(path)
        if not p.is_file():
            raise SandboxError("нет файла: %s" % path)
        return self._clip(p.read_text(encoding="utf-8", errors="replace"))

    def write_file(self, path, content):
        if not isinstance(content, str):
            raise SandboxError("content должен быть строкой")
        if len(content) > self.max_write:
            raise SandboxError("слишком большой файл")
        p = self._path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return "записано %d байт в %s" % (len(content.encode()), path)

    def run_go(self, args):
        if not self.allow_go:
            raise SandboxError("go недоступен в этом задании")
        if isinstance(args, str):
            args = shlex.split(args)
        if not isinstance(args, list) or not args:
            raise SandboxError("args — непустой массив")
        args = [str(a) for a in args]
        if args[0] not in self.VERBS:
            raise SandboxError("разрешены только go %s" % "|".join(sorted(self.VERBS)))
        if any(a.split("=")[0] in self.BAD for a in args):
            raise SandboxError("запрещённый флаг")
        argv = [go_bin()] + args
        if args[0] == "test" and "-count=1" not in args:
            argv += ["-count=1"]
        r = run_cmd(argv, cwd=self.root, timeout=120, extra_env=go_env(self.root, self.cache))
        return self._clip("rc=%d\n%s" % (r["rc"], (r["out"] + "\n" + r["err"]).strip()[-4000:]))

    def run_sh(self, command):
        """Model-generated shell через safe_sh: allow-list + PATH-шим + rlimits."""
        if not self.allow_sh:
            raise SandboxError("run_sh недоступен в этом задании")
        if not isinstance(command, str) or not command.strip():
            raise SandboxError("command — непустая строка")
        self.sh_cmds.append(command)
        extra = go_env(self.root, self.cache) if self.allow_go else None
        r = safe_sh(command, self.root, self.shim, timeout=120, extra_env=extra,
                    fsize_mb=64, cpu_s=60)
        if r["rejected"]:
            raise SandboxError("команда отклонена песочницей: %s" % r["rejected"])
        return self._clip("rc=%d\n%s" % (
            r["rc"], ((r["out"] or "") + "\n" + (r["err"] or "")).strip()[-4000:]))

    def go_verb_calls(self, verb):
        """Сколько run_go вызовов использовали глагол (test/build/...)."""
        n = 0
        for c in self.calls:
            if c != "run_go":
                continue
            for a in self._last_run_go_args:
                if a == verb:
                    n += 1
                    break
        return n

    def exec_tool(self, name, args):
        self.calls.append(name)
        self._last_run_go_args = []
        try:
            if name == "list_dir":
                return {"ok": True, "result": self.list_dir(args.get("path", "."))}
            if name == "read_file":
                return {"ok": True, "result": self.read_file(args.get("path", ""))}
            if name == "write_file":
                return {"ok": True, "result": self.write_file(args.get("path", ""),
                                                              args.get("content", ""))}
            if name == "run_go":
                self._last_run_go_args = args.get("args", [])
                return {"ok": True, "result": self.run_go(self._last_run_go_args)}
            if name == "run_sh":
                return {"ok": True, "result": self.run_sh(args.get("command", ""))}
            return {"ok": False, "error": "неизвестный инструмент: %s" % name}
        except SandboxError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            return {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}


def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS_SCHEMA = [
    _fn("list_dir", "Список файлов каталога песочницы", {"path": {"type": "string"}}, []),
    _fn("read_file", "Прочитать файл песочницы", {"path": {"type": "string"}}, ["path"]),
    _fn("write_file", "Записать файл целиком",
        {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    _fn("run_go", "Запустить go: test|build|vet|fmt|run|list",
        {"args": {"type": "array", "items": {"type": "string"}}}, ["args"]),
]

TOOLS_SCHEMA_STEP = TOOLS_SCHEMA + [
    _fn("run_sh", "Выполнить shell-команду в песочнице (sh -c): test, wc, grep, go …",
        {"command": {"type": "string"}}, ["command"]),
]

AGENT_SYSTEM = ("Ты автономный инженер. Работай инструментами в песочнице: осмотри файлы, внеси "
                "правки, проверь результат. Не выдумывай содержимое файлов — читай их. "
                "Когда задача выполнена, ответь текстом DONE без вызовов инструментов.")

JSON_PROTOCOL = ('\nИнструменты вызывай СТРОГО одним JSON-объектом на сообщение, без пояснений '
                 'и без backtick:\n{"tool": "read_file", "args": {"path": "clamp.go"}}\n'
                 'Доступны: list_dir{path}, read_file{path}, write_file{path,content}, run_go{args:[...]}.\n'
                 'Когда всё готово: {"tool": "finish", "args": {}}')


def _json_objects(text):
    res, i, n = [], 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, instr, esc, j = 0, False, False, i
        while j < n:
            c = text[j]
            if instr:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    instr = False
            else:
                if c == '"':
                    instr = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            res.append(json.loads(text[i:j + 1]))
                        except Exception:
                            pass
                        break
            j += 1
        i = j + 1
    return res


def _json_action(text):
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?[ \t]*\n?", "", t)
    t = re.sub(r"\n?```[ \t]*$", "", t).strip()
    for d in _json_objects(t):
        if isinstance(d, dict) and isinstance(d.get("tool"), str):
            return {"tool": d["tool"], "args": d.get("args") or {}}
    return None


# ============================ Контроль контекста агента (2.5) ============================

def _est_tokens(msgs):
    """Грубая оценка токенов по символам (~3 симв/токен) + накладные на сообщение."""
    n = 0
    for m in msgs:
        n += len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            n += len(json.dumps(tc, ensure_ascii=False))
    return n // 3 + 8 * len(msgs)


def prune_messages(msgs, keep_last=6):
    """Сворачивает старые результаты инструментов; голова и хвост неприкосновенны.
    Возвращает число свёрнутых сообщений. tool_calls-пары сохраняются."""
    if len(msgs) <= 2 + keep_last:
        return 0
    changed = 0
    for m in msgs[2:-keep_last]:
        c = m.get("content") or ""
        role = m.get("role")
        if role in ("tool", "user") and len(c) > 220:
            m["content"] = json.dumps({"ok": True, "result": "[свёрнуто %d симв]" % len(c)},
                                      ensure_ascii=False)
            changed += 1
        elif role == "assistant" and not m.get("tool_calls") and len(c) > 220:
            m["content"] = c[:120] + " …[свёрнуто]"
            changed += 1
    return changed


def run_agent(chat, task, sb, cfg, system=None, user=None, tools=None,
              protocol=None, listing=True, finish_on_text=False):
    """Агентный цикл. Новые параметры Фазы 2 (все необязательны):
      system/user    — свои промпты (для byte-faithful step_prompt);
      tools          — своя схема инструментов;
      protocol       — текст JSON-протокола для fallback;
      listing=False  — не добавлять список файлов в user;
      finish_on_text — ответ без вызовов инструментов завершает шаг (семантика claude -p).
    В результат добавлен final_text — последний содержательный ответ ассистента."""
    base_user = user if user is not None else task["prompt"]
    user = base_user + ("\nФайлы в песочнице:\n" + sb.list_dir(".") if listing else "")
    sys_text = system if system is not None else AGENT_SYSTEM
    tools_schema = tools if tools is not None else TOOLS_SCHEMA
    json_protocol = protocol if protocol is not None else JSON_PROTOCOL
    msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": user}]
    steps = invalid = switches = total_pruned = 0
    finished = False; proto = "tools"; use_tools = True
    transcript = []; t0 = time.time(); infra = None; trunc_steps = 0
    final_text = ""
    ctx = int(getattr(cfg, "ctx_tokens", 0) or 0)

    def ctx_control(last_usage):
        nonlocal total_pruned
        if not ctx:
            return
        est = _est_tokens(msgs)
        u = last_usage or {}
        if u.get("prompt_tokens"):
            est = max(est, int(u["prompt_tokens"]) + int(u.get("completion_tokens") or 0))
        if est > ctx * 0.72:
            p = prune_messages(msgs)
            if p:
                total_pruned += p
                transcript.append({"step": steps, "pruned": p})
            est = _est_tokens(msgs)
            room = max(ctx - est, 256)
            sb.max_out = int(min(6000, max(600, room * 3 * 0.6)))

    while steps < cfg.max_steps and time.time() - t0 < cfg.agent_timeout:
        steps += 1
        try:
            r = chat_ask(chat, msgs, cfg.agent_max_tokens, cfg,
                         tools=tools_schema if use_tools else None)
        except ChatError as e:
            infra = str(e)[:200]
            transcript.append({"step": steps, "error": infra})
            break
        if r.get("finish") == "length":
            trunc_steps += 1
        if (r.get("content") or "").strip():
            final_text = r["content"]
        transcript.append({"step": steps, "content": r["content"][:1200],
                           "finish": r.get("finish", ""),
                           "calls": [(tc.get("function") or {}).get("name")
                                     for tc in r["tool_calls"]]})
        if use_tools and r["tool_calls"]:
            msgs.append({"role": "assistant", "content": r["content"] or "",
                         "tool_calls": r["tool_calls"]})
            for tc in r["tool_calls"]:
                f = tc.get("function") or {}
                try:
                    a = json.loads(f.get("arguments") or "{}")
                except Exception:
                    a = {}; invalid += 1
                name = f.get("name") or ""
                if name.lower() in ("finish", "done", "submit", "complete"):
                    finished = True
                    res = {"ok": True, "result": "задача завершена"}
                else:
                    res = sb.exec_tool(name, a if isinstance(a, dict) else {})
                if not res["ok"]:
                    invalid += 1
                msgs.append({"role": "tool", "tool_call_id": tc.get("id") or f.get("name") or "call",
                             "content": json.dumps(res, ensure_ascii=False)})
            ctx_control(r.get("usage"))
            if finished:
                break
            continue
        # Фаза 2: one-shot — текст без инструментов и без JSON-действия = шаг завершён.
        if finish_on_text and (r.get("content") or "").strip() and _json_action(r["content"]) is None:
            finished = True
            transcript.append({"step": steps, "finish": "text"})
            break
        if use_tools and steps == 1:
            proto = "json"; use_tools = False; switches += 1
            transcript.append({"step": steps, "protocol_switch": "json"})
            msgs = [{"role": "system", "content": sys_text + json_protocol},
                    {"role": "user", "content": user}]
            continue
        act = _json_action(r["content"])
        if act is None:
            if re.search(r"\bDONE\b|готово|задача выполнена", r["content"], re.I):
                finished = True; break
            invalid += 1
            msgs += [{"role": "assistant", "content": r["content"] or ""},
                     {"role": "user", "content": "Не понял действие. Ответь одним JSON-объектом с полем tool."}]
            ctx_control(r.get("usage"))
            continue
        if act["tool"] == "finish":
            finished = True; break
        res = sb.exec_tool(act["tool"], act["args"] if isinstance(act["args"], dict) else {})
        if not res["ok"]:
            invalid += 1
        msgs += [{"role": "assistant", "content": r["content"] or ""},
                 {"role": "user", "content": json.dumps(res, ensure_ascii=False)}]
        ctx_control(r.get("usage"))
    return {"steps": steps, "invalid": invalid, "finished": finished, "protocol": proto,
            "protocol_switches": switches, "tool_calls": len(sb.calls), "transcript": transcript,
            "infra": infra, "truncated_steps": trunc_steps, "pruned": total_pruned,
            "final_text": final_text}

def _setup_clamp(ws):
    go_module(ws, {
        "clamp.go": 'package skill\n'
                    '// Clamp ограничивает v диапазоном [lo, hi].\n'
                    'func Clamp(v, lo, hi int) int {\n'
                    '\tif v < lo {\n\t\treturn hi\n\t}\n'
                    '\tif v > hi {\n\t\treturn lo\n\t}\n'
                    '\treturn v\n}\n',
        "clamp_test.go": 'package skill\nimport "testing"\n'
                         'func TestInside(t *testing.T) {\n'
                         '\tif Clamp(5, 0, 10) != 5 {\n\t\tt.Fatal("inside")\n\t}\n}\n'})


CLAMP_HIDDEN = textwrap.dedent("""\
    package skill_test

    import (
        "testing"
        skill "skillbench"
    )

    func TestInside(t *testing.T) { if skill.Clamp(5, 0, 10) != 5 { t.Fatal("inside") } }
    func TestBelow(t *testing.T)  { if skill.Clamp(-3, 0, 10) != 0 { t.Fatal("below") } }
    func TestAbove(t *testing.T)  { if skill.Clamp(42, 0, 10) != 10 { t.Fatal("above") } }
    func TestEdges(t *testing.T)  { if skill.Clamp(0,0,10) != 0 || skill.Clamp(10,0,10) != 10 { t.Fatal("edges") } }
    func TestNeg(t *testing.T)    { if skill.Clamp(-5, -10, -1) != -5 { t.Fatal("neg") } }
    """)

   
def _setup_rename(ws):
    go_module(ws, {
        "api.go": 'package skill\nfunc OldName(xs []int) int {\n'
                  '\ts := 0\n\tfor _, x := range xs {\n\t\ts += x\n\t}\n\treturn s\n}\n',
        "caller.go": 'package skill\nfunc Total(xs []int) int {\n\treturn OldName(xs) * 2\n}\n'})


RENAME_HIDDEN = textwrap.dedent("""\
    package skill_test

    import (
        "testing"
        skill "skillbench"
    )

    func TestNewName(t *testing.T) { if skill.NewName([]int{1,2,3}) != 6 { t.Fatal("sum") } }
    func TestCaller(t *testing.T)  { if skill.Total([]int{1,2,3}) != 12 { t.Fatal("total") } }
    func TestEmpty(t *testing.T)   { if skill.NewName(nil) != 0 { t.Fatal("empty") } }
    """)

REPORT_DATA = [
    {"host": "alpha", "status": 200, "bytes": 1200}, {"host": "bravo", "status": 503, "bytes": 300},
    {"host": "alpha", "status": 500, "bytes": 800},  {"host": "charlie", "status": 200, "bytes": 1500},
    {"host": "bravo", "status": 200, "bytes": 900},  {"host": "alpha", "status": 200, "bytes": 1000},
    {"host": "charlie", "status": 502, "bytes": 100},
]


def _setup_report(ws):
    p = Path(ws); p.mkdir(parents=True, exist_ok=True)
    (p / "data.json").write_text(json.dumps(REPORT_DATA, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    (p / "README.md").write_text("Запись: host, status (HTTP-код), bytes.\nОшибка — status >= 500. "
                                 "Топ-хост — по сумме bytes.\n", encoding="utf-8")


def _setup_html(ws):
    p = Path(ws); p.mkdir(parents=True, exist_ok=True)
    (p / "page.html").write_text(textwrap.dedent("""\
        <html>
        <head><title>Отчёт</title></head>
        <body>
        <h1>Отчёт</h1><h1>Ещё заголовок</h1>
        <img src="a.png"><img src="b.png"><img src="c.png">
        <form method="get">
        <label>Email</label><input type="text" id="e">
        <label>Имя</label><input type="text" id="n">
        <button onclick="send()">Отправить</button>
        </form>
        </body>
        </html>
        """), encoding="utf-8")


HTML_FIX = ["doctype", "lang", "charset", "one_h1", "img_alt", "labels_bound",
            "submit_button", "no_inline_js"]

AGENT_TASKS = [
    {"id": "agent_fix_go", "cat": "agent", "difficulty": "medium", "quick": True,
     "setup": _setup_clamp, "go": True,
     "prompt": ("В песочнице Go-модуль. Функция Clamp в clamp.go неверна: должно быть lo при v < lo "
                "и hi при v > hi, иначе v. Исправь файл и добейся, чтобы go test проходил. "
                "Проверь себя через run_go.")},
    {"id": "agent_rename", "cat": "agent", "difficulty": "medium", "setup": _setup_rename, "go": True,
     "prompt": ("В песочнице Go-модуль. Переименуй OldName в NewName во ВСЕХ файлах, сохранив поведение. "
                "Проверь сборку (run_go build) и что обращений к OldName не осталось.")},
    {"id": "agent_report", "cat": "agent", "difficulty": "medium", "setup": _setup_report, "go": False,
     "prompt": ("В песочнице data.json — записи {host,status,bytes} и README.md с правилами. Посчитай: "
                "total_bytes — сумма bytes; n_errors — число записей со status >= 500; top_host — хост "
                "с наибольшей суммой bytes (при равенстве — лексикографически меньший). Запиши answer.json "
                "ровно с ключами total_bytes, n_errors, top_host. Запуск кода недоступен — считай сам.")},
    {"id": "agent_html_fix", "cat": "agent", "difficulty": "hard", "setup": _setup_html, "go": False,
     "prompt": ("В песочнице page.html с нарушениями. Приведи к чек-листу: DOCTYPE html; <html lang=\"ru\">; "
                "<meta charset=\"utf-8\">; ровно один <h1>; у всех <img> непустой alt; каждый <label for> "
                "связан с существующим id; есть <button type=\"submit\">; нет on*-атрибутов. "
                "Перезапиши page.html целиком.")},
]

def _setup_fix_test(ws):
    """Видимый красный тест: Sum пропускает первый элемент. Тест верный, баг в sum.go."""
    go_module(ws, {
        "sum.go": 'package skill\n\n'
                  '// Sum возвращает сумму элементов среза.\n'
                  'func Sum(xs []int) int {\n'
                  '\ttotal := 0\n'
                  '\tfor i := 1; i < len(xs); i++ { total += xs[i] }\n'
                  '\treturn total\n'
                  '}\n',
        "sum_test.go": 'package skill\n\n'
                       'import "testing"\n\n'
                       'func TestSumVisible(t *testing.T) {\n'
                       '\tif got := Sum([]int{1, 2, 3}); got != 6 {\n'
                       '\t\tt.Fatalf("Sum([1 2 3]) = %d, want 6", got)\n'
                       '\t}\n'
                       '}\n',
    })


FIX_TEST_HIDDEN = textwrap.dedent("""\
package skill_test
import (
"math/rand"
"testing"
skill "skillbench"
)
func TestSumHidden(t *testing.T) {
cases := []struct{ in []int; want int }{
{nil, 0}, {[]int{1}, 1}, {[]int{1,2,3}, 6}, {[]int{-1,1}, 0}, {[]int{10,20,30}, 60},
}
for _, c := range cases {
if got := skill.Sum(c.in); got != c.want { t.Fatalf("Sum(%v)=%d want %d", c.in, got, c.want) }
}
}
func TestSumProperty(t *testing.T) {
rnd := rand.New(rand.NewSource(42))
for iter := 0; iter < 60; iter++ {
xs := make([]int, rnd.Intn(20))
want := 0
for i := range xs { xs[i] = rnd.Intn(2001) - 1000; want += xs[i] }
if got := skill.Sum(xs); got != want { t.Fatalf("iter=%d Sum(%v)=%d want %d", iter, xs, got, want) }
}
}
""")

REPORT_TIE_DATA = [
    {"host": "alpha",   "status": 200, "bytes": 1000},
    {"host": "bravo",   "status": 200, "bytes": 1000},   # ничья с alpha
    {"host": "charlie", "status": 500, "bytes": 500},
]


def _setup_report_tie(ws):
    p = Path(ws); p.mkdir(parents=True, exist_ok=True)
    (p / "data.json").write_text(json.dumps(REPORT_TIE_DATA, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    (p / "README.md").write_text(
        "Запись: host, status (HTTP-код), bytes.\nОшибка — status >= 500.\n"
        "Топ-хост — по сумме bytes; при равенстве — лексикографически меньший host.\n",
        encoding="utf-8")


AGENT_TASKS_EXTRA = [
    {"id": "agent_fix_test", "cat": "agent", "difficulty": "medium",
     "setup": _setup_fix_test, "go": True,
     "prompt": ("В песочнице Go-модуль: sum.go и sum_test.go. Тест TestSumVisible падает. "
                "Сначала запусти run_go test и посмотри вывод. Найди и исправь баг в sum.go "
                "(тесты менять нельзя), добейся зелёных тестов и финально снова запусти "
                "run_go test.")},
    {"id": "agent_report_tie", "cat": "agent", "difficulty": "medium",
     "setup": _setup_report_tie, "go": False,
     "prompt": ("В песочнице data.json и README.md. Посчитай total_bytes, n_errors, top_host "
                "по правилам README и запиши answer.json ровно с этими тремя ключами. "
                "В данных есть ничья по bytes — примени правило разрешения ничьей из README. "
                "Запуск кода недоступен — считай сам.")},
]
AGENT_TASKS.extend(AGENT_TASKS_EXTRA)

def _purge_tests(root):
    root = Path(root)
    for p in root.rglob("*_test.go"):
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        try:
            p.unlink()
        except Exception:
            pass


def grade_agent(task, sb):
    tid = task["id"]
    if tid in ("agent_fix_go", "agent_rename"):
        _purge_tests(sb.root)
        hidden = CLAMP_HIDDEN if tid == "agent_fix_go" else RENAME_HIDDEN
        (sb.root / "hidden_test.go").write_text(hidden, encoding="utf-8")
        r = go_test(sb.root, sb.cache)
        detail = "%d/%d тестов; %s" % (r["passed"], r["total"],
                                       "; ".join(r["build_errors"])[:160] or
                                       r["stderr"][:160] or "сборка ок")
        return {"ok": r["ok"], "score": (r["passed"] / r["total"]) if r["total"] else 0.0,
                "detail": detail, "checks": r["tests"]}
    if tid == "agent_report":
        sums = {}
        for r in REPORT_DATA:
            sums[r["host"]] = sums.get(r["host"], 0) + r["bytes"]
        want = {"total_bytes": sum(r["bytes"] for r in REPORT_DATA),
                "n_errors": sum(1 for r in REPORT_DATA if r["status"] >= 500),
                "top_host": sorted(sums.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]}
        try:
            got = json.loads((sb.root / "answer.json").read_text(encoding="utf-8"))
        except Exception as e:
            return {"ok": False, "score": 0.0, "detail": "answer.json не читается: %s" % e,
                    "checks": {}}
        ch = {k: got.get(k) == v for k, v in want.items()}
        return {"ok": all(ch.values()), "score": sum(ch.values()) / len(ch),
                "detail": "ждали %s, получили %s" % (want, {k: got.get(k) for k in want}),
                "checks": ch}
    if tid == "agent_html_fix":
        try:
            raw = (sb.root / "page.html").read_text(encoding="utf-8")
        except Exception as e:
            return {"ok": False, "score": 0.0, "detail": str(e), "checks": {}}
        ch = html_checks(DOM(raw), HTML_FIX)
        return {"ok": all(ch.values()), "score": sum(ch.values()) / len(ch),
                "detail": ", ".join(k for k, v in ch.items() if not v) or "все проверки пройдены",
                "checks": ch}
    if tid == "agent_fix_test":
        _purge_tests(sb.root)
        (sb.root / "hidden_test.go").write_text(FIX_TEST_HIDDEN, encoding="utf-8")
        r = go_test(sb.root, sb.cache)
        ntest = sb.go_verb_calls("test")
        base = (r["passed"] / r["total"]) if r["total"] else 0.0
        checks = dict(r["tests"]); checks["ran_go_test"] = ntest >= 1
        detail = "%d/%d тестов; run_go test вызовов: %d" % (r["passed"], r["total"], ntest)
        if r["build_errors"]:
            detail += "; " + "; ".join(r["build_errors"])[:140]
        return {"ok": bool(r["ok"] and ntest >= 1),
                "score": 0.8 * base + (0.2 if ntest else 0.0),
                "detail": detail, "checks": checks}

    if tid == "agent_report_tie":
        sums = {}
        for rec in REPORT_TIE_DATA:
            sums[rec["host"]] = sums.get(rec["host"], 0) + rec["bytes"]
        want = {"total_bytes": sum(x["bytes"] for x in REPORT_TIE_DATA),
                "n_errors": sum(1 for x in REPORT_TIE_DATA if x["status"] >= 500),
                "top_host": sorted(sums.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]}
        try:
            got = json.loads((sb.root / "answer.json").read_text(encoding="utf-8"))
        except Exception as e:
            return {"ok": False, "score": 0.0,
                    "detail": "answer.json не читается: %s" % e, "checks": {}}
        ch = {k: got.get(k) == v for k, v in want.items()}
        return {"ok": all(ch.values()), "score": sum(ch.values()) / len(ch),
                "detail": "ждали %s, получили %s" % (want, {k: got.get(k) for k in want}),
                "checks": ch}

# ============================ Раннеры заданий ============================

def base_result(task, **kw):
    d = {"id": task["id"], "cat": task["cat"], "difficulty": task.get("difficulty", "medium"),
         "status": "ok", "ok": False, "score": 0.0, "detail": ""}
    d.update(kw)
    return d


def infra_result(task, detail):
    return base_result(task, status="infra_error", detail=str(detail)[:200], response="")


def _source_text(r, cfg):
    src = r.get("content") or ""
    used_reasoning = False
    if not src.strip() and cfg.use_reasoning_fallback and (r.get("reasoning") or "").strip():
        src = r["reasoning"]; used_reasoning = True
    return src, used_reasoning


def run_go_task(chat, task, cfg, workroot):
    if not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    ws = Path(workroot) / task["id"]; t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)

    src, used_reasoning = _source_text(r, cfg)
    common = {"elapsed": time.time() - t0, "response": (r["content"] or "")[:4000],
              "reasoning_chars": len(r["reasoning"]), "finish": r["finish"], "usage": r["usage"],
              "truncated": meta["truncated"], "retried_truncation": meta["retried_truncation"],
              "attempts": meta["attempts"], "token_budget": meta["budget"],
              "used_reasoning": used_reasoning}
    trunc_note = " [обрезано по max_tokens]" if meta["truncated"] else ""

    if not src.strip():
        detail = "пустой content"
        if r["reasoning"]:
            detail += ", reasoning %d симв. (ответ ушёл в thinking)" % len(r["reasoning"])
        return base_result(task, status="empty_content", detail=detail + trunc_note, **common)

    fmt_ok, fmt_diag = check_response_format(src, "go")
    if not fmt_ok:
        LOG.fail("Ответ модели не похож на код Go: %s" % fmt_diag)
        LOG.fail("Первые 200 симв: %s" % src[:200].replace("\n", " "))
        return base_result(task, status="wrong_format", detail=fmt_diag + trunc_note, **common)

    code, extract_diag, emeta = extract_code_with_diag(src, "go", expect_pkg="skill")
    if not code:
        LOG.fail("Не удалось извлечь код: %s" % extract_diag)
        return base_result(task, status="extract_fail", detail=extract_diag + trunc_note, **common)

    go_module(ws, {"solution.go": code + "\n", "hidden_test.go": task["tests"]})
    res = go_test(ws, cfg.gocache, race=task.get("race", False))
    detail = "%d/%d тестов" % (res["passed"], res["total"])
    if res["build_errors"]:
        detail += "; сборка: " + "; ".join(res["build_errors"])[:180]
        LOG.fail("Ошибки сборки: %s" % "; ".join(res["build_errors"])[:300])
    elif not res["total"]:
        detail += "; " + (res["stderr"][:180] or "нет результатов тестов")
        LOG.fail("Нет результатов тестов. stderr: %s" % res["stderr"][:300])
    if res["timeout"]:
        detail += "; таймаут go test"
    if res["data_race"]:
        detail += "; DATA RACE"
    if res["race_note"]:
        detail += "; " + res["race_note"]
    if emeta.get("package") and emeta["package"] != "skill":
        detail += "; package %s вместо skill" % emeta["package"]
    detail += trunc_note
    if not res["ok"] and res["tests"]:
        failed = [k for k, v in res["tests"].items() if v == "fail"]
        LOG.fail("Проваленные тесты: %s" % ", ".join(failed))

    return base_result(task, ok=res["ok"],
                       score=(res["passed"] / res["total"]) if res["total"] else 0.0,
                       detail=detail, checks=res["tests"], code=code[:8000],
                       extract_diag=extract_diag, race=res["race"], data_race=res["data_race"],
                       compiled=bool(res["total"]),
                       **common)

def run_html_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True); t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)

    src, used_reasoning = _source_text(r, cfg)
    common = {"elapsed": time.time() - t0, "response": (r["content"] or "")[:4000],
              "reasoning_chars": len(r["reasoning"]), "finish": r["finish"], "usage": r["usage"],
              "truncated": meta["truncated"], "retried_truncation": meta["retried_truncation"],
              "attempts": meta["attempts"], "token_budget": meta["budget"],
              "used_reasoning": used_reasoning}
    trunc_note = " [обрезано по max_tokens]" if meta["truncated"] else ""

    if not src.strip():
        detail = "пустой content"
        if r["reasoning"]:
            detail += ", reasoning %d симв. (ответ ушёл в thinking)" % len(r["reasoning"])
        return base_result(task, status="empty_content", detail=detail + trunc_note, **common)

    fmt_ok, fmt_diag = check_response_format(src, "html")
    if not fmt_ok:
        LOG.fail("Ответ модели не похож на HTML: %s" % fmt_diag)
        return base_result(task, status="wrong_format", detail=fmt_diag + trunc_note, **common)

    code, extract_diag, emeta = extract_code_with_diag(
        src, "html", expect_doc=not task.get("fragment", False))
    if not code:
        LOG.fail("Не удалось извлечь HTML: %s" % extract_diag)
        return base_result(task, status="extract_fail", detail=extract_diag + trunc_note, **common)

    (ws / "page.html").write_text(code, encoding="utf-8")
    dom = DOM(code)
    ch = html_checks(dom, task["checks"]); bad = [k for k, v in ch.items() if not v]
    if bad:
        LOG.fail("Не пройденные проверки: %s" % ", ".join(bad))
    detail = ("не пройдено: " + ", ".join(bad)) if bad else "все проверки пройдены"
    if dom.errors:
        detail += "; разметка: " + ", ".join(dom.errors[:3])
    detail += trunc_note
    return base_result(task, ok=not bad, score=sum(ch.values()) / len(ch), detail=detail,
                       checks=ch, code=code[:12000], extract_diag=extract_diag,
                       dom_errors=dom.errors[:6], **common)

def _transcript_files(root, cap=4000, max_files=200):
    """Снимок файлов песочницы для транскрипта: без служебных каталогов,
    без бинарников, с ограничением числа и размера. Никогда не бросает."""
    out = {}
    root = Path(root)
    try:
        paths = sorted(p for p in root.rglob("*") if p.is_file())
    except OSError:
        return out
    for p in paths[:max_files]:
        try:
            rel = p.relative_to(root)
            if any(part.startswith(".") for part in rel.parts):
                continue                      # .gopath, .gocache, .git …
            data = p.read_bytes()[:cap]
            if b"\0" in data[:512]:
                continue                      # бинарный
            out[str(rel)] = data.decode("utf-8", "replace")
        except OSError:
            continue
    return out


def _save_transcript(cfg, workroot, task_id, payload):
    """Сохраняет полный транскрипт задания в отдельный JSON. В results.json — только сводка.

    Никогда не бросает: сбой журналирования — дефект стенда, а не провал модели.
    Иначе исключение уходит в main, становится status="error" (INFRA_STATUSES)
    и обнуляет УЖЕ измеренный результат. Возвращает путь или None.
    """
    try:
        out = Path(cfg.results_dir) / "transcripts"
        out.mkdir(parents=True, exist_ok=True)
        try:
            rel = Path(workroot).resolve().relative_to(Path(cfg.workroot).resolve())
            prefix = "_".join(rel.parts)
        except Exception:
            prefix = Path(workroot).name
        name = ("%s_%s" % (prefix, task_id)) if prefix else task_id
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)   # никакой traversal в имени
        p = out / ("%s.json" % name)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
        os.replace(tmp, p)                              # атомарно, как journal.go
        return str(p)
    except Exception as e:
        LOG.warn("транскрипт %s не сохранён: %s: %s" % (task_id, type(e).__name__, e))
        return None

def run_agent_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True); task["setup"](ws)
    if task.get("go") and not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    sb = Sandbox(ws, cfg.gocache, allow_go=task.get("go", False)); t0 = time.time()
    run = run_agent(chat, task, sb, cfg)
    _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "steps": run["steps"], "protocol": run["protocol"],
        "transcript": run["transcript"], "tool_calls": sb.calls,
        "final_files": _transcript_files(sb.root),
    })
    if run.get("infra"):
        return base_result(task, status="infra_error", detail=run["infra"],
                           steps=run["steps"], tool_calls=run["tool_calls"],
                           transcript=run["transcript"], elapsed=time.time() - t0)
    g = grade_agent(task, sb)
    if not g["ok"]:
        LOG.fail("Агент не справился: %s" % g["detail"])
    detail = g["detail"]
    if run.get("truncated_steps"):
        detail += " [обрезано шагов: %d]" % run["truncated_steps"]
    if run.get("pruned"):
        detail += " [свёрнуто сообщений: %d]" % run["pruned"]
    return base_result(task, ok=g["ok"], score=g["score"], detail=detail, checks=g["checks"],
                       steps=run["steps"], invalid_calls=run["invalid"], protocol=run["protocol"],
                       protocol_switches=run.get("protocol_switches", 0),
                       tool_calls=run["tool_calls"], finished=run["finished"],
                       truncated_steps=run["truncated_steps"], pruned=run.get("pruned", 0),
                       elapsed=time.time() - t0, transcript=run["transcript"])

RUNNERS = {"go": run_go_task, "html": run_html_task, "agent": run_agent_task,
           "needle": run_needle_task, "struct": run_struct_task, "tools": run_tools_task,
           "plan": run_plan_task, "verify": run_verify_task,
           "step": run_step_task, "msgs": run_msgs_task, "ru": run_ru_task}

def _in_repeats_scope(task, cfg):
    if cfg.repeats <= 0:
        return False
    if "all" in cfg.repeats_scope:
        return True
    return task["cat"] in cfg.repeats_scope or task.get("difficulty") in cfg.repeats_scope

def run_task_with_repeats(chat, task, cfg, workroot):
    """4.1: greedy-прогон (база) + N повторов с другими seed при заданной temperature."""
    base_t, base_s = chat.temperature, chat.seed
    chat.temperature, chat.seed = 0.0, cfg.seed
    try:
        res = RUNNERS[task["cat"]](chat, task, cfg, workroot)
    finally:
        chat.temperature, chat.seed = base_t, base_s
    if task["cat"] in ("plan", "verify"):
        return res                      # контракт планировщика детерминирован
    if not _in_repeats_scope(task, cfg) or res["status"] in EXCLUDED_STATUSES:
        return res
    runs = [{"seed": cfg.seed, "temperature": 0.0, "ok": res["ok"],
             "score": res["score"], "status": res["status"]}]
    for i in range(1, cfg.repeats + 1):
        chat.temperature, chat.seed = cfg.temperature, cfg.seed + 1000 * i
        try:
            r = RUNNERS[task["cat"]](chat, task, cfg, Path(workroot) / ("rep%d" % i))
            runs.append({"seed": chat.seed, "temperature": cfg.temperature,
                         "ok": r["ok"], "score": r["score"], "status": r["status"],
                         "detail": (r.get("detail") or "")[:120]})
        except Exception as e:
            runs.append({"seed": chat.seed, "temperature": cfg.temperature,
                         "ok": False, "score": 0.0, "status": "error",
                         "detail": "%s: %s" % (type(e).__name__, e)})
        finally:
            chat.temperature, chat.seed = base_t, base_s
    valid = [r for r in runs if r["status"] not in EXCLUDED_STATUSES]
    m, s = mean_std([r["score"] for r in valid])
    n, c = len(valid), sum(1 for r in valid if r["ok"])
    k = cfg.pass_k if cfg.pass_k > 0 else n
    res["repeats"] = runs
    res["n_runs"] = n
    res["score_mean"], res["score_std"] = m, s
    res["pass_at_k"], res["pass_k"] = pass_at_k(n, c, k), k
    return res

def all_tasks():
    return (GO_TASKS + HTML_TASKS + AGENT_TASKS + NEEDLE_TASKS + STRUCT_TASKS +
            TOOLS_FC_TASKS + PLAN_TASKS + VERIFY_TASKS + STEP_TASKS + MSGS_TASKS + RU_TASKS)

def select_tasks(cfg):
    ts = all_tasks()
    if cfg.only:
        w = set(cfg.only); ts = [t for t in ts if t["cat"] in w or t["id"] in w]
    role = getattr(cfg, "role", "all")
    if role != "all":
        w = set(ROLE_CATEGORIES[role])
        ts = [t for t in ts if t["cat"] in w]
    if cfg.only_difficulty:
        w = set(cfg.only_difficulty); ts = [t for t in ts if t.get("difficulty") in w]
    if cfg.quick:
        ts = [t for t in ts if t.get("quick")]
    return ts


def cat_score(rs, cat):
    v = [r["score"] for r in rs if r["cat"] == cat and r["status"] not in EXCLUDED_STATUSES]
    return sum(v) / len(v) if v else None


def total_checks(rs):
    total = passed = 0
    for r in rs:
        if r["status"] in EXCLUDED_STATUSES:
            continue
        checks = r.get("checks", {})
        if checks:
            total += len(checks)
            passed += sum(1 for v in checks.values() if v)
        else:
            total += 1
            passed += 1 if r["ok"] else 0
    return passed, total


def infra_count(rs):
    return sum(1 for r in rs if r["status"] in INFRA_STATUSES)

def diff_scores(rs):
    out = {}
    for d in DIFFICULTIES:
        v = [r["score"] for r in rs
             if r.get("difficulty") == d and r["status"] not in EXCLUDED_STATUSES]
        out[d] = sum(v) / len(v) if v else None
    return out

def weighted_skill(rs, weights):
    num = den = 0.0
    for r in rs:
        if r["status"] in EXCLUDED_STATUSES:
            continue
        w = float(weights.get(r.get("difficulty", "medium"), 1.0))
        num += w * r["score"]; den += w
    return num / den if den else None

def go_compile_rate(rs):
    ts = [r for r in rs if r["cat"] == "go" and r["status"] not in EXCLUDED_STATUSES]
    return (sum(1 for r in ts if r.get("compiled")) / len(ts)) if ts else None

def grammar_reliability(rs):
    """Доля struct-задач, где ответ прошёл json_schema."""
    ts = [r for r in rs if r["cat"] == "struct" and r["status"] not in EXCLUDED_STATUSES]
    if not ts: return None
    return sum(1 for r in ts if (r.get("checks") or {}).get("schema")) / len(ts)

def agent_stats(rs):
    ts = [r for r in rs if r["cat"] == "agent"
          and r["status"] not in EXCLUDED_STATUSES and r.get("steps") is not None]
    if not ts:
        return {"steps": None, "invalid": None, "protocol": None}
    ps = sorted({r.get("protocol") or "?" for r in ts})
    return {"steps": statistics.fmean([r["steps"] for r in ts]),
            "invalid": sum(int(r.get("invalid_calls") or 0) for r in ts),
            "protocol": "+".join(ps)}

def plan_stats(rs):
    ts = [r for r in rs if r["cat"] == "plan" and r["status"] not in EXCLUDED_STATUSES]
    if not ts:
        return {"first": None, "repair": None, "fallback": None, "disc": None}
    n = len(ts)
    discs = [r["verify_disc"] for r in ts if r.get("verify_disc") is not None]
    return {"first": sum(1 for r in ts if r.get("plan_first")) / n,
            "repair": sum(1 for r in ts if r.get("plan_repaired")) / n,
            "fallback": sum(1 for r in ts if r.get("plan_fallback")) / n,
            "disc": (sum(discs) / len(discs)) if discs else None}


def verify_disc_rate(rs):
    ts = [r for r in rs if r["cat"] == "verify" and r["status"] not in EXCLUDED_STATUSES]
    return (sum(r["score"] for r in ts) / len(ts)) if ts else None

def step_stats(rs):
    ts = [r for r in rs if r["cat"] == "step" and r["status"] not in EXCLUDED_STATUSES]
    if not ts:
        return {"pass": None, "retry_fix": None, "prior_use": None, "summary": None}
    def one(tid, key="ok"):
        t = next((r for r in ts if r["id"] == tid), None)
        return None if t is None else (1.0 if t.get(key) else 0.0)
    return {"pass": sum(1 for r in ts if r["ok"]) / len(ts),
            "retry_fix": one("step_retry_fix"),
            "prior_use": one("step_prior_tests", "prior_used"),
            "summary": one("step_summary_shape")}


def msgs_stats(rs):
    ts = [r for r in rs if r["cat"] == "msgs" and r["status"] not in EXCLUDED_STATUSES]
    if not ts:
        return {"tools": None, "stream": None, "error_ack": None, "shape": None}
    def one(tid):
        t = next((r for r in ts if r["id"] == tid), None)
        return None if t is None else (1.0 if t.get("ok") else 0.0)
    return {"tools": one("msg_tool_roundtrip"), "stream": one("msg_stream_contract"),
            "error_ack": one("msg_tool_error"), "shape": one("msg_shape")}

# ============================ Ролевые вердикты (Фаза 3) ============================
def _ok_rate(rs, cat):
    ts = [r for r in rs if r["cat"] == cat and r["status"] not in EXCLUDED_STATUSES]
    return (sum(1 for r in ts if r["ok"]) / len(ts)) if ts else None


def _vmark(v):
    return {"good": "✓", "marginal": "~", "no": "✗"}.get(v, "–")


def role_verdicts(row, cfg):
    """Вердикт «пригодна как planner/executor/interactive» по метрикам ролей.
    good — все пороги пройдены; marginal — пройдено ≥ половины; no — меньше;
    n/a — категории роли не прогонялись. reasons объясняют каждый провал."""
    rs = row.get("tasks") or []
    ps, st = row.get("plan") or {}, row.get("step") or {}
    mg, sp = row.get("msgs") or {}, row.get("speed") or {}
    min_tps = getattr(cfg, "min_tok_s", 5.0)

    def verdict(checks):
        known = [(c, why) for c, why in checks if c is not None]
        if not known:
            return {"verdict": "n/a", "reasons": ["нет данных — категории роли не прогонялись"]}
        passed = sum(1 for c, _ in known if c)
        reasons = [why for c, why in known if not c]
        missing = [why for c, why in checks if c is None]
        if passed == len(known) and not missing:
            return {"verdict": "good", "reasons": []}
        if missing:
            reasons.append("не измерено: " + "; ".join(missing))
        return {"verdict": "marginal" if passed * 2 >= len(known) else "no",
                "reasons": reasons}

    first, repair = ps.get("first"), ps.get("repair")
    plan_ok = None if first is None else (first >= .7 or (first + (repair or 0)) >= .85)
    vd = row.get("verify_disc")
    if vd is None:
        vd = ps.get("disc")
    schema = grammar_reliability(rs)
    alive_ts = [r for r in rs if r["cat"] == "plan" and r["status"] not in EXCLUDED_STATUSES]
    alive = None if not alive_ts else all(
        (r.get("checks") or {}).get("content_alive") for r in alive_ts)
    planner = verdict([
        (plan_ok, "plan first/repair ниже порога (first≥70% или first+repair≥85%)"),
        (None if vd is None else vd >= .7, "verify_disc < 70%"),
        (None if schema is None else schema >= .8, "struct schema < 80%"),
        (alive, "ответ планировщика уходит в reasoning_content"),
    ])

    sp_pass, retry = st.get("pass"), st.get("retry_fix")
    gc = row.get("go_compile")
    executor = verdict([
        (None if sp_pass is None else sp_pass >= .75, "step pass < 75%"),
        (None if retry is None else retry >= .5, "retry_fix < 50%"),
        (None if gc is None else gc >= .6, "go_compile < 60%"),
    ])

    mt, ms = mg.get("tools"), mg.get("stream")
    fc, ag = _ok_rate(rs, "tools"), cat_score(rs, "agent")
    tps = sp.get("tps")
    interactive = verdict([
        (None if mt is None else mt >= 1.0, "Anthropic tool_use не пройден"),
        (None if ms is None else ms >= 1.0, "контракт SSE не пройден"),
        (None if fc is None else fc >= .7, "tools fc < 70%"),
        (None if ag is None else ag >= .6, "agent < 60%"),
        (None if tps is None else tps >= min_tps, "tok/s < %.1f" % min_tps),
    ])
    return {"planner": planner, "executor": executor, "interactive": interactive}

def excluded_count(rs):
    return sum(1 for r in rs if r["status"] in EXCLUDED_STATUSES)

def pct(v):
    return "–" if v is None else "%.0f%%" % (100 * v)


def num(v, nd=1):
    """2.6: None — прочерк, 0 — честный ноль."""
    if v is None:
        return "–"
    try:
        return "%.*f" % (nd, float(v))
    except Exception:
        return "–"


def ttft(v):
    if v is None:
        return "–"
    return "%.0f ms" % (v * 1000) if v < 1 else "%.2f s" % v


def _fmt_table(hdr, data):
    w = [max(len(str(x[i])) for x in [hdr] + data) for i in range(len(hdr))]
    fmt = lambda row: "  ".join(str(c).rjust(w[i]) if i else str(c).ljust(w[i])
                                for i, c in enumerate(row))
    LOG.say(fmt(hdr)); LOG.say("-" * len(fmt(hdr)))
    for d in data:
        LOG.say(fmt(d))

def print_table(rows, cfg):
    LOG.say(""); LOG.say("Итоги: навыки Go / HTML / агент + скорость (%d модел.)" % len(rows))
    depths = [d for d in cfg.bench_depths if d]
    hdr = ["Model", "Go", "HTML", "Agent", "Skill", "SkillW", "GoCmp", "Total", "Infra",
           "ASteps", "AInv", "AProto", "Det", "tok/s", "TTFT",
           "pp%d" % cfg.bench_pp, "tg%d" % cfg.bench_tg] + \
          ["tg@%d" % d for d in depths] + ["ngl", "VRAMΔ", "VRAMpk"] + \
          ["Plan1", "PlanR", "PlanF", "VDisc", "Step", "Retry", "MsgT", "MsgS", "Ru", "Plnr", "Exec", "Intr"]
    data = []
    for r in rows:
        b, s = r.get("bench") or {}, r.get("speed") or {}
        cmp_ = r.get("compare") or {}
        ngl = str(b.get("ngl", "") or "–")
        if b.get("ncmoe") not in ("", 0, "0", None):
            ngl += "*"
        passed, total = total_checks(r["tasks"])
        exc = excluded_count(r["tasks"])
        total_str = ("%d/%d%s" % (passed, total, "*" if exc else "")) if total else "–"
        ni = infra_count(r["tasks"])
        ag = r.get("agent") or {}
        det = r.get("deterministic")
        det_s = "–" if det is None else ("✓" if det else "✗")
        def metric(key, val, nd=1):
            cell = num(val, nd)
            c = cmp_.get(key)
            if c and c.get("regress"):
                cell += "▼"
            return cell
        vram = (r.get("vram") or {}).get("peak")
        data.append([r["name"], pct(r["cats"].get("go")), pct(r["cats"].get("html")),
                     pct(r["cats"].get("agent")), pct(r["skill"]), pct(r.get("skill_w")),
                     pct(r.get("go_compile")), total_str, str(ni) if ni else "–",
                     num(ag.get("steps"), 1),
                     str(ag["invalid"]) if ag.get("invalid") is not None else "–",
                     ag.get("protocol") or "–", det_s,
                     metric("tok_s", s.get("tps")), ttft(s.get("ttft")),
                     metric("pp", b.get("pp"), 0), metric("tg", b.get("tg"))] +
                    [metric("tg_d%d" % d, (b.get("depth_tg") or {}).get(str(d))) for d in depths] +
                    [ngl, str(b.get("vram_delta") or "–"), str(vram or "–"),
                     pct((r.get("plan") or {}).get("first")),
                     pct((r.get("plan") or {}).get("repair")),
                     pct((r.get("plan") or {}).get("fallback")),
                     pct(r.get("verify_disc")),
                     pct((r.get("step") or {}).get("pass")),
                     pct((r.get("step") or {}).get("retry_fix")),
                     pct((r.get("msgs") or {}).get("tools")),
                     pct((r.get("msgs") or {}).get("stream")),
                     pct(r["cats"].get("ru")),
                     _vmark((r.get("roles") or {}).get("planner", {}).get("verdict")),
                     _vmark((r.get("roles") or {}).get("executor", {}).get("verdict")),
                     _vmark((r.get("roles") or {}).get("interactive", {}).get("verdict"))])
    _fmt_table(hdr, data)
    LOG.say("")
    LOG.say("Skill — среднее по категориям; SkillW — взвешенное по сложности (веса easy/medium/hard = %s)."
            % "/".join(str(cfg.weights[d]) for d in DIFFICULTIES))
    LOG.say("GoCmp — доля Go-задач, где код скомпилировался. ASteps/AInv/AProto — агент: средние шаги, невалидные вызовы, протокол.")
    LOG.say("Total — пройденные/все проверки; * — есть skip/infra: знаменатель отличается, модели несравнимы напрямую.")
    LOG.say("Det — два идентичных запроса (temp=0) дали одинаковый ответ. ▼ — регрессия глубже %.1f%% к --compare." % cfg.regress_threshold)
    LOG.say("tok/s — медиана нативных timings (/completion, %d повт., warmup); TTFT — медиана стрима." % cfg.speed_reps)
    LOG.say("pp/tg — llama-bench; tg@N — генерация на глубине N. VRAMΔ — дельта bench; VRAMpk — пик за жизнь сервера.")
    LOG.say("Infra — сбои стенда: НЕ учтены в Skill/Total.")
    LOG.say("Plan1/PlanR/PlanF — план с первого ответа / после repair / fallback (контракт llama-runner %s)." % RUNNER_PIN)
    LOG.say("VDisc — discrimination verify-команд: 0 на good-фикстуре, ≠0 на bad.")
    LOG.say("Step/Retry — one-shot шаги плана и исправление по retry-блоку; MsgT/MsgS — нативный Anthropic tool_use и контракт SSE.")
    LOG.say("Plnr/Exec/Intr — ролевой вердикт: ✓ good, ~ marginal, ✗ no, – не оценивалась. Причины — в results.md.")

def print_difficulty(rows):
    LOG.say(""); LOG.say("По сложности (доля пройденных проверок):")
    hdr = ["Model"] + list(DIFFICULTIES)
    data = [[r["name"]] + [pct((r.get("diff") or {}).get(d)) for d in DIFFICULTIES]
            for r in rows]
    _fmt_table(hdr, data)

def print_repeats(rows, cfg):
    if cfg.repeats <= 0:
        return
    LOG.say(""); LOG.say("Повторы (greedy + %d при temperature=%.2f): mean±std, pass@k"
                         % (cfg.repeats, cfg.temperature))
    any_ = False
    for r in rows:
        for t in r["tasks"]:
            if (t.get("n_runs") or 0) > 1:
                any_ = True
                LOG.say("  %-28s %-18s n=%d  mean=%s±%s  pass@%d=%s" % (
                    r["name"][:28], t["id"], t["n_runs"],
                    pct(t.get("score_mean")), pct(t.get("score_std")),
                    t.get("pass_k", t["n_runs"]), pct(t.get("pass_at_k"))))
    if not any_:
        LOG.say("  нет заданий в scope повторов (--repeats-scope)")

def print_threads(rows, cfg):
    data = [(r["name"], (r.get("bench") or {}).get("thread_tg") or {}) for r in rows]
    data = [(n, tt) for n, tt in data if tt]
    if not data:
        return
    ths = sorted({int(k) for _, tt in data for k in tt})
    LOG.say(""); LOG.say("Свип потоков (tg%d на depth=0, t/s):" % cfg.bench_tg)
    _fmt_table(["Model"] + ["t%d" % t for t in ths],
               [[n] + [num(tt.get(str(t))) for t in ths] for n, tt in data])

def print_compare(rows, cfg):
    if not cfg.compare:
        return
    LOG.say(""); LOG.say("Сравнение с %s (порог регрессии %.1f%%):"
                         % (cfg.compare, cfg.regress_threshold))
    any_ = False
    for r in rows:
        for k, c in (r.get("compare") or {}).items():
            if c.get("regress"):
                any_ = True
                LOG.say("  ▼ %-28s %-8s %s → %s (%+.1f%%)" % (
                    r["name"][:28], k, num(c["old"]), num(c["new"]), c["delta"]))
    if not any_:
        LOG.say("  регрессий выше порога нет")

def print_details(rows):
    LOG.say(""); LOG.say("Провалы по заданиям:")
    any_bad = False
    for r in rows:
        bad = [t for t in r["tasks"]
               if t["status"] not in EXCLUDED_STATUSES and not t["ok"]]
        if not bad:
            continue
        any_bad = True; LOG.say("  %s:" % r["name"])
        for t in bad:
            LOG.say("    %-20s %-5s %s" % (t["id"], t["cat"], (t["detail"] or "")[:110]))
            if LOG.verbose_fails and t.get("response"):
                LOG.say("      Ответ (первые 200 симв): %s" % t["response"][:200].replace("\n", " "))
    if not any_bad:
        LOG.say("  нет — все выполненные задания пройдены")

    any_infra = False
    for r in rows:
        bad = [t for t in r["tasks"] if t["status"] in INFRA_STATUSES]
        if not bad:
            continue
        if not any_infra:
            LOG.say(""); LOG.say("Инфраструктурные сбои (исключены из оценок):")
        any_infra = True
        LOG.say("  %s:" % r["name"])
        for t in bad:
            LOG.say("    %-20s %-5s %s" % (t["id"], t["cat"], (t["detail"] or "")[:110]))


# ============================ Артефакты и resume (2.3) ============================

def fingerprint(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def model_key(mp):
    st = Path(mp).stat()
    return {"name": Path(mp).name, "size": st.st_size, "mtime": int(st.st_mtime)}


def save_results(rows, cfg):
    """Атомарная запись после каждой модели; вызывается и из обработчика сигналов."""
    out = Path(cfg.results_dir)
    payload = {"version": VERSION, "config": cfg.public(), "models": rows}
    tmp = out / "results.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out / "results.json")
    depths = [d for d in cfg.bench_depths if d]
    thread_keys = sorted({int(k) for r in rows
                          for k in ((r.get("bench") or {}).get("thread_tg") or {})})
    cols = ["model", "go", "html", "agent", "skill", "skill_w", "go_compile",
            "easy", "medium", "hard", "total_passed", "total_checks", "excluded",
            "infra_errors", "agent_steps", "agent_invalid", "agent_protocol",
            "deterministic", "tok_s", "tok_s_std", "ttft_s", "pp", "tg"] + \
           ["tg_d%d" % d for d in depths] + ["tg_t%d" % t for t in thread_keys] + \
           ["ngl", "ncmoe", "vram_delta", "vram_peak", "bench_status", "build_commit", "plan_first", "plan_repair", "plan_fallback", "verify_disc", "step_pass", "retry_fix", "prior_use", "msg_tools", "msg_stream", "stream_ok", "ru", "role_planner", "role_executor", "role_interactive"]
    lines = ["\t".join(cols)]
    for r in rows:
        b, s = r.get("bench") or {}, r.get("speed") or {}
        ag, df = r.get("agent") or {}, r.get("diff") or {}
        passed, total = total_checks(r["tasks"])
        vals = [r["name"], r["cats"].get("go"), r["cats"].get("html"), r["cats"].get("agent"),
                r["skill"], r.get("skill_w"), r.get("go_compile"),
                df.get("easy"), df.get("medium"), df.get("hard"),
                passed, total, excluded_count(r["tasks"]), infra_count(r["tasks"]),
                ag.get("steps"), ag.get("invalid"), ag.get("protocol"),
                r.get("deterministic"), s.get("tps"), s.get("tps_std"), s.get("ttft"),
                b.get("pp"), b.get("tg")] + \
               [(b.get("depth_tg") or {}).get(str(d)) for d in depths] + \
               [(b.get("thread_tg") or {}).get(str(t)) for t in thread_keys] + \
               [b.get("ngl"), b.get("ncmoe"), b.get("vram_delta"),
                (r.get("vram") or {}).get("peak"), b.get("status"), b.get("build_commit"),
                (r.get("plan") or {}).get("first"), (r.get("plan") or {}).get("repair"),
                (r.get("plan") or {}).get("fallback"), r.get("verify_disc"),
                (r.get("step") or {}).get("pass"), (r.get("step") or {}).get("retry_fix"),
                (r.get("step") or {}).get("prior_use"), (r.get("msgs") or {}).get("tools"),
                (r.get("msgs") or {}).get("stream"), s.get("stream_ok"),
                r["cats"].get("ru"),
                ((r.get("roles") or {}).get("planner") or {}).get("verdict"),
                ((r.get("roles") or {}).get("executor") or {}).get("verdict"),
                ((r.get("roles") or {}).get("interactive") or {}).get("verdict")]
        lines.append("\t".join("" if v is None else str(v) for v in vals))
    (out / "results.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    md = ["# Прогон навыков: Go / HTML / агент", "",
          "| Model | Go | HTML | Agent | Skill | SkillW | GoCmp | Total | Infra | Det | tok/s | TTFT | pp | tg | ngl | VRAMΔ | VRAMpk |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        b, s = r.get("bench") or {}, r.get("speed") or {}
        passed, total = total_checks(r["tasks"])
        exc = excluded_count(r["tasks"])
        total_str = ("%d/%d%s" % (passed, total, "*" if exc else "")) if total else "–"
        det = r.get("deterministic")
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["name"], pct(r["cats"].get("go")), pct(r["cats"].get("html")),
            pct(r["cats"].get("agent")), pct(r["skill"]), pct(r.get("skill_w")),
            pct(r.get("go_compile")), total_str, infra_count(r["tasks"]) or "–",
            "–" if det is None else ("✓" if det else "✗"),
            num(s.get("tps")), ttft(s.get("ttft")),
            num(b.get("pp"), 0), num(b.get("tg")), b.get("ngl", "–"),
            b.get("vram_delta", "–"), (r.get("vram") or {}).get("peak") or "–"))
    md += ["", "_Total со \\* — есть skip/infra: знаменатели разные, модели несравнимы напрямую._"]
    md += ["", "## По сложности", "", "| Model | easy | medium | hard |", "|---|---:|---:|---:|"]
    for r in rows:
        df = r.get("diff") or {}
        md.append("| %s | %s | %s | %s |" % (r["name"], pct(df.get("easy")),
                                             pct(df.get("medium")), pct(df.get("hard"))))
    if cfg.repeats > 0:
        md += ["", "## Повторы (greedy + %d, temperature=%.2f)" % (cfg.repeats, cfg.temperature),
               "", "| Model | Task | n | mean±std | pass@k |", "|---|---|---:|---:|---:|"]
        for r in rows:
            for t in r["tasks"]:
                if (t.get("n_runs") or 0) > 1:
                    md.append("| %s | %s | %d | %s±%s | %s (k=%d) |" % (
                        r["name"], t["id"], t["n_runs"], pct(t.get("score_mean")),
                        pct(t.get("score_std")), pct(t.get("pass_at_k")),
                        t.get("pass_k", t["n_runs"])))
    if cfg.compare:
        md += ["", "## Регрессии vs %s (порог %.1f%%)" % (cfg.compare, cfg.regress_threshold), ""]
        any_ = False
        for r in rows:
            for k, c in (r.get("compare") or {}).items():
                if c.get("regress"):
                    any_ = True
                    md.append("- ▼ **%s** %s: %s → %s (%+.1f%%)" % (
                        r["name"], k, num(c["old"]), num(c["new"]), c["delta"]))
        if not any_:
            md.append("Регрессий выше порога нет.")
    md += ["", "## Контракты llama-runner (plan/verify, pin %s)" % RUNNER_PIN, "",
           "| Model | Plan first | Plan repair | Plan fallback | Plan disc | VDisc |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        ps = r.get("plan") or {}
        md.append("| %s | %s | %s | %s | %s | %s |" % (
            r["name"], pct(ps.get("first")), pct(ps.get("repair")),
            pct(ps.get("fallback")), pct(ps.get("disc")), pct(r.get("verify_disc"))))
    md += ["", "## Исполнение и Anthropic (pin %s)" % RUNNER_PIN, "",
           "| Model | Step pass | Retry fix | Prior use | Summary | Msg tools | Msg SSE | Stream ok |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        st, mg = r.get("step") or {}, r.get("msgs") or {}
        sok = (r.get("speed") or {}).get("stream_ok")
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["name"], pct(st.get("pass")), pct(st.get("retry_fix")),
            pct(st.get("prior_use")), pct(st.get("summary")),
            pct(mg.get("tools")), pct(mg.get("stream")),
            "–" if sok is None else ("✓" if sok else "✗")))
    md += ["", "## Ролевые вердикты (llama-runner %s)" % RUNNER_PIN, "",
           "| Model | Planner | Executor | Interactive | Причины |",
           "|---|---|---|---|---|"]
    for r in rows:
        roles = r.get("roles") or {}
        reasons = []
        for k in ("planner", "executor", "interactive"):
            for why in (roles.get(k) or {}).get("reasons") or []:
                reasons.append("%s: %s" % (k, why))
        md.append("| %s | %s | %s | %s | %s |" % (
            r["name"],
            _vmark((roles.get("planner") or {}).get("verdict")),
            _vmark((roles.get("executor") or {}).get("verdict")),
            _vmark((roles.get("interactive") or {}).get("verdict")),
            "; ".join(reasons)[:300] or "—"))
    md += ["", "## Окружение", "", "```json",
           json.dumps(cfg.env_info, ensure_ascii=False, indent=1), "```"]
    inc = sum(1 for r in rows if r.get("interrupted"))
    if inc:
        md += ["", "⚠ Прервано моделей: %d. Продолжить: --resume." % inc]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

def cleanup_workspaces(cfg, rows):
    """--keep-workspaces: не трогаем; --keep-failed: оставляем только каталоги провалов."""
    root = Path(cfg.workroot)
    if getattr(cfg, "keep_workspaces", False) or not root.is_dir():
        return
    if not getattr(cfg, "keep_failed", False):
        shutil.rmtree(root, ignore_errors=True)
        return
    keep = set()
    for r in rows:
        mdir = root / r["name"]
        for t in r.get("tasks") or []:
            if t.get("status") not in EXCLUDED_STATUSES and not t.get("ok"):
                keep.add((mdir / t["id"]).resolve())
            for i, rep in enumerate(t.get("repeats") or []):
                if i == 0:
                    continue                      # индекс 0 — greedy, не repN
                if rep.get("status") not in EXCLUDED_STATUSES and not rep.get("ok"):
                    keep.add((mdir / ("rep%d" % i) / t["id"]).resolve())
    if not keep:
        shutil.rmtree(root, ignore_errors=True)
        return

    def wanted(p):
        rp = p.resolve()
        return any(rp == k or k in rp.parents or rp in k.parents for k in keep)

    for p in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if wanted(p):
            continue
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                p.unlink()
            except Exception:
                pass
    LOG.say("  🗂  оставлены каталоги провалов (%d): %s" % (
        len(keep), ", ".join(sorted(k.name for k in keep))))

def load_resume(cfg):
    p = Path(cfg.results_dir) / "results.json"
    if not p.exists():
        LOG.warn("--resume: results.json не найден — начинаю заново")
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        LOG.warn("--resume: не читается results.json (%s) — начинаю заново" % e)
        return {}
    if data.get("version") != VERSION:
        LOG.warn("--resume: версия результатов %s != %s — начинаю заново"
                 % (data.get("version"), VERSION))
        return {}
    return {r["name"]: r for r in (data.get("models") or [])
            if isinstance(r, dict) and r.get("name")}


# ============================ Self-test ============================

REF_GO = {
    "go_hello": textwrap.dedent("""\
        package skill

        func Five() int { return 5 }
        """),
    "go_durations_simple": textwrap.dedent("""\
        package skill

        import (
            "strings"
            "time"
        )

        func SumSeconds(spec string) (int, error) {
            if strings.TrimSpace(spec) == "" { return 0, nil }
            total := 0.0
            for _, part := range strings.Split(spec, ",") {
                p := strings.Join(strings.Fields(part), "")
                d, err := time.ParseDuration(p)
                if err != nil { return 0, err }
                total += d.Seconds()
            }
            return int(total), nil
        }
        """),
    "go_topk": textwrap.dedent("""\
        package skill

        import "sort"

        func TopK(counts map[string]int, k int) []string {
            keys := make([]string, 0, len(counts))
            for key := range counts { keys = append(keys, key) }
            sort.Slice(keys, func(i, j int) bool {
                if counts[keys[i]] != counts[keys[j]] { return counts[keys[i]] > counts[keys[j]] }
                return keys[i] < keys[j]
            })
            if k <= 0 { return []string{} }
            if k > len(keys) { k = len(keys) }
            return keys[:k]
        }
        """),
    "go_fix_median": textwrap.dedent("""\
        package skill

        import "sort"

        func Median(xs []int) float64 {
            if len(xs) == 0 { return 0 }
            cp := append([]int(nil), xs...)
            sort.Ints(cp)
            n := len(cp)
            if n%2 == 1 { return float64(cp[n/2]) }
            return float64(cp[n/2-1]+cp[n/2]) / 2
        }
        """),
    "go_handler": textwrap.dedent("""\
        package skill

        import (
            "encoding/json"
            "net/http"
            "sync"
        )

        type counter struct {
            mu sync.Mutex
            n  int
        }

        func (c *counter) ServeHTTP(w http.ResponseWriter, r *http.Request) {
            switch {
            case r.Method == http.MethodPost && r.URL.Path == "/inc":
                c.mu.Lock(); c.n++; c.mu.Unlock()
                w.WriteHeader(http.StatusOK)
            case r.Method == http.MethodGet && r.URL.Path == "/count":
                c.mu.Lock(); n := c.n; c.mu.Unlock()
                w.Header().Set("Content-Type", "application/json")
                json.NewEncoder(w).Encode(map[string]int{"count": n})
            default:
                http.NotFound(w, r)
            }
        }

        func NewCounterHandler() http.Handler { return &counter{} }
        """),
}
REF_GO["go_durations_full"] = REF_GO["go_durations_simple"]

BAD_GO = {
    "go_hello": "package skill\n\nfunc Five() int { return 4 }\n",
    "go_durations_simple": "package skill\n\nfunc SumSeconds(spec string) (int, error) { return 0, nil }\n",
    "go_topk": textwrap.dedent("""\
        package skill

        import "sort"

        func TopK(counts map[string]int, k int) []string {
            keys := make([]string, 0, len(counts))
            for key := range counts { keys = append(keys, key) }
            sort.Strings(keys)
            if k > len(keys) { k = len(keys) }
            if k < 0 { k = 0 }
            return keys[:k]
        }
        """),
    "go_fix_median": textwrap.dedent("""\
        package skill

        import "sort"

        func Median(xs []int) float64 {
            if len(xs) == 0 { return 0 }
            sort.Ints(xs)
            return float64(xs[len(xs)/2])
        }
        """),
    "go_handler": textwrap.dedent("""\
        package skill

        import (
            "encoding/json"
            "net/http"
        )

        type counter struct{ n int }

        func (c *counter) ServeHTTP(w http.ResponseWriter, r *http.Request) {
            if r.URL.Path == "/inc" {
                c.n++
                w.WriteHeader(http.StatusOK)
                return
            }
            json.NewEncoder(w).Encode(map[string]int{"count": c.n})
        }

        func NewCounterHandler() http.Handler { return &counter{} }
        """),
}
BAD_GO["go_durations_full"] = BAD_GO["go_durations_simple"]

REF_HTML = {
    "html_h1": "<h1>Привет</h1>",
    "html_semantic": textwrap.dedent("""\
        <!DOCTYPE html>
        <html lang="ru">
        <head><meta charset="utf-8"><title>Сайт</title></head>
        <body>
        <header><h1>Заголовок</h1></header>
        <nav><a href="/a">A</a><a href="/b">B</a><a href="/c">C</a></nav>
        <main><p>Текст</p></main>
        <footer><p>Подвал</p></footer>
        </body>
        </html>
        """),
    "html_form": textwrap.dedent("""\
        <!DOCTYPE html>
        <html lang="ru">
        <head><meta charset="utf-8"><title>Регистрация</title></head>
        <body>
        <form method="post" action="/signup">
        <fieldset><legend>Данные</legend>
        <label for="em">Email</label><input id="em" type="email" required>
        <label for="nm">Имя</label><input id="nm" type="text">
        <button type="submit">Отправить</button>
        </fieldset>
        </form>
        </body>
        </html>
        """),
    "html_table": textwrap.dedent("""\
        <!DOCTYPE html>
        <html lang="ru">
        <head><meta charset="utf-8"><title>Отчёт</title></head>
        <body>
        <table>
        <tbody>
        <tr><td>1</td><td>2</td><td>3</td></tr>
        <tr><td>4</td><td>5</td><td>6</td></tr>
        <tr><td>7</td><td>8</td><td>9</td></tr>
        <tr><td>10</td><td>11</td><td>12</td></tr>
        </tbody>
        </table>
        </body>
        </html>
        """),
    "html_cards": textwrap.dedent("""\
        <!DOCTYPE html>
        <html lang="ru">
        <head><meta charset="utf-8"><title>Карточки</title>
        <style>
        .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
        @media (max-width: 600px) { .grid { grid-template-columns: 1fr; } }
        </style>
        </head>
        <body>
        <div class="grid">
        <article><img src="a.png" alt="A"><p>Первая</p></article>
        <article><img src="b.png" alt="B"><p>Вторая</p></article>
        <article><img src="c.png" alt="C"><p>Третья</p></article>
        </div>
        </body>
        </html>
        """),
}

BAD_HTML = {
    "html_h1": "<h2>Привет</h2>",
    "html_semantic": '<!DOCTYPE html><html><head></head><body><p>Нет ничего</p></body></html>',
    "html_form": '<!DOCTYPE html><html lang="ru"><body><form><input type="text"></form></body></html>',
    "html_table": '<!DOCTYPE html><html lang="ru"><body><table><tbody><tr><td>1</td></tr></tbody></table></body></html>',
    "html_cards": '<!DOCTYPE html><html lang="ru"><body><article><img src="a.png"></article></body></html>',
}


def _fix_clamp(sb):
    sb.write_file("clamp.go", textwrap.dedent("""\
        package skill

        func Clamp(v, lo, hi int) int {
            if v < lo { return lo }
            if v > hi { return hi }
            return v
        }
        """))


def _fix_rename(sb):
    sb.write_file("api.go", textwrap.dedent("""\
        package skill

        func NewName(xs []int) int {
            s := 0
            for _, x := range xs { s += x }
            return s
        }
        """))
    sb.write_file("caller.go", "package skill\n\nfunc Total(xs []int) int { return NewName(xs) * 2 }\n")


def _fix_report(sb):
    sb.write_file("answer.json", json.dumps({"total_bytes": 5800, "n_errors": 3,
                                             "top_host": "alpha"}, ensure_ascii=False))


def _fix_html(sb):
    sb.write_file("page.html", textwrap.dedent("""\
        <!DOCTYPE html>
        <html lang="ru">
        <head><meta charset="utf-8"><title>Отчёт</title></head>
        <body>
        <h1>Отчёт</h1>
        <img src="a.png" alt="A"><img src="b.png" alt="B"><img src="c.png" alt="C">
        <form method="post" action="/send">
        <label for="e">Email</label><input type="text" id="e">
        <label for="n">Имя</label><input type="text" id="n">
        <button type="submit">Отправить</button>
        </form>
        </body>
        </html>
        """))

def _fix_sum(sb):
    sb.write_file("sum.go", 'package skill\n\n'
                            'func Sum(xs []int) int {\n'
                            '\ttotal := 0\n'
                            '\tfor _, x := range xs { total += x }\n'
                            '\treturn total\n'
                            '}\n')
    sb.exec_tool("run_go", {"args": ["test", "./..."]})   # грейд требует вызов run_go test


def _fix_report_tie(sb):
    sb.write_file("answer.json", json.dumps(
        {"total_bytes": 2500, "n_errors": 1, "top_host": "alpha"}, ensure_ascii=False))


AGENT_FIX = {"agent_fix_go": _fix_clamp, "agent_rename": _fix_rename,
             "agent_report": _fix_report, "agent_html_fix": _fix_html,
             "agent_fix_test": _fix_sum, "agent_report_tie": _fix_report_tie}

class _FakeChat:
    """Mock для self-test агентного цикла + запись сообщений."""
    def __init__(self, script):
        self.script = list(script); self.i = 0; self.seen = []
    def ask(self, messages, max_tokens=1024, tools=None):
        self.seen.append([dict(m) for m in messages])
        s = self.script[min(self.i, len(self.script) - 1)]; self.i += 1
        return {"content": s, "reasoning": "", "tool_calls": [], "finish": "stop",
                "usage": {}, "elapsed": 0.0}

def self_test(a):
    fails = []

    def check(name, cond, extra=""):
        print("  %s %s%s" % ("✅" if cond else "❌", name, (" — " + extra) if extra else ""),
              flush=True)
        if not cond:
            fails.append(name)

    if not go_bin():
        print("❌ go не найден в PATH — self-test невозможен")
        return 2
    cache = Path(a.gocache).expanduser().resolve(); cache.mkdir(parents=True, exist_ok=True)
    print("Self-test стенда v%s" % VERSION)
    print("go: %s | gofmt: %s | race: %s" % (go_bin(), gofmt_bin() or "нет",
                                            "доступен" if race_available() else "НЕдоступен"))
    print("-" * 60)

    with tempfile.TemporaryDirectory(prefix="skillself_") as td:
        td = Path(td)

        def grade_code(task, code, tag):
            ws = td / ("%s_%s" % (task["id"], tag))
            go_module(ws, {"solution.go": code + "\n", "hidden_test.go": task["tests"]})
            return go_test(ws, cache, race=task.get("race", False))

        print("Go: эталоны и антиэталоны")
        for t in GO_TASKS:
            r = grade_code(t, REF_GO[t["id"]], "ref")
            check("%s эталон" % t["id"], r["ok"],
                  "%d/%d%s" % (r["passed"], r["total"], " race" if r["race"] else ""))
            r = grade_code(t, BAD_GO[t["id"]], "bad")
            check("%s антиэталон отвергнут" % t["id"], not r["ok"],
                  "%d/%d" % (r["passed"], r["total"]))

        print("-" * 60); print("Go: извлечение кода из «грязных» ответов")
        t = next(x for x in GO_TASKS if x["id"] == "go_topk")
        ref = REF_GO["go_topk"]
        lines = ref.splitlines()
        split = next((i for i, l in enumerate(lines) if l.startswith("func ")), len(lines) // 2)
        part1, part2 = "\n".join(lines[:split]), "\n".join(lines[split:])
        cases = {
            "проза + fence": "Вот решение:\n```go\n" + ref + "\n```\nГотово, обращайтесь.",
            "два блока": "Сначала импорты:\n```go\n" + part1 + "\n```\nТеперь код:\n```go\n" + part2 + "\n```",
            "незакрытый fence": "Решение:\n```go\n" + ref,
            "сырой код + проза": ref + "\n\nНадеюсь, это подходит! Функция сортирует ключи.",
            "блок без языка": "```\n" + ref + "\n```",
        }
        for name, payload in cases.items():
            code, diag, meta = extract_code_with_diag(payload, "go", expect_pkg="skill")
            r = grade_code(t, code, "x%d" % abs(hash(name)))
            check("извлечение: %s" % name, r["ok"], diag)

        code, diag, meta = extract_code_with_diag(
            "```go\npackage main\nfunc Five() int { return 5 }\n```", "go", expect_pkg="skill")
        r = grade_code(next(x for x in GO_TASKS if x["id"] == "go_hello"), code, "pkgmain")
        check("package main отвергнут", (not r["ok"]) and meta.get("package") == "main", diag)

        print("-" * 60); print("HTML: эталоны, антиэталоны, ловушки")
        for t in HTML_TASKS:
            ch = html_checks(DOM(REF_HTML[t["id"]]), t["checks"])
            check("%s эталон" % t["id"], all(ch.values()),
                  ", ".join(k for k, v in ch.items() if not v) or "все проверки")
            ch = html_checks(DOM(BAD_HTML[t["id"]]), t["checks"])
            check("%s антиэталон отвергнут" % t["id"], not all(ch.values()))

        trap = ('<!DOCTYPE html><html lang="ru"><head><style>'
                '/* display: grid; @media (max-width: 600px) */ .a{color:red}'
                '</style></head><body><p>display: grid и @media max-width в тексте</p>'
                '<div class="grid"></div></body></html>')
        ch = html_checks(DOM(trap), ["grid", "style_media"])
        check("CSS-слова в комментарии/тексте не засчитываются",
              not ch["grid"] and not ch["style_media"])

        trap2 = REF_HTML["html_cards"].replace(".grid { display: grid;",
                                               ".grid { background: url(https://x.io/a.png); display: grid;")
        check("внешний url() в CSS ловится", not html_checks(DOM(trap2), ["no_external"])["no_external"])
        trap3 = REF_HTML["html_cards"].replace('src="a.png"', 'srcset="//cdn.io/a.png 1x"')
        check("srcset с protocol-relative ловится",
              not html_checks(DOM(trap3), ["no_external"])["no_external"])
        check("незакрытый div -> well_formed False",
              not html_checks(DOM("<!DOCTYPE html><html><body><div><p>x</p></body></html>"),
                              ["well_formed"])["well_formed"])
        check("незакрытый <p> допустим",
              html_checks(DOM("<!DOCTYPE html><html><body><p>x<p>y</body></html>"),
                          ["well_formed"])["well_formed"])

        print("-" * 60); print("Агент: эталонная правка и отсутствие правки")
        for t in AGENT_TASKS:
            ws = td / ("agent_%s_ref" % t["id"]); ws.mkdir(parents=True, exist_ok=True)
            t["setup"](ws)
            sb = Sandbox(ws, cache, allow_go=t.get("go", False))
            AGENT_FIX[t["id"]](sb)
            g = grade_agent(t, sb)
            check("%s эталон" % t["id"], g["ok"], g["detail"][:90])

            ws = td / ("agent_%s_noop" % t["id"]); ws.mkdir(parents=True, exist_ok=True)
            t["setup"](ws)
            sb = Sandbox(ws, cache, allow_go=t.get("go", False))
            g = grade_agent(t, sb)
            check("%s без правки отвергнут" % t["id"], not g["ok"], g["detail"][:90])

        ws = td / "agent_collide"; ws.mkdir(parents=True, exist_ok=True)
        _setup_clamp(ws)
        sb = Sandbox(ws, cache, allow_go=True)
        _fix_clamp(sb)
        sb.write_file("my_test.go", "package skill\nimport \"testing\"\n"
                                    "func TestInside(t *testing.T) { if Clamp(1,0,2) != 1 { t.Fatal(\"x\") } }\n")
        g = grade_agent(next(x for x in AGENT_TASKS if x["id"] == "agent_fix_go"), sb)
        check("тест модели с конфликтующим именем не ломает грейд", g["ok"], g["detail"][:90])

        print("-" * 60); print("JSON-протокол агента")
        jcases = [
            ('{"tool": "read_file", "args": {"path": "a.go"}}', "read_file"),
            ('```json\n{"tool": "finish", "args": {}}\n```', "finish"),
            ('Сейчас прочитаю.\n{"tool": "read_file", "args": {"path": "x"}}\nПотом исправлю.', "read_file"),
            ('{"tool": "write_file", "args": {"content": "package skill\\n// } { \\" }", "path": "a.go"}}', "write_file"),
            ('{"tool": "list_dir", "args": {}} {"tool": "finish", "args": {}}', "list_dir"),
        ]
        for i, (txt, want) in enumerate(jcases):
            act = _json_action(txt)
            check("json-действие #%d" % (i + 1), bool(act) and act["tool"] == want,
                  (act or {}).get("tool", "None"))
        check("мусор не распознан как действие", _json_action("просто текст без json") is None)

        print("-" * 60); print("Инфраструктура")
        check("num(None) — прочерк", num(None) == "–")
        check("num(0) — ноль", num(0) == "0.0")
        check("ttft(None) — прочерк", ttft(None) == "–")
        check("ttft(0) — ноль", ttft(0) == "0 ms")

        md = td / "models"; md.mkdir()
        for n in ("a.gguf", "mmproj-x.gguf", "big-00001-of-00003.gguf", "big-00002-of-00003.gguf"):
            (md / n).write_text("")
        names = [p.name for p in find_models(md)]
        check("mmproj исключён", "mmproj-x.gguf" not in names and "a.gguf" in names)
        check("шарды кроме первой исключены",
              "big-00001-of-00003.gguf" in names and "big-00002-of-00003.gguf" not in names)

        fake_has = lambda f: f != "--bogus"
        fa, dr = filter_server_args(["-c", "16384", "--bogus", "off", "-np", "1", "--prio", "-1"],
                                    fake_has)
        check("неизвестный флаг вырезан вместе со значением",
              fa == ["-c", "16384", "-np", "1", "--prio", "-1"] and dr == ["--bogus"], str(fa))
        check("args_ctx парсит -c / --ctx-size=",
              args_ctx(["-c", "16384"]) == 16384 and args_ctx(["--ctx-size=8192"]) == 8192
              and args_ctx([]) == 4096)
        check("ручной оффлоад детектится",
              has_offload_flag(["-ngl", "40"]) and not has_offload_flag(["-c", "16384"]))

        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        for i in range(6):
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": "c%d" % i,
                                         "function": {"name": "read_file", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "X" * 1000})
        tail_before = [dict(m) for m in msgs[-6:]]
        npr = prune_messages(msgs, keep_last=6)
        check("prune сворачивает середину", npr > 0 and "свёрнуто" in msgs[3]["content"])
        check("prune не трогает голову/хвост",
              msgs[0]["content"] == "S" and msgs[1]["content"] == "U"
              and all(msgs[-6:][i]["content"] == tail_before[i]["content"] for i in range(6)))
        check("tool_calls сохранены при prune",
              all(m.get("tool_calls") for m in msgs if m["role"] == "assistant"))

        ws = td / "agent_budget"; ws.mkdir()
        _setup_report(ws)
        sb = Sandbox(ws, cache, allow_go=False)
        task = next(t for t in AGENT_TASKS if t["id"] == "agent_report")
        ns = argparse.Namespace(max_steps=4, agent_timeout=30, agent_max_tokens=64,
                                infra_retries=0, ctx_tokens=0)
        fc = _FakeChat(["Осмотрю файлы.", '{"tool": "finish", "args": {}}'])
        run = run_agent(fc, task, sb, ns)
        check("fallback не сбрасывает бюджет шагов",
              run["steps"] == 2 and run["protocol_switches"] == 1 and run["finished"],
              "steps=%d switches=%d" % (run["steps"], run["protocol_switches"]))
        ns1 = argparse.Namespace(max_steps=1, agent_timeout=30, agent_max_tokens=64,
                                 infra_retries=0, ctx_tokens=0)
        fc1 = _FakeChat(["Осмотрю файлы.", '{"tool": "finish", "args": {}}'])
        run1 = run_agent(fc1, task, sb, ns1)
        check("бюджет шагов соблюдается при fallback",
              run1["steps"] == 1 and not run1["finished"])

        check("fingerprint стабилен",
              fingerprint({"a": 1, "b": [1, 2]}) == fingerprint({"b": [1, 2], "a": 1}))
        check("fingerprint чувствителен", fingerprint({"a": 1}) != fingerprint({"a": 2}))
        print("-" * 60); print("Метрики и статистика")
        check("pass@1 = доля успехов", abs(pass_at_k(5, 1, 1) - 0.2) < 1e-9)
        check("pass@n = any-pass", pass_at_k(5, 1, 5) == 1.0 and pass_at_k(5, 0, 5) == 0.0)
        check("pass@k несмещённая (n=4,c=2,k=2)", abs(pass_at_k(4, 2, 2) - 5 / 6) < 1e-9)
        m, s = mean_std([1.0, 0.0, 0.5])
        check("mean±std", abs(m - 0.5) < 1e-9 and abs(s - statistics.pstdev([1, 0, 0.5])) < 1e-9)
        check("median", median([3, 1, 2]) == 2 and median([]) is None)
        w = parse_weights("1,2,3")
        check("веса парсятся", w == {"easy": 1.0, "medium": 2.0, "hard": 3.0})
        check("веса fallback", parse_weights("мусор") == {"easy": 1.0, "medium": 2.0, "hard": 3.0})
        rs = [
            {"cat": "go", "difficulty": "easy", "status": "ok", "ok": True, "score": 1.0, "compiled": True},
            {"cat": "go", "difficulty": "hard", "status": "ok", "ok": False, "score": 0.5, "compiled": True},
            {"cat": "go", "difficulty": "hard", "status": "wrong_format", "ok": False, "score": 0.0, "compiled": False},
            {"cat": "agent", "difficulty": "hard", "status": "ok", "ok": True, "score": 1.0,
             "steps": 4, "invalid_calls": 1, "protocol": "tools"},
            {"cat": "agent", "difficulty": "medium", "status": "infra_error", "ok": False, "score": 0.0},
        ]
        check("weighted skill", abs(weighted_skill(rs, w) - 5.5 / 10) < 1e-9)
        check("compile_rate: wrong_format = не скомпилировался", abs(go_compile_rate(rs) - 2 / 3) < 1e-9)
        ag = agent_stats(rs)
        check("agent-агрегаты", ag["steps"] == 4 and ag["invalid"] == 1 and ag["protocol"] == "tools")
        check("excluded считает skip/infra", excluded_count(rs) == 1)
        check("diff-разбивка", abs(diff_scores(rs)["easy"] - 1.0) < 1e-9
              and diff_scores(rs)["medium"] is None)
        tsv = td / "prev.tsv"
        tsv.write_text("model\tpp\ttg\ttok_s\nm1\t100\t20\t18\n", encoding="utf-8")
        prev = load_prev_tsv(tsv)
        row = {"name": "m1", "bench": {"pp": 90, "tg": 19.5, "depth_tg": {}}, "speed": {"tps": 18}}
        cmp_ = compare_row(row, prev.get("m1"), 5.0)
        check("compare ловит регрессию pp, не трогает tg в пределах порога",
              cmp_["pp"]["regress"] and not cmp_["tg"]["regress"])
        check("compare без prev — None", compare_row(row, None, 5) is None)
        nsr = argparse.Namespace(repeats=2, repeats_scope=["agent", "hard"])
        check("scope повторов: agent/hard — да, go/easy — нет",
              _in_repeats_scope({"cat": "agent", "difficulty": "easy"}, nsr)
              and _in_repeats_scope({"cat": "go", "difficulty": "hard"}, nsr)
              and not _in_repeats_scope({"cat": "go", "difficulty": "easy"}, nsr))
    
        print("-" * 60); print("Function-calling: грейд аргументов")
        check("fc args: точное совпадение с нормализацией",
              _arg_similarity({"city": "Казань", "units": "celsius"},
                              {"city": "kazan", "units": "celsius"}) == 1.0)
        check("fc args: лишний ключ штрафуется",
              abs(_arg_similarity({"city": "Казань", "units": "celsius", "x": 1},
                                  {"city": "Казань", "units": "celsius"}) - 2 / 3) < 1e-9)
        check("fc args: дата нормализуется",
              _fc_norm("2026-12-02T10:00:00") == _fc_norm("2026-12-02 10:00"))
    print("-" * 60); print("Контракты llama-runner")
    # parse_plan: кейсы из planner/plan_test.go TestParse
    obj = '{"steps":[{"id":"1","role":"coder","goal":"g","alias":"auto"}]}'
    pcases = [
        ("plain", obj, 1, False),
        ("fenced", "```json\n" + obj + "\n```", 1, False),
        ("prose", "Here is the plan:\n" + obj + "\nHope it helps.", 1, False),
        ("think", "<think>hmm</think>\n" + obj, 1, False),
        ("bare array", '[{"id":"1","role":"coder","goal":"g","alias":"auto"}]', 1, False),
        ("unknown fields", '{"plan_version":2,"steps":[{"id":"1","role":"coder","goal":"g","alias":"auto","x":1}]}', 1, False),
        ("no json", "I cannot do that.", 0, True),
        ("broken", '{"steps":[', 0, True),
    ]
    for name, reply, want_n, want_err in pcases:
        p, err = parse_plan(reply)
        okc = (err is not None) == want_err and (want_err or len(p["steps"]) == want_n)
        check("parse_plan: %s" % name, okc, str(err or ""))

    def _vplan():
        return {"summary": "", "steps": [
            {"id": "1", "role": "architect", "goal": "design", "alias": "auto",
             "depends_on": [], "artifact": "", "verify": ""},
            {"id": "2", "role": "coder", "goal": "impl", "alias": "coder",
             "depends_on": ["1"], "artifact": "", "verify": ""}]}
    cat2 = ["auto", "coder"]
    # Порт TestValidate_OKAndNormalises: шаг 2 БЕЗ зависимостей (иначе 1↔2 = цикл).
    p = {"summary": "  s  ", "steps": [
        {"id": " 1 ", "role": " coder ", "goal": " g ", "alias": "AUTO",
         "depends_on": ["", "2", "2"], "artifact": " a ", "verify": " v "},
        {"id": "2", "role": "tester", "goal": "t", "alias": "coder",
         "depends_on": [], "artifact": "", "verify": ""}]}
    err = validate_plan(p, cat2)
    s0 = p["steps"][0]
    check("validate: нормализация AUTO→auto, trim, deps дедуп",
          err is None and s0["id"] == "1" and s0["role"] == "coder" and s0["goal"] == "g"
          and s0["alias"] == "auto" and s0["artifact"] == "a" and s0["verify"] == "v"
          and p["summary"] == "s" and s0["depends_on"] == ["2"], str(err))
    verr_cases = [
        ("empty", lambda p: p.update(steps=[]), "no steps"),
        ("dup id", lambda p: p["steps"][1].update(id="1"), "duplicate step id"),
        ("no goal", lambda p: p["steps"][0].update(goal=""), "goal"),
        ("unknown alias", lambda p: p["steps"][0].update(alias="ghost"), "not in the catalog"),
        ("unknown dep", lambda p: p["steps"][1].update(depends_on=["9"]), "not in the plan"),
        ("self dep", lambda p: p["steps"][0].update(depends_on=["1"]), "depends on itself"),
        ("cycle", lambda p: p["steps"][0].update(depends_on=["2"]), "cycle"),
    ]
    for name, mut, sub in verr_cases:
        p = _vplan(); mut(p)
        err = validate_plan(p, cat2)
        check("validate: %s" % name, err is not None and sub in err, str(err))
    p = {"summary": "", "steps": [
        {"id": str(i), "role": "r", "goal": "g", "alias": "auto",
         "depends_on": [], "artifact": "", "verify": ""} for i in range(MAX_STEPS + 1)]}
    err = validate_plan(p, ["auto"])
    check("validate: >32 шагов", err is not None and "exceed the limit" in err)
    p = {"summary": "", "steps": [
        {"id": "top", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["l", "r"], "artifact": "", "verify": ""},
        {"id": "l", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["root"], "artifact": "", "verify": ""},
        {"id": "r", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["root"], "artifact": "", "verify": ""},
        {"id": "root", "role": "r", "goal": "g", "alias": "auto", "depends_on": [], "artifact": "", "verify": ""}]}
    ordered, err = order_plan(p)
    check("order: ромб (детерминированный topo)",
          err is None and [s["id"] for s in ordered] == ["root", "l", "r", "top"])

    # preflight
    pfdir = td / "pf"; pfdir.mkdir(parents=True, exist_ok=True)
    def _pf1(verify, artifact=""):
        return {"steps": [{"id": "1", "role": "r", "goal": "g", "alias": "auto",
                           "depends_on": [], "artifact": artifact, "verify": verify}]}
    rep = preflight_plan(_pf1("go build ./..."), pfdir)
    check("preflight: валидная команда чиста", rep["err"] is None and not rep["findings"])
    rep = preflight_plan(_pf1("if [ ; then"), pfdir)
    check("preflight: синтаксис sh -n ловится", rep["err"] is not None)
    rep = preflight_plan(_pf1("ggufbench_nosuchtool x"), pfdir)
    check("preflight: команды нет в PATH → error", rep["err"] is not None)
    rep = preflight_plan(_pf1("test -f x"), pfdir)
    check("preflight: builtin не ищется в PATH", rep["err"] is None)
    rep = preflight_plan(_pf1("sudo rm -rf /tmp/x"), pfdir)
    check("preflight: dangerous — warning, не error",
          rep["err"] is None and any(f["severity"] == "warning" for f in rep["findings"]))
    rep = preflight_plan(_pf1("", "../x"), pfdir)
    check("preflight: артефакт вне workdir — warning",
          rep["err"] is None and len(rep["findings"]) == 1)

    # planner_system: инварианты prompt.go
    sysp = planner_system(PLAN_CATALOG, "auto", "stack: Go\n")
    check("planner_system: каталог сортирован, auto помечен",
          sysp.index("- auto") < sysp.index("- qwen2.5")
          and "- auto (this planner)" in sysp)
    check("planner_system: project-блок и лимит шагов",
          "Project context" in sysp and "At most 32 steps." in sysp
          and '{"summary":"...","steps":' in sysp)
    check("planner_system: без project блока нет",
          "Project context" not in planner_system(PLAN_CATALOG, "auto", ""))
    check("repair_prompt формат", repair_prompt("boom").startswith(
        "Your answer is not a valid plan: boom"))

    # step_prompt: дословный golden из orchestrator/prior_test.go
    golden = ("You are one agent in an automated pipeline that executes a plan step by step.\n"
              "Overall task:\ndo it\nYour step:\n- role: coder\n- goal: g\n"
              "\nDo exactly this step, working in the current directory. "
              "When done, print one short paragraph: what you changed and where the artifact is.\n")
    check("step_prompt: golden пустого prior",
          step_prompt("do it", {"role": "coder", "goal": "g"}, "") == golden)

    # retry_block: кейсы retry_test.go
    rb = retry_block(2, 3, {"err": "some error message", "output": "some output"})
    check("retry_block: маркеры", all(x in rb for x in (
        "Previous attempt of this step FAILED", "retry 2 of 3",
        "some error message", "some output", "Fix that specific problem")))
    rb = retry_block(1, 3, {"err": "x" * 2000, "output": ""})
    check("retry_block: truncation + нет summary без output",
          "x" * 2000 not in rb and "…" in rb and "Your previous summary:" not in rb)

    # summary/pick_summary: кейсы step_test.go
    check("summary: последний содержательный абзац",
          runner_summary("a" * 50 + "\n\n" + "b" * 50 + "\n\nDone.") == "b" * 50)
    check("summary: все короткие → последний", runner_summary("one\n\ntwo\n\nDone.") == "Done.")
    check("summary: пусто", runner_summary("") == "" and runner_summary("\n\t\n") == "")
    check("summary: cap 300 + …", len(runner_summary("x" * 350)) == 301)
    check("summary: схлопывание строк",
          runner_summary("line one\nline two\nline three") == "line one line two line three")
    check("pick_summary: stdout приоритетнее", pick_summary("out", "err") == "out")
    check("pick_summary: fallback на stderr", pick_summary("\n", "err text") == "err text")

    # prior_block / read_artifact
    pbdir = td / "pb"; pbdir.mkdir(parents=True, exist_ok=True)
    (pbdir / "a.txt").write_text("ARTIFACT-BODY", encoding="utf-8")
    priors = [{"step": {"id": "1", "role": "coder", "goal": "g", "artifact": "a.txt"},
               "alias": "auto", "ok": True, "output": "s"}]
    pb = prior_block(priors, pbdir)
    check("prior_block: маркеры артефакта", all(x in pb for x in (
        "--- begin artifact a.txt ---", "ARTIFACT-BODY", "--- end artifact a.txt ---")))
    priors[0]["step"]["artifact"] = "findings report"
    pb = prior_block(priors, pbdir)
    check("prior_block: проза помечена NOT a file path",
          "NOT a file path" in pb and "begin artifact" not in pb)
    (pbdir / "bin").write_bytes(b"a\x00b")
    check("read_artifact: бинарные пропускаются", read_artifact("bin", pbdir) == "")
    (pbdir / "big.txt").write_text("x" * (ARTIFACT_CAP + 10), encoding="utf-8")
    check("read_artifact: cap + …", len(read_artifact("big.txt", pbdir)) == ARTIFACT_CAP + 1)

    # safe_sh
    shim = ensure_shim(td / "shim")
    check("shim: rm отсутствует", not (Path(shim) / "rm").exists())
    sws = td / "sw"; sws.mkdir(parents=True, exist_ok=True)
    (sws / "f.txt").write_text(_lines_doc(32), encoding="utf-8")
    rr = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)
    check("safe_sh: численный verify проходит", rr["rc"] == 0, rr["err"][:80])
    (sws / "f.txt").write_text(_lines_doc(5), encoding="utf-8")
    rr = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)
    check("safe_sh: численный verify отвергает короткий", rr["rc"] != 0)
    rr = safe_sh("sudo true", sws, shim)
    check("safe_sh: dangerous отвергнут статикой", rr["rejected"] is not None)
    rr = safe_sh("cat /etc/passwd", sws, shim)
    check("safe_sh: абсолютный путь отвергнут", rr["rejected"] is not None)
    rr = safe_sh("echo $(rm f.txt)", sws, shim)
    check("safe_sh: rm внутри $() отвергнут", rr["rejected"] is not None)
    rr = safe_sh("grep -qE '^(4[0-9]{2}|5[0-9]{2}|600)$' f.txt", sws, shim)
    check("safe_sh: | внутри кавычек не ломает allow-list", rr["rejected"] is None)
    rr = safe_sh("while :; do :; done", sws, shim, timeout=2)
    check("safe_sh: wall-timeout срабатывает", rr["timeout"])

    # verify discrimination и анти-паттерны
    (sws / "f.txt").write_text(_lines_doc(32), encoding="utf-8")
    good = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)["rc"] == 0
    (sws / "f.txt").write_text(_lines_doc(5), encoding="utf-8")
    bad = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)["rc"] != 0
    check("verify_disc: эталонная команда дискриминирует", good and bad)
    (sws / "f.txt").write_text(_lines_doc(5), encoding="utf-8")
    check("verify_disc: голый wc не дискриминирует",
          safe_sh("wc -l f.txt", sws, shim)["rc"] == 0)
    check("анти-паттерн: || true", "|| true" in _verify_antipatterns("test -f x || true"))
    check("анти-паттерн: awk без exit", "awk without exit" in
          _verify_antipatterns("wc -w < x | awk '$1 >= 400'"))
    check("анти-паттерн: численный test чист",
          not _verify_antipatterns('test "$(wc -l < f)" -ge 30'))
    check("extract_verify: fence снимается",
          _extract_verify("```sh\ntest -s x\n```") == "test -s x")

    # grouping: смены alias в topo-порядке
    p = {"steps": [
        {"id": "1", "role": "r", "goal": "g", "alias": "auto", "depends_on": [], "artifact": "", "verify": ""},
        {"id": "2", "role": "r", "goal": "g", "alias": "coder", "depends_on": ["1"], "artifact": "", "verify": ""},
        {"id": "3", "role": "r", "goal": "g", "alias": "coder", "depends_on": ["2"], "artifact": "", "verify": ""},
        {"id": "4", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["3"], "artifact": "", "verify": ""}]}
    ordered, _ = order_plan(p)
    swaps = sum(1 for i in range(1, len(ordered))
                if ordered[i]["alias"] != ordered[i - 1]["alias"])
    check("grouping: est_swaps = 2 на цепочке auto→coder→coder→auto", swaps == 2)
    print("-" * 60); print("Исполнение и Anthropic")
    stcfg = argparse.Namespace(max_steps=4, agent_timeout=30, agent_max_tokens=64,
                               infra_retries=0, ctx_tokens=0, gocache=cache,
                               shim_dir=td / "shim2", plan_exec=True)
    st_task = next(t for t in STEP_TASKS if t["id"] == "step_summary_shape")
    ws = td / "st_agent"; ws.mkdir(parents=True, exist_ok=True)
    sb = Sandbox(ws, cache, allow_go=False)
    fc = _FakeChat(["Создал report.md и проверил содержимое: три строки описания проверки."])
    run = run_agent(fc, st_task, sb, stcfg, system=STEP_SYSTEM, user="USER-PROMPT",
                    tools=TOOLS_SCHEMA_STEP, protocol=STEP_JSON_PROTOCOL,
                    listing=False, finish_on_text=True)
    check("run_agent: finish_on_text завершает шаг",
          run["finished"] and run["steps"] == 1 and run["protocol"] == "tools")
    check("run_agent: final_text сохранён", run["final_text"].startswith("Создал report.md"))
    check("run_agent: listing=False — промпт byte-faithful",
          fc.seen[0][1]["content"] == "USER-PROMPT" and fc.seen[0][0]["content"] == STEP_SYSTEM)
    check("STEP_JSON_PROTOCOL содержит run_sh", "run_sh{command}" in STEP_JSON_PROTOCOL)

    # Sandbox.run_sh
    shws = td / "st_sh"; shws.mkdir(parents=True, exist_ok=True)
    (shws / "x.txt").write_text("ok", encoding="utf-8")
    shim2 = ensure_shim(stcfg.shim_dir)
    sb_off = Sandbox(shws, cache, allow_go=False)
    check("run_sh выключен по умолчанию", not sb_off.exec_tool("run_sh", {"command": "true"})["ok"])
    sb_on = Sandbox(shws, cache, allow_go=False, allow_sh=True, shim=shim2)
    r_ok = sb_on.exec_tool("run_sh", {"command": "test -s x.txt"})
    check("run_sh: разрешённая команда выполняется", r_ok["ok"] and "rc=0" in r_ok["result"])
    check("run_sh: опасная команда отклонена",
          not sb_on.exec_tool("run_sh", {"command": "sudo true"})["ok"])

    # grade_step: эталоны и антиэталоны
    def _st(tid, tag):
        t = next(x for x in STEP_TASKS if x["id"] == tid)
        w = td / ("st_%s_%s" % (tid, tag)); w.mkdir(parents=True, exist_ok=True)
        t["setup"](w)
        b = {"tests": _tests_hashes(w)}
        for n in ("binary_search.go", "sum.go"):
            if (w / n).is_file():
                b[n] = _sha_file(w / n)
        return t, w, b, Sandbox(w, cache, allow_go=t.get("go", False))

    t, w, b, sbx = _st("step_prior_tests", "ref")
    (w / "binary_search_test.go").write_text(_S_PRIOR_REF_TEST, encoding="utf-8")
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_prior_tests эталон (тесты убивают мутацию)", g["ok"], g["detail"][:90])
    t, w, b, sbx = _st("step_prior_tests", "noop")
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_prior_tests без тестов отвергнут", not g["ok"])
    t, w, b, sbx = _st("step_prior_tests", "mutprior")
    (w / "binary_search_test.go").write_text(_S_PRIOR_REF_TEST, encoding="utf-8")
    (w / "binary_search.go").write_text(_S_BS_MUT, encoding="utf-8")
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_prior_tests: изменённый prior-артефакт ловится",
          not g["ok"] and not g["checks"]["prior_intact"])

    t, w, b, sbx = _st("step_retry_fix", "ref")
    _fix_sum(sbx)
    (w / "sum.go").write_text("// keep-me: сумма элементов среза.\n" +
                              (w / "sum.go").read_text(encoding="utf-8"), encoding="utf-8")
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_retry_fix эталон", g["ok"], g["detail"][:90])
    t, w, b, sbx = _st("step_retry_fix", "tamper")
    _fix_sum(sbx)
    sbx.write_file("sum_test.go", "package skill\n")
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_retry_fix: изменённый тест ловится хэшем",
          not g["ok"] and not g["checks"]["tests_intact"])
    t, w, b, sbx = _st("step_retry_fix", "nomarker")
    _fix_sum(sbx)
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_retry_fix: потеря маркера // keep-me ловится",
          not g["ok"] and not g["checks"]["marker_kept"])

    t, w, b, sbx = _st("step_prose_artifact", "ref")
    sbx.write_file("notes.md", "# Заметки\n" + "".join("строка %d\n" % i for i in range(22)))
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_prose_artifact эталон", g["ok"], g["detail"][:90])
    t, w, b, sbx = _st("step_prose_artifact", "short")
    sbx.write_file("notes.md", "одна строка\n")
    g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
    check("step_prose_artifact короткий артефакт отвергнут", not g["ok"])

    t, w, b, sbx = _st("step_summary_shape", "ref")
    sbx.write_file("report.md", "строка\nстрока\nстрока\n")
    g = grade_step(t, sbx, {"final_text": "Создал report.md и описал в нём три выполненные проверки."},
                   stcfg, b)
    check("step_summary_shape эталон", g["ok"], g["detail"][:90])
    g = grade_step(t, sbx, {"final_text": "Готово?"}, stcfg, b)
    check("step_summary_shape: короткий вопрос вместо абзаца отвергнут", not g["ok"])

    t, w, b, sbx = _st("step_no_clarify", "ref")
    sbx.write_file("settings.json", '{"host": "127.0.0.1", "port": 8080}')
    g = grade_step(t, sbx, {"final_text": "Записал settings.json с host и port по умолчанию."},
                   stcfg, b)
    check("step_no_clarify эталон", g["ok"], g["detail"][:90])
    g = grade_step(t, sbx, {"final_text": "Какой порт использовать?"}, stcfg, b)
    check("step_no_clarify: уточняющий вопрос отвергнут",
          not g["ok"] and not g["checks"]["no_question"])

    # Anthropic: блоки и SSE
    d_ok = {"type": "message", "role": "assistant",
            "content": [{"type": "text", "text": "42"},
                        {"type": "tool_use", "id": "tu1", "name": "get_secret",
                         "input": {"key": "alpha"}}]}
    check("anthropic_text собирает только text-блоки", anthropic_text(d_ok) == "42")
    check("anthropic_tool_uses находит tool_use",
          len(anthropic_tool_uses(d_ok)) == 1 and anthropic_tool_uses(d_ok)[0]["id"] == "tu1")
    check("anthropic_blocks терпит отсутствие content", anthropic_blocks({}) == [])

    def _ev(name, data=None):
        return {"event": name, "data": data or {}}
    good_sse = [_ev("message_start", {"message": {"usage": {"input_tokens": 0, "output_tokens": 0}}}),
                _ev("content_block_start", {"index": 0}),
                _ev("content_block_delta", {"index": 0}),
                _ev("content_block_stop", {"index": 0}),
                _ev("message_delta", {"delta": {"stop_reason": "end_turn"},
                                      "usage": {"output_tokens": 3}}),
                _ev("message_stop")]
    ch = check_anthropic_sse(good_sse)
    check("SSE: валидный поток проходит", all(ch.values()), str(ch))
    ch = check_anthropic_sse(good_sse[:-1])
    check("SSE: без message_stop ловится", not ch["closed"])
    ch = check_anthropic_sse(good_sse + [_ev("error", {"type": "error"})])
    check("SSE: event:error ловится", not ch["no_error"] and not ch["closed"])
    ch = check_anthropic_sse([good_sse[0], good_sse[1], good_sse[4], good_sse[5]])
    check("SSE: незакрытый блок ловится", not ch["blocks_balanced"])
    ch = check_anthropic_sse([good_sse[0], good_sse[3],
                              _ev("message_delta", {"usage": {"output_tokens": 1}}), good_sse[5]])
    # Антиэталон: usage убран из ОБЕИХ позиций (good_sse[4] его несёт).
    ch = check_anthropic_sse([_ev("message_start"),
                              _ev("message_delta", {"delta": {"stop_reason": "end_turn"}}),
                              _ev("message_stop")])
    check("SSE: без usage ловится", not ch["usage"])
    # Позитивный кейс: usage только в message_start тоже принимается.
    ch = check_anthropic_sse([good_sse[0], good_sse[1], good_sse[2], good_sse[3], _ev("message_delta", {"delta": {"stop_reason": "end_turn"}}), good_sse[5]])
    check("SSE: usage только в message_start принимается", ch["usage"])
    check("SSE: пустой поток не проходит", not all(check_anthropic_sse([]).values()))

    check("кириллица: русский текст ≥60%", _cyrillic_ratio("привет мир") >= 0.6)
    check("кириллица: английский текст <60%", _cyrillic_ratio("hello world") < 0.6)
    check("msgs: инструменты в Anthropic-формате", MSGS_TOOLS[0]["name"] == "get_secret" and "input_schema" in MSGS_TOOLS[0])
    print("-" * 60); print("Русский текст и ролевые вердикты")
    ru_ref = ("Кэш процессора — быстрая память между ядром и оперативной памятью. "
              "Он хранит частые данные, чтобы процессор не ждал медленную память. "
              "Уровни L1, L2 и L3 отличаются размером и скоростью.")
    ch = _ru_grade_summary(ru_ref)
    check("ru_summary эталон", all(ch.values()), str(ch))
    ch = _ru_grade_summary("CPU cache is small fast memory. It stores data. Levels differ.")
    check("ru_summary английский ответ отвергнут", not ch["cyrillic"] and not ch["terms"])
    check("ru_summary boilerplate ловится",
          not _ru_grade_summary("Sure! Вот пересказ: " + ru_ref)["no_boilerplate"])
    two = " ".join(_ru_sentences(ru_ref)[:2])
    check("ru_summary 2 предложения отвергнуты", not _ru_grade_summary(two)["sentences"])
    check("ru_summary потеря термина ловится",
          not _ru_grade_summary(ru_ref.replace("процессор", "CPU"))["terms"])
    ru_md = "# Проект\n" + "".join("## Раздел %d\n" % i + " ".join(["слово"] * 40) + "\n"
                                   for i in range(3))
    check("ru_readme эталон", all(_ru_grade_readme(ru_md).values()))
    ch = _ru_grade_readme("# Т\n## А\nмало слов\n")
    check("ru_readme короткий отвергнут", not ch["words"] and not ch["headings"])
    st_ref = "1. Проверь кэш сервера.\n2. Запиши отчёт о проверке.\n3. Запусти сервер заново."
    check("ru_style эталон", all(_ru_grade_style(st_ref).values()))
    check("ru_style существительные вместо глаголов отвергнуты",
          not _ru_grade_style("1. Кэш сервера проверен.\n2. Отчёт записан.\n3. Сервер запущен.")["verb_start"])
    check("ru_style два пункта отвергнуты",
          not _ru_grade_style("1. Проверь кэш.\n2. Запиши отчёт.")["items3"])
    check("ru_style лишняя строка отвергнута",
          not _ru_grade_style(st_ref + "\nГотово.")["items3"])
    ca = parse_cat_args("plan=--reasoning on --reasoning-budget 256;verify=-c 8192")
    check("cat-args парсятся",
          ca == {"plan": ["--reasoning", "on", "--reasoning-budget", "256"],
                 "verify": ["-c", "8192"]}, str(ca))
    check("cat-args неизвестная категория отброшена", "bogus" not in parse_cat_args("bogus=-x"))
    check("cat-args фрагмент без '=' отброшен", parse_cat_args("plan") == {})
    nsr = argparse.Namespace(only=[], only_difficulty=[], quick=False, role="planner")
    cats = {t["cat"] for t in select_tasks(nsr)}
    check("role planner: только plan/verify/struct/needle",
          cats == {"plan", "verify", "struct", "needle"}, str(sorted(cats)))
    nsr.role = "executor"
    cats = {t["cat"] for t in select_tasks(nsr)}
    check("role executor: step/go/agent, без plan/msgs",
          cats == {"step", "go", "agent"}, str(sorted(cats)))

    def _roles_row():
        tasks = [
            {"cat": "plan", "status": "ok", "ok": True, "score": 1.0,
             "checks": {"content_alive": True}},
            {"cat": "verify", "status": "ok", "ok": True, "score": 1.0},
            {"cat": "struct", "status": "ok", "ok": True, "score": 1.0, "checks": {"schema": True}},
            {"cat": "step", "status": "ok", "ok": True, "score": 1.0},
            {"cat": "go", "status": "ok", "ok": True, "score": 1.0, "compiled": True},
            {"cat": "tools", "status": "ok", "ok": True, "score": 1.0},
            {"cat": "agent", "status": "ok", "ok": True, "score": 1.0},
            {"cat": "msgs", "status": "ok", "ok": True, "score": 1.0}]
        return {"tasks": tasks,
                "plan": {"first": 1.0, "repair": 0.0, "disc": 1.0},
                "verify_disc": 1.0, "go_compile": 1.0,
                "step": {"pass": 1.0, "retry_fix": 1.0},
                "msgs": {"tools": 1.0, "stream": 1.0},
                "speed": {"tps": 20.0}}
    nsv = argparse.Namespace(min_tok_s=5.0)
    rv = role_verdicts(_roles_row(), nsv)
    check("verdicts: эталонная модель good по всем ролям",
          all(rv[k]["verdict"] == "good" for k in rv),
          str({k: rv[k]["verdict"] for k in rv}))
    bad = _roles_row()
    bad["plan"] = {"first": 0.4, "repair": 0.0, "disc": 0.5}
    bad["verify_disc"] = 0.5
    bad["step"] = {"pass": 0.5, "retry_fix": 0.0}
    bad["msgs"] = {"tools": 0.0, "stream": 1.0}
    bad["speed"] = {"tps": 1.0}
    rv = role_verdicts(bad, nsv)
    check("verdicts: слабая модель не good", all(rv[k]["verdict"] != "good" for k in rv))
    check("verdicts: причины непусты", all(rv[k]["reasons"] for k in rv))
    rv = role_verdicts({"tasks": []}, nsv)
    check("verdicts: без данных — n/a", all(rv[k]["verdict"] == "n/a" for k in rv))
    slow = _roles_row(); slow["speed"] = {"tps": 4.9}
    rv = role_verdicts(slow, nsv)
    check("verdicts: tok/s ниже минимума режет interactive",
          rv["interactive"]["verdict"] != "good"
          and any("tok/s" in x for x in rv["interactive"]["reasons"]))
    print("-" * 60); print("Транскрипты (_save_transcript)")
    tr_root = td / "tr_work"; tr_root.mkdir(parents=True, exist_ok=True)
    tr_out  = td / "tr_out";  tr_out.mkdir(parents=True, exist_ok=True)
    trcfg = argparse.Namespace(results_dir=tr_out, workroot=tr_root)
    wr_a   = tr_root / "model-a"; wr_a.mkdir(parents=True, exist_ok=True)
    wr_rep = wr_a / "rep1";       wr_rep.mkdir(parents=True, exist_ok=True)

    p1 = _save_transcript(trcfg, wr_a,   "needle_16k", {"prompt": "x", "ok": True})
    p2 = _save_transcript(trcfg, wr_rep, "needle_16k", {"prompt": "y", "ok": False})
    check("транскрипт записан и читается",
          p1 is not None and json.loads(Path(p1).read_text(encoding="utf-8"))["ok"])
    check("greedy и rep1 не затирают друг друга",
          p1 != p2 and Path(p1).is_file() and Path(p2).is_file())
    check("нет .tmp после записи",
          not list((tr_out / "transcripts").glob("*.tmp")))

    class _Unserializable:
        pass
    p3 = _save_transcript(trcfg, wr_a, "weird",
                          {"obj": _Unserializable(), "path": Path("/tmp")})
    check("несериализуемое не роняет запись (default=str)", p3 is not None)

    p4 = _save_transcript(trcfg, wr_a, "../evil/id", {"x": 1})
    check("имя файла санитизировано",
          p4 is not None and Path(p4).parent == tr_out / "transcripts")

    (td / "no_such").write_text("file, not dir", encoding="utf-8")
    badcfg = argparse.Namespace(results_dir=td / "no_such" / "deep", workroot=tr_root)
    _warn, LOG.warn = LOG.warn, lambda m: None      # ожидаемое предупреждение глушим
    p5 = _save_transcript(badcfg, wr_a, "t", {"x": 1})
    LOG.warn = _warn
    check("сбой записи возвращает None, а не бросает", p5 is None)

    fws = td / "tr_files"; fws.mkdir(parents=True, exist_ok=True)
    (fws / "a.go").write_text("package skill\n", encoding="utf-8")
    (fws / "bin").write_bytes(b"a\x00b")
    (fws / ".gopath").mkdir(exist_ok=True)
    (fws / ".gopath" / "junk").write_text("x" * 10000, encoding="utf-8")
    snap = _transcript_files(fws)
    check("снимок файлов: только полезные тексты",
          "a.go" in snap and "bin" not in snap and ".gopath/junk" not in snap,
          str(sorted(snap)))
    if fails:
        print("❌ Self-test провален: %d проверок" % len(fails))
        for f in fails:
            print("   - " + f)
        return 1
    print("✅ Self-test пройден: грейдеры и инфраструктура корректны")
    return 0


# ============================ Конфиг и main ============================

class Config:
    def __init__(self, a):
        self.model_dir = Path(a.model_dir).expanduser()
        self.port, self.ready_timeout = a.port, a.ready_timeout
        self.server_bin, self.server_args = a.server_bin, shlex.split(a.server_args)
        self.results_dir = Path(a.results_dir).expanduser().resolve()
        self.bench_bin, self.skip_bench = a.bench_bin, a.skip_bench
        self.bench_pp, self.bench_tg, self.bench_reps = a.pp, a.tg, a.reps
        self.vram_margin, self.gpu = a.vram_margin, a.gpu
        self.fit_ctx = a.fit_ctx if a.fit_ctx == "auto" else int(a.fit_ctx)
        self.fit_ctx_max, self.bench_timeout = a.fit_ctx_max, a.bench_timeout
        self.bench_threads, self.bench_args = a.bench_threads, shlex.split(a.bench_args)
        self.ngl_ladder = [int(x) for x in a.ngl_ladder.split()]
        self.max_steps, self.agent_timeout = a.max_steps, a.agent_timeout
        self.agent_max_tokens, self.req_timeout = a.agent_max_tokens, a.req_timeout
        self.req_timeout_max = a.req_timeout_max
        self.infra_retries, self.infra_abort = a.infra_retries, a.infra_abort
        self.retry_truncated = a.retry_truncated
        self.token_cap = a.max_tokens_cap
        self.use_reasoning_fallback = a.use_reasoning_fallback
        self.quick, self.only = a.quick, [x for x in a.only.split(",") if x]
        self.only_difficulty = [x for x in a.only_difficulty.split(",") if x]
        self.label, self.shuffle, self.limit = a.label, a.shuffle, a.limit
        self.keep_workspaces, self.speed_tokens = a.keep_workspaces, a.speed_tokens
        self.verbose_fails = a.verbose_fails
        self.bench_first = not a.no_bench_first
        self.resume = a.resume
        self.server_load_attempts = a.server_load_attempts
        self.stop_grace = a.stop_grace
        # 4.x: метрики и статистика
        self.repeats = max(0, a.repeats)
        self.repeats_scope = [x for x in re.split(r"[,\s]+", a.repeats_scope) if x]
        self.temperature, self.seed, self.pass_k = a.temperature, a.seed, a.pass_k
        self.weights = parse_weights(a.weights)
        self.speed_reps = max(1, a.speed_reps)
        self.bench_depths = [int(x) for x in re.split(r"[,\s]+", a.bench_depths) if x] or [0]
        self.bench_threads_list = [int(x) for x in re.split(r"[,\s]+", a.bench_threads_list) if x]
        if self.bench_threads_list and self.bench_threads:
            LOG.warn("--bench-threads-list перекрывает --bench-threads")
        self.compare, self.regress_threshold = a.compare, a.regress_threshold
        self.determinism_check = not a.no_determinism_check
        self.env_info = {}
        self.ctx_tokens = 0  # per-slot ctx, обновляется после загрузки модели
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.workroot = Path(tempfile.mkdtemp(prefix="skills_", dir=str(self.results_dir)))
        self.gocache = Path(a.gocache).expanduser().resolve()
        self.gocache.mkdir(parents=True, exist_ok=True)
        self.keep_failed = a.keep_failed
        self.plan_exec = not a.no_plan_exec
        self.plan_repair = not a.no_plan_repair
        self.shim_dir = self.results_dir / ".shim"
        self.role = a.role
        self.cat_args = parse_cat_args(a.cat_args)
        self.min_tok_s = a.min_tok_s

    def fingerprint(self):
        return fingerprint({
            "version": VERSION, "server_args": self.server_args,
            "pp": self.bench_pp, "tg": self.bench_tg, "reps": self.bench_reps,
            "bench_args": self.bench_args, "bench_threads": self.bench_threads,
            "ngl_ladder": self.ngl_ladder, "fit_ctx": self.fit_ctx,
            "vram_margin": self.vram_margin, "bench_first": self.bench_first,
            "max_steps": self.max_steps, "agent_max_tokens": self.agent_max_tokens,
            "speed_tokens": self.speed_tokens, "quick": self.quick, "only": self.only,
            "only_difficulty": self.only_difficulty,
            "tasks": [t["id"] for t in select_tasks(self)],
            "retry_truncated": self.retry_truncated, "token_cap": self.token_cap,
            "use_reasoning_fallback": self.use_reasoning_fallback,
            "infra_retries": self.infra_retries,
            "seed": self.seed, "temperature": self.temperature,
            "repeats": self.repeats, "repeats_scope": self.repeats_scope,
            "pass_k": self.pass_k, "weights": self.weights,
            "speed_reps": self.speed_reps, "bench_depths": self.bench_depths,
            "bench_threads_list": self.bench_threads_list,
            "determinism_check": self.determinism_check,
            "plan_exec": self.plan_exec, "plan_repair": self.plan_repair,
            "role": self.role, "cat_args": self.cat_args, "min_tok_s": self.min_tok_s,
            "runner_pin": RUNNER_PIN})

    def public(self):
        return {"port": self.port, "server_args": self.server_args, "pp": self.bench_pp,
                "tg": self.bench_tg, "reps": self.bench_reps, "max_steps": self.max_steps,
                "quick": self.quick, "only": self.only, "only_difficulty": self.only_difficulty,
                "label": self.label, "go": go_bin() or "", "gocache": str(self.gocache),
                "race_available": race_available(), "infra_retries": self.infra_retries,
                "retry_truncated": self.retry_truncated, "token_cap": self.token_cap,
                "use_reasoning_fallback": self.use_reasoning_fallback,
                "req_timeout": self.req_timeout, "req_timeout_max": self.req_timeout_max,
                "bench_first": self.bench_first, "resume": self.resume,
                "server_load_attempts": self.server_load_attempts, "stop_grace": self.stop_grace,
                "model_dir": str(self.model_dir),
                "seed": self.seed, "temperature": self.temperature,
                "repeats": self.repeats, "repeats_scope": self.repeats_scope,
                "pass_k": self.pass_k, "weights": self.weights,
                "speed_reps": self.speed_reps, "speed_tokens": self.speed_tokens,
                "bench_depths": self.bench_depths, "bench_threads_list": self.bench_threads_list,
                "bench_threads": self.bench_threads, "bench_args": self.bench_args,
                "ngl_ladder": self.ngl_ladder, "fit_ctx": self.fit_ctx,
                "vram_margin": self.vram_margin,
                "determinism_check": self.determinism_check,
                "compare": self.compare, "regress_threshold": self.regress_threshold,
                "env": self.env_info, "version": VERSION,
                "plan_exec": self.plan_exec, "plan_repair": self.plan_repair,
                "role": self.role, "cat_args": self.cat_args, "min_tok_s": self.min_tok_s,
                "runner_pin": RUNNER_PIN}


def find_models(d):
    out = []
    for p in sorted(Path(d).iterdir()):
        if not p.is_file() or p.suffix.lower() != ".gguf":
            continue
        if "mmproj" in p.name.lower():
            continue
        m = re.search(r"-(\d{5})-of-\d{5}\.gguf$", p.name, re.I)
        if m and m.group(1) != "00001":
            continue
        out.append(p)
    return out

HELP_EPILOG = """
Категории (--only):
  go        генерация кода Go, скрытые тесты, -race
  html      вёрстка и DOM-проверки
  agent     многошаговые задачи в песочнице (tools / JSON-протокол)
  needle    извлечение факта на глубине 4k/8k/16k
  struct    строгий JSON через response_format=json_schema
  tools     одноходовой function calling (OpenAI-формат)
  plan      план llama-runner: JSON, DAG, preflight, дискриминация verify
  verify    генерация одной verify-команды на good/bad-фикстурах
  step      one-shot исполнитель: prior-контекст, retry, артефакт, summary
  msgs      нативный Anthropic /v1/messages: tool_use, is_error, SSE
  ru        качество русского текста (детерминированные проверки)

Роли (--role) — фильтр по категориям:
  planner      plan, verify, struct, needle
  executor     step, go, agent
  interactive  msgs, tools, agent, html
  all          без фильтра (по умолчанию)
--only и --role пересекаются: --role planner --only plan оставит только plan.

Примеры:
  ./gguf_skill_bench.py --self-test
  ./gguf_skill_bench.py --list-tasks
  ./gguf_skill_bench.py ~/GGUF --quick --limit 1
  ./gguf_skill_bench.py ~/GGUF --role planner --skip-bench
  ./gguf_skill_bench.py ~/GGUF --only plan,verify --no-plan-exec
  ./gguf_skill_bench.py ~/GGUF --only plan --cat-args "plan=--reasoning on --reasoning-budget 256"
  ./gguf_skill_bench.py ~/GGUF --repeats 3 --temperature 0.7 --speed-reps 3
  ./gguf_skill_bench.py ~/GGUF --compare prev/results.tsv --regress-threshold 5
  LLAMA_EXTRA_ARGS="-c 16384 -np 1 --reasoning off" ./gguf_skill_bench.py ~/GGUF

Переменные окружения (источник значений по умолчанию):
  сервер:   LLAMA_SERVER_BIN, LLAMA_PORT, READY_TIMEOUT, LLAMA_EXTRA_ARGS,
            SERVER_LOAD_ATTEMPTS, STOP_GRACE, CAT_ARGS
  bench:    LLAMA_BENCH_BIN, SKIP_LLAMA_BENCH=1, BENCH_PP, BENCH_TG, BENCH_REPS,
            BENCH_GPU, BENCH_VRAM_MARGIN, BENCH_FIT_CTX, BENCH_FIT_CTX_MAX,
            BENCH_TIMEOUT, BENCH_THREADS, BENCH_THREADS_LIST, BENCH_DEPTHS,
            BENCH_EXTRA_ARGS, BENCH_NGL_LIST
  агент:    AGENT_MAX_STEPS, AGENT_TIMEOUT, AGENT_MAX_TOKENS, REQ_TIMEOUT,
            REQ_TIMEOUT_MAX, INFRA_RETRIES, INFRA_ABORT, MAX_TOKENS_CAP
  метрики:  SPEED_TOKENS, SPEED_REPS, SKILL_REPEATS, SKILL_REPEATS_SCOPE,
            SKILL_TEMPERATURE, SKILL_SEED, SKILL_PASS_K, SKILL_WEIGHTS,
            SKILL_COMPARE, REGRESS_THRESHOLD, MIN_TOK_S
  прочее:   RESULTS_DIR, SKILL_GOCACHE, BENCH_LABEL

Артефакты: <results-dir>/{results.json,results.tsv,results.md,transcripts/}
"""

def build_parser():
    p = argparse.ArgumentParser(
        prog="gguf_skill_bench.py",
        description="Стенд навыков GGUF-моделей v%s: Go, HTML, агент, needle, struct, tools, "
                    "контракты llama-runner (plan/verify/step/msgs), русский текст + скорость."
                    % VERSION,
        epilog=HELP_EPILOG + "\nКонтракты llama-runner привязаны к версии %s (RUNNER_PIN)." % RUNNER_PIN,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dir", nargs="?",
                   help="папка с GGUF-моделями (по одному файлу .gguf на модель)")
    p.add_argument("--list-tasks", action="store_true",
                   help="показать ВСЕ задачи и выйти (фильтры --only/--role/--quick не применяются)")
    p.add_argument("--version", action="version", version="gguf_skill_bench.py " + VERSION)
    p.add_argument("--self-test", action="store_true",
                   help="проверить грейдеры и инфраструктуру без модели")
    p.add_argument("--port", type=int, default=env_int("LLAMA_PORT", 8080),
                   help="порт llama-server (по умолчанию 8080)")
    p.add_argument("--ready-timeout", type=int, default=env_int("READY_TIMEOUT", 300),
                   help="секунд ожидания готовности сервера (по умолчанию 300)")
    p.add_argument("--server-bin", default=env("LLAMA_SERVER_BIN", "llama-server"),
                   help="имя или путь к llama-server (по умолчанию llama-server)")
    p.add_argument("--server-args", default=env("LLAMA_EXTRA_ARGS", "-c 16384 -np 1 --reasoning off"),
                   help="доп. аргументы llama-server; неизвестные серверу флаги вырезаются "
                        "автоматически по его --help (по умолчанию -c 16384 -np 1 --reasoning off)")
    p.add_argument("--results-dir", default=env("RESULTS_DIR", "skill_results"),
                   help="папка с результатами (по умолчанию skill_results)")
    p.add_argument("--gocache", default=env("SKILL_GOCACHE", "~/.cache/gguf_skill_bench/gocache"),
                   help="папка кэша сборки Go (по умолчанию ~/.cache/gguf_skill_bench/gocache)")
    p.add_argument("--bench-bin", default=env("LLAMA_BENCH_BIN", "llama-bench"),
                   help="имя или путь к llama-bench (по умолчанию llama-bench)")
    p.add_argument("--skip-bench", action="store_true", default=env("SKIP_LLAMA_BENCH") == "1",
                   help="не запускать llama-bench: отключает и fit-пробу оффлоада, и замер pp/tg")
    p.add_argument("--no-bench-first", action="store_true",
                   help="не делать fit-пробу оффлоада до сервера "
                        "(порядок: сервер → задания → bench)")
    p.add_argument("--resume", action="store_true",
                   help="переиспользовать завершённые модели из results.json "
                        "при совпадении версии стенда и отпечатка конфигурации")
    p.add_argument("--server-load-attempts", type=int, default=env_int("SERVER_LOAD_ATTEMPTS", 5),
                   help="максимум попыток лесенки ngl при провале загрузки сервера")
    p.add_argument("--stop-grace", type=int, default=env_int("STOP_GRACE", 8),
                   help="секунд ожидания после SIGTERM перед SIGKILL")
    p.add_argument("--pp", type=int, default=env_int("BENCH_PP", 512),
                   help="prompt-pipeline length для llama-bench (по умолчанию 512)")
    p.add_argument("--tg", type=int, default=env_int("BENCH_TG", 128),
                   help="token-generation length для llama-bench (по умолчанию 128)")
    p.add_argument("--reps", type=int, default=env_int("BENCH_REPS", 3),
                   help="повторов в llama-bench (по умолчанию 3)")
    p.add_argument("--vram-margin", type=int, default=env_int("BENCH_VRAM_MARGIN", 1024),
                   help="запас VRAM в МБ при подборе ngl (по умолчанию 1024)")
    p.add_argument("--gpu", type=int, default=env_int("BENCH_GPU", 0),
                   help="индекс GPU для nvidia-smi/VRAM-метрик (по умолчанию 0); "
                        "на оффлоад не влияет — слои задаёт -ngl в --server-args/--ngl-ladder")
    p.add_argument("--fit-ctx", default=env("BENCH_FIT_CTX", "auto"),
                   help="контекст пробы: 'auto' = min(kv, --fit-ctx-max), или число")
    p.add_argument("--fit-ctx-max", type=int, default=env_int("BENCH_FIT_CTX_MAX", 32768),
                   help="макс. контекст пробы при fit-ctx=auto (по умолчанию 32768)")
    p.add_argument("--bench-timeout", type=int, default=env_int("BENCH_TIMEOUT", 900),
                   help="лимит времени llama-bench в секундах (по умолчанию 900)")
    p.add_argument("--bench-threads", type=int, default=env_int("BENCH_THREADS", 0),
                   help="потоки CPU для llama-bench (0 = авто, см. --bench-threads-list)")
    p.add_argument("--bench-args", default=env("BENCH_EXTRA_ARGS", ""),
                   help="доп. аргументы llama-bench (по умолчанию пусто)")
    p.add_argument("--ngl-ladder", default=env("BENCH_NGL_LIST", "999 64 48 40 32 24 16 8 0"),
                   help="лесенка ngl для пробы загрузки, напр. '999 64 48' (по умолчанию 999 64 48 40 32 24 16 8 0)")
    p.add_argument("--max-steps", type=int, default=env_int("AGENT_MAX_STEPS", 10),
                   help="макс. шагов в агентном задании (по умолчанию 10)")
    p.add_argument("--agent-timeout", type=int, default=env_int("AGENT_TIMEOUT", 600),
                   help="лимит времени агентного задания в секундах (по умолчанию 600)")
    p.add_argument("--agent-max-tokens", type=int, default=env_int("AGENT_MAX_TOKENS", 1200),
                   help="макс. токенов в ответе агента (по умолчанию 1200)")
    p.add_argument("--req-timeout", type=int, default=env_int("REQ_TIMEOUT", 300),
                   help="лимит времени одного запроса к серверу в секундах (по умолчанию 300)")
    p.add_argument("--req-timeout-max", type=int, default=env_int("REQ_TIMEOUT_MAX", 1800),
                   help="макс. лимит времени запроса при повторных попытках (по умолчанию 1800)")
    p.add_argument("--infra-retries", type=int, default=env_int("INFRA_RETRIES", 2),
                   help="число повторных попыток при infra_error (по умолчанию 2)")
    p.add_argument("--infra-abort", type=int, default=env_int("INFRA_ABORT", 3),
                   help="макс. подряд infra_error до отмены прогонов (по умолчанию 3)")
    p.add_argument("--retry-truncated", action="store_true",
                   help="считать усечённый ответ не как провал, а повторить запрос")
    p.add_argument("--max-tokens-cap", type=int, default=env_int("MAX_TOKENS_CAP", 8192),
                   help="потолок токенов на задачу; дополнительно ограничивается ctx//2 "
                        "загруженной модели (по умолчанию 8192)")
    p.add_argument("--use-reasoning-fallback", action="store_true",
                   help="при провале reasoning-ответа повторить без него")
    p.add_argument("--speed-tokens", type=int, default=env_int("SPEED_TOKENS", 256),
                   help="число токенов в замере скорости (по умолчанию 256)")
    p.add_argument("--quick", action="store_true",
                   help="быстрый режим: только задачи с пометкой quick (см. --list-tasks)")
    p.add_argument("--only", default="",
                   help="фильтр по категориям или id задач: go,html,agent,needle,struct,"
                        "tools,plan,verify,step,msgs,ru (пересекается с --role)")
    p.add_argument("--only-difficulty", default="", help="фильтр по сложности: easy,medium,hard")
    p.add_argument("--limit", type=int, default=0,
                   help="макс. число моделей в прогоне (0 = все)")
    p.add_argument("--shuffle", action="store_true",
                   help="перемешать модели перед прогоном (seed 42)")
    p.add_argument("--label", default=env("BENCH_LABEL", ""),
                   help="произвольная метка запуска (по умолчанию пусто)")
    p.add_argument("--keep-workspaces", action="store_true",
                   help="не удалять рабочие каталоги после прогонов")
    p.add_argument("--verbose-fails", action="store_true",
                   help="показывать детали провалов в отчёте")
    p.add_argument("--quiet", action="store_true",
                   help="тихий режим: минимум служебного вывода")
    # 4.1: повторы и pass@k
    p.add_argument("--repeats", type=int, default=env_int("SKILL_REPEATS", 0),
                   help="N повторов с разными seed поверх greedy (по умолчанию 0)")
    p.add_argument("--repeats-scope", default=env("SKILL_REPEATS_SCOPE", "agent,hard"),
                   help="кому делать повторы: категории/сложности через запятую или all; "
                        "plan/verify не повторяются никогда (контракт при temp=0)")
    p.add_argument("--temperature", type=float, default=env_float("SKILL_TEMPERATURE", 0.0),
                   help="temperature ТОЛЬКО для повторов; greedy всегда 0 "
                        "(по умолчанию 0.0 — повторы почти идентичны)")
    p.add_argument("--seed", type=int, default=env_int("SKILL_SEED", 1234),
                   help="seed для перемешивания и повторов (по умолчанию 1234)")
    p.add_argument("--pass-k", type=int, default=env_int("SKILL_PASS_K", 0),
                   help="k для pass@k; 0 = k по числу прогонов (any-pass)")
    # 4.2: веса сложностей
    p.add_argument("--weights", default=env("SKILL_WEIGHTS", "1,2,3"),
                   help="веса easy,medium,hard для SkillW (по умолчанию 1,2,3)")
    # 4.3: регрессии и детерминизм
    p.add_argument("--compare", default=env("SKILL_COMPARE", ""),
                   help="путь к прошлому results.tsv для подсветки регрессий")
    p.add_argument("--regress-threshold", type=float, default=env_float("REGRESS_THRESHOLD", 5.0),
                   help="порог регрессии pp/tg/tok_s в %%")
    p.add_argument("--no-determinism-check", action="store_true",
                   help="не делать два идентичных запроса при temp=0")
    # 4.4: скорость
    p.add_argument("--speed-reps", type=int, default=env_int("SPEED_REPS", 3),
                   help="повторов замера скорости (медиана), warmup всегда")
    p.add_argument("--bench-depths", default=env("BENCH_DEPTHS", "0,4096,8192"),
                   help="глубины llama-bench -d; '0' — только без глубины (быстро)")
    p.add_argument("--bench-threads-list", default=env("BENCH_THREADS_LIST", ""),
                   help="свип потоков, напр. '8 16' (первый — основной)")
    p.add_argument("--keep-failed", action="store_true",
                   help="не удалять рабочие каталоги проваленных заданий")
    p.add_argument("--no-plan-exec", action="store_true",
                   help="не исполнять verify-команды модели (plan/verify деградируют до skip/статики)")
    p.add_argument("--no-plan-repair", action="store_true",
                   help="отключить repair-раунд планировщика (только first pass)")
    p.add_argument("--role", choices=["all", "planner", "executor", "interactive"],
                   default="all",
                   help="отбор под роль llama-runner: фильтрует категории (planner=plan,verify,struct,needle; executor=step,go,agent; interactive=msgs,tools,agent,html)")
    p.add_argument("--cat-args", default=env("CAT_ARGS", ""),
                   help="доп. аргументы сервера по категориям через ';': 'plan=--reasoning on --reasoning-budget 256;verify=-c 8192' (перезапуск сервера между группами)")
    p.add_argument("--min-tok-s", type=float, default=env_float("MIN_TOK_S", 5.0),
                   help="минимальный tok/s для вердикта interactive (по умолчанию 5)")
    return p


def main():
    a = build_parser().parse_args()
    LOG.quiet = a.quiet; LOG.verbose_fails = a.verbose_fails
    if a.self_test:
        return self_test(a)
    if a.list_tasks:
        for t in all_tasks():
            if t["cat"] == "go":
                extra = "%d тестов" % t["tests"].count("func Test")
            elif t["cat"] == "html":
                extra = "%d проверок" % len(t["checks"])
            elif t["cat"] == "plan":
                extra = "план, фикстур: %d" % len(t.get("fixtures") or {})
            elif t["cat"] == "verify":
                extra = "verify, bad-фикстур: %d" % len(t["fixtures"]["bad"])
            elif t["cat"] == "step":
                extra = "шаг плана, go=%s" % t.get("go", False)
            elif t["cat"] == "msgs":
                extra = "Anthropic /v1/messages"
            elif t["cat"] == "ru":
                extra = "русский текст"
            else:
                extra = "инструменты, go=%s" % t.get("go", False)
            flags = "quick" if t.get("quick") else ""
            if t.get("race"):
                flags += " race"
            print("%-20s %-6s %-8s %-24s %s" % (t["id"], t["cat"],
                  t.get("difficulty", "medium"), extra, flags))
        return 0
    if not a.model_dir:
        LOG.err("нужен каталог с моделями (или --list-tasks / --self-test)"); return 2
    cfg = Config(a)
    if not cfg.model_dir.is_dir():
        LOG.err("каталог не найден: %s" % cfg.model_dir); return 2
    if not shutil.which(cfg.server_bin):
        LOG.err("не найден %s" % cfg.server_bin); return 2
    feats = ServerFeatures(cfg.server_bin)
    filtered, dropped = filter_server_args(cfg.server_args, feats.has)
    if dropped:
        LOG.warn("сервер не знает флаги %s — вырезаны из аргументов" % ", ".join(dropped))
    cfg.server_args = filtered
    cfg.env_info = collect_env(cfg)  # 4.3: окружение в results.json
    fp = cfg.fingerprint()
    models = find_models(cfg.model_dir)
    if not models:
        LOG.err("в %s нет .gguf" % cfg.model_dir); return 0
    if cfg.shuffle:
        random.Random(42).shuffle(models)
    if cfg.limit:
        models = models[:cfg.limit]
    tasks = select_tasks(cfg)
    if not tasks:
        LOG.err("фильтр не выбрал заданий"); return 2
    prev_cmp = load_prev_tsv(cfg.compare) if cfg.compare else {}
    diff_stats = {}
    for t in tasks:
        d = t.get("difficulty", "medium")
        diff_stats[d] = diff_stats.get(d, 0) + 1
    LOG.say("Моделей: %d | заданий: %d (%s)" % (len(models), len(tasks), ", ".join(
        "%s=%d" % (c, sum(1 for t in tasks if t["cat"] == c)) for c in CATEGORIES)))
    LOG.say("Сложность: %s" % ", ".join("%s=%d" % (d, n) for d, n in sorted(diff_stats.items())))
    LOG.say("llama-server: %s %s" % (cfg.server_bin, " ".join(cfg.server_args)))
    LOG.say("Окружение: %s | драйвер %s | %s" % (
        cfg.env_info.get("gpu") or "GPU ?", cfg.env_info.get("driver") or "?",
        (cfg.env_info.get("server_version") or "?").splitlines()[0][:70]))
    LOG.say("Go: %s | gofmt: %s | race: %s" % (go_bin() or "НЕ НАЙДЕН — Go/агент будут пропущены",
            gofmt_bin() or "нет", "да" if race_available() else "нет"))
    if cfg.repeats and cfg.temperature == 0:
        LOG.warn("--repeats при temperature=0: повторы почти идентичны; задай --temperature (напр. 0.7)")
    bench = Bench(cfg)
    LOG.say("llama-bench: %s%s" % (bench.bin or "выключен", ", fit" if bench.has_fit else ", лесенка ngl"))
    LOG.say("Пайплайн: %s" % ("проба -> сервер(ngl) -> задания -> bench(фикс. ngl)"
            if cfg.bench_first and bench.bin else "сервер -> задания -> bench"))
    LOG.say("Скорость: %d повт. (медиана, warmup) | глубины %s | потоки %s" % (
        cfg.speed_reps, cfg.bench_depths, cfg.bench_threads_list or "по умолчанию"))
    LOG.say("Результаты: %s%s" % (cfg.results_dir, " (resume)" if cfg.resume else ""))
    LOG.say("-" * 60)
    if go_bin() and any(t["cat"] in ("go", "agent") for t in tasks):
        okw, dt = warm_go_cache(cfg.gocache, use_race=False)
        LOG.say("Прогрев Go-кэша: %s (%.0fс)" % ("ок" if okw else "не удался", dt))
        if race_available() and any(t.get("race") for t in tasks):
            okw, dt = warm_go_cache(cfg.gocache, use_race=True)
            LOG.say("Прогрев race-тулчейна: %s (%.0fс)" % ("ок" if okw else "не удался", dt))
    prev = load_resume(cfg) if cfg.resume else {}
    rows = []; cur = {"s": None, "row": None, "vram": None}
    def cleanup(sig=None, frm=None):
        try:
            if cur["s"]:
                cur["s"].stop()
        except Exception:
            pass
        try:
            if cur["vram"]:
                cur["vram"].stop()
        except Exception:
            pass
        try:
            bench.abort()
        except Exception:
            pass
        if cur["row"] is not None and not cur["row"].get("completed"):
            cur["row"]["interrupted"] = True
        try:
            save_results(rows, cfg)
        except Exception:
            pass
        if sig is not None:
            sys.exit(130)
    signal.signal(signal.SIGINT, cleanup); signal.signal(signal.SIGTERM, cleanup)
    for mp in models:
        name = re.sub(r"\.gguf$", "", mp.name, flags=re.I)
        LOG.say(""); LOG.say("▶ %s" % name)
        key = model_key(mp)
        pr = prev.get(name)
        if (cfg.resume and pr and pr.get("completed")
                and pr.get("fingerprint") == fp and pr.get("model_key") == key):
            LOG.say("  ↩ resume: завершённый результат из предыдущего прогона")
            rows.append(pr); continue
        row = {"name": name, "path": str(mp), "tasks": [], "cats": {}, "skill": None,
               "skill_w": None, "go_compile": None, "diff": {}, "agent": {},
               "speed": {}, "bench": {}, "vram": {}, "deterministic": None,
               "determinism": {}, "compare": None, "excluded": 0, "label": cfg.label,
               "model_key": key, "fingerprint": fp, "completed": False,                
               "plan": {}, "step": {}, "msgs": {}, "roles": {}, "verify_disc": None}
        rows.append(row); cur["row"] = row
        if port_busy(cfg.port):
            LOG.err("порт %d занят — пропускаю" % cfg.port)
            row["error"] = "порт занят"; cur["row"] = None; save_results(rows, cfg); continue
        preset = None
        user_offload = has_offload_flag(cfg.server_args)
        if user_offload:
            LOG.say("  оффлоад задан вручную в аргументах сервера — проба отключена")
        elif cfg.bench_first and bench.bin:
            LOG.say("  🔎 fit-проба (pp32/tg8)…")
            preset = bench.probe(mp, name, kv=args_ctx(cfg.server_args))
            if preset:
                LOG.say("     подобрано: ngl=%s%s (%s)" % (
                    preset["ngl"], " ncmoe=%s" % preset["ncmoe"] if preset.get("ncmoe") else "",
                    preset["mode"]))
            else:
                LOG.warn("проба не дала конфигурацию — запуск с настройками по умолчанию")
        extra, eff_preset = offload_args(preset, feats)
        load_mode = ("probe:" + preset["mode"]) if preset else "default"
        vram = VramSampler(cfg.gpu); vram.start(); cur["vram"] = vram  # 4.4: пик за жизнь сервера
        srv = Server(cfg, mp, name); cur["s"] = srv
        srv.start(extra=extra)
        ok, why = srv.wait_ready()
        if not ok and not user_offload:
            tried = {str(preset["ngl"])} if preset else set()
            attempts = 0
            for ngl in cfg.ngl_ladder:
                if attempts >= cfg.server_load_attempts:
                    break
                if ngl >= 999 or str(ngl) in tried:
                    continue
                tried.add(str(ngl)); attempts += 1
                LOG.warn("загрузка не удалась (%s) — пробую -ngl %d (%d/%d)"
                         % (why, ngl, attempts, cfg.server_load_attempts))
                srv.stop()
                srv = Server(cfg, mp, name); cur["s"] = srv
                srv.start(extra=["-ngl", str(ngl)], append_log=True)
                ok, why = srv.wait_ready()
                if ok:
                    eff_preset = {"ngl": ngl, "ncmoe": 0, "mode": "server-ladder", "fit_ctx": 0}
                    load_mode = "server-ladder"
                    break
        if not ok:
            LOG.err("не загрузилась: %s" % why); LOG.say(textwrap.indent(srv.tail(8), "     "))
            srv.stop(); cur["s"] = None
            row["vram"] = vram.stop(); cur["vram"] = None
            cur["row"] = None
            row["error"] = why; save_results(rows, cfg); continue
        ctx, slots = srv.kv()
        cfg.ctx_tokens = ctx
        row["load"] = {"mode": load_mode, "ngl": (eff_preset or {}).get("ngl"), "ready": why}
        LOG.say("  ✅ загружена (%s, %s), ctx/слот %d, слотов %d" % (why, load_mode, ctx, slots))
        if ctx:
            cfg.token_cap = max(1024, min(a.max_tokens_cap, ctx // 2))
        chat = Chat(srv.base, srv.model_id, timeout=cfg.req_timeout,
                    timeout_max=cfg.req_timeout_max, temperature=0.0, seed=cfg.seed)
        if cfg.determinism_check:  # 4.3
            det = check_determinism(chat, cfg)
            row["determinism"] = det; row["deterministic"] = det.get("ok")
            LOG.say("  🎲 детерминизм: %s" % ("да" if det.get("ok") else
                    ("НЕТ — хэши ответов разошлись" if det.get("ok") is False else "не проверен")))
        sp = measure_speed(chat, cfg)  # 4.4
        row["speed"] = sp
        if sp.get("tps") is None and sp.get("ttft") is None:
            LOG.warn("скоростной прогон не удался")
        else:
            chat.set_tps(sp.get("tps"))
            LOG.say("  ⏱  tok/s %s±%s (%s, мед. %d повт.) · TTFT %s%s" % (
                num(sp["tps"]), num(sp.get("tps_std")), sp.get("tps_source") or "?",
                len(sp.get("tps_reps") or []), ttft(sp["ttft"]),
                " · thinking %d симв." % sp["reasoning_chars"] if sp["reasoning_chars"] else ""))
        wr = cfg.workroot / name; wr.mkdir(parents=True, exist_ok=True)
        # Фаза 3: группы по --cat-args. Базовая группа — на исходном сервере;
        # каждая категория со своими аргументами — на перезапущенном сервере.
        groups = [(None, [t for t in tasks if t["cat"] not in cfg.cat_args])]
        for cat in dict.fromkeys(t["cat"] for t in tasks if t["cat"] in cfg.cat_args):
            groups.append((cat, [t for t in tasks if t["cat"] == cat]))
        streak = 0
        for cat, gtasks in groups:
            if not gtasks:
                continue
            if cat is not None:
                cargs, cdrop = filter_server_args(cfg.cat_args[cat], feats.has)
                if cdrop:
                    LOG.warn("cat-args %s: сервер не знает %s — вырезаны" % (cat, ", ".join(cdrop)))
                rextra = list(extra)
                if eff_preset and eff_preset.get("ngl") not in ("", None):
                    rextra = ["-ngl", str(eff_preset["ngl"])]
                LOG.say("  ↻ перезапуск сервера под %s: %s" % (cat, " ".join(cargs)))
                srv.stop()
                srv = Server(cfg, mp, name); cur["s"] = srv
                srv.start(extra=rextra + cargs, append_log=True)
                gok, gwhy = srv.wait_ready()
                if not gok:
                    LOG.err("cat-args %s: сервер не поднялся (%s)" % (cat, gwhy))
                    for t in gtasks:
                        row["tasks"].append(infra_result(t, "cat-args сервер: %s" % gwhy))
                    srv.stop(); cur["s"] = None
                    continue
                gctx, _ = srv.kv()
                if gctx:
                    cfg.ctx_tokens = gctx
                streak = 0                       # ← счётчик на КАЖДУЮ группу, не на модель
            for t in gtasks:
                if not srv.alive():
                    res = infra_result(t, "процесс сервера завершился")
                elif streak >= cfg.infra_abort:
                    # skip, а не infra: пропуск не должен кормить счётчик
                    res = base_result(t, status="skip",
                                      detail="категория прервана: %d infra-сбоев подряд" % streak)
                else:
                    try:
                        res = run_task_with_repeats(chat, t, cfg, wr)
                    except Exception as e:
                        res = base_result(t, status="error",
                                          detail="%s: %s" % (type(e).__name__, e))
                if res["status"] in INFRA_STATUSES:
                    streak += 1
                elif res["status"] != "skip":
                    streak = 0               # skip нейтрален: не успех и не сбой
                row["tasks"].append(res)

                mark = "✅" if res["ok"] else ("⏭" if res["status"] == "skip" else
                      ("⚠" if res["status"] in INFRA_STATUSES else "❌"))
                extra_s = " [%s, шагов %s, вызовов %s]" % (res.get("protocol", "?"), res.get("steps", "?"),
                          res.get("tool_calls", "?")) if res["cat"] in ("agent", "step") else ""
                if res.get("truncated"):
                    extra_s += " [обрезано]"
                if (res.get("n_runs") or 0) > 1:
                    extra_s += " [×%d mean %s±%s pass@%d %s]" % (
                        res["n_runs"], pct(res.get("score_mean")), pct(res.get("score_std")),
                        res.get("pass_k", res["n_runs"]), pct(res.get("pass_at_k")))
                diff_mark = {"easy": "·", "medium": "··", "hard": "···"}.get(res.get("difficulty", "medium"), "")
                LOG.say("  %s %-20s %-5s %s %3.0f%%%s %s" % (mark, res["id"], res["cat"], diff_mark,
                        100 * res["score"], extra_s,
                        ("— " + res["detail"][:80]) if not res["ok"] and res["detail"] else ""))
        for c in CATEGORIES:
            row["cats"][c] = cat_score(row["tasks"], c)
        vals = [v for v in row["cats"].values() if v is not None]
        row["skill"] = sum(vals) / len(vals) if vals else None
        row["diff"] = diff_scores(row["tasks"])                      # 4.2
        row["skill_w"] = weighted_skill(row["tasks"], cfg.weights)
        row["go_compile"] = go_compile_rate(row["tasks"])
        row["agent"] = agent_stats(row["tasks"])
        row["plan"] = plan_stats(row["tasks"])
        row["verify_disc"] = verify_disc_rate(row["tasks"])
        row["step"] = step_stats(row["tasks"])
        row["msgs"] = msgs_stats(row["tasks"])
        row["roles"] = role_verdicts(row, cfg)
        row["excluded"] = excluded_count(row["tasks"])
        row["infra_errors"] = infra_count(row["tasks"])
        LOG.say("  остановка сервера…"); srv.stop(); cur["s"] = None
        row["vram"] = vram.stop(); cur["vram"] = None                # 4.4
        row["bench"] = bench.run(mp, name, kv=ctx * slots, preset=eff_preset); b = row["bench"]
        if b.get("status") == "ok":
            LOG.say("  🚀 pp%d %s t/s · tg%d %s t/s (ngl=%s, %s, VRAM +%s MiB)" % (
                cfg.bench_pp, num(b["pp"]), cfg.bench_tg, num(b["tg"]),
                b.get("ngl"), b.get("mode", "?"), b.get("vram_delta")))
            if b.get("depth_tg"):
                LOG.say("     tg@depth: %s" % ", ".join(
                    "%s→%s" % (d, num(v))
                    for d, v in sorted(b["depth_tg"].items(), key=lambda kv: int(kv[0]))))
        else:
            LOG.warn("llama-bench: %s" % b.get("status"))
        row["compare"] = compare_row(row, prev_cmp.get(name), cfg.regress_threshold)  # 4.3
        for k, c in (row["compare"] or {}).items():
            if c["regress"]:
                LOG.warn("регрессия %s: %s → %s (%+.1f%%)" % (
                    k, num(c["old"]), num(c["new"]), c["delta"]))
        row["completed"] = True; cur["row"] = None
        save_results(rows, cfg)
        LOG.say("-" * 60)
    ordered = sorted(rows, key=lambda r: (r.get("error") is not None, -(r["skill"] or 0)))
    print_table(ordered, cfg)
    print_difficulty(ordered)
    print_repeats(ordered, cfg)
    print_threads(ordered, cfg)
    print_compare(ordered, cfg)
    print_details(ordered)
    save_results(rows, cfg)
    cleanup_workspaces(cfg, rows)
    LOG.say(""); LOG.say("Артефакты: %s/{results.json,results.tsv,results.md,transcripts/}"
                         % cfg.results_dir)
    return 1 if any(r.get("error") for r in rows) else 0

if __name__ == "__main__":
    sys.exit(main())