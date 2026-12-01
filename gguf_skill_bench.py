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
"""
import argparse, datetime, hashlib, html.parser, json, math, os, platform, random, re, shlex, shutil, signal, socket
import statistics, subprocess, sys, tempfile, textwrap, threading, time, urllib.error, urllib.request
from pathlib import Path

VERSION = "3.0b2"
CATEGORIES = ("go", "html", "agent", "needle", "struct", "tools")
DIFFICULTIES = ("easy", "medium", "hard")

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


def run_cmd(argv, cwd=None, timeout=60, extra_env=None, input_text=None):
    e = dict(os.environ)
    if extra_env:
        e.update(extra_env)
    try:
        p = subprocess.Popen(
            argv, cwd=str(cwd) if cwd else None, env=e,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=(subprocess.PIPE if input_text is not None else subprocess.DEVNULL),
            start_new_session=True, text=True, errors="replace")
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
        usage = {}; finish = ""
        try:
            with urllib.request.urlopen(req, timeout=to) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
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
           "tokens": None, "reps": max(1, cfg.speed_reps)}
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

    def __init__(self, root, cache, allow_go=True, max_out=6000, max_write=200000):
        self.root = Path(root).resolve(); self.cache = Path(cache)
        self.allow_go = allow_go and bool(go_bin())
        self.max_out, self.max_write, self.calls = max_out, max_write, []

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


def run_agent(chat, task, sb, cfg):
    user = task["prompt"] + "\nФайлы в песочнице:\n" + sb.list_dir(".")
    msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]
    steps = invalid = switches = total_pruned = 0
    finished = False; protocol = "tools"; use_tools = True
    transcript = []; t0 = time.time(); infra = None; trunc_steps = 0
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
                         tools=TOOLS_SCHEMA if use_tools else None)
        except ChatError as e:
            infra = str(e)[:200]
            transcript.append({"step": steps, "error": infra})
            break
        if r.get("finish") == "length":
            trunc_steps += 1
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
        if use_tools and steps == 1:
            # 2.5: единый бюджет шагов, переключение протокола — отдельный счётчик
            protocol = "json"; use_tools = False; switches += 1
            transcript.append({"step": steps, "protocol_switch": "json"})
            msgs = [{"role": "system", "content": AGENT_SYSTEM + JSON_PROTOCOL},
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
    return {"steps": steps, "invalid": invalid, "finished": finished, "protocol": protocol,
            "protocol_switches": switches, "tool_calls": len(sb.calls), "transcript": transcript,
            "infra": infra, "truncated_steps": trunc_steps, "pruned": total_pruned}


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

def _save_transcript(cfg, workroot, task_id, payload):
    """Сохраняет полный транскрипт задания в отдельный JSON. В results.json — только сводка."""
    out = Path(cfg.results_dir) / "transcripts"
    out.mkdir(parents=True, exist_ok=True)
    try:
        rel = Path(workroot).resolve().relative_to(Path(cfg.workroot).resolve())
        prefix = "_".join(rel.parts)
    except Exception:
        prefix = Path(workroot).name
    name = ("%s_%s" % (prefix, task_id)) if prefix else task_id
    p = out / ("%s.json" % name)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(p)

def run_agent_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True); task["setup"](ws)
    if task.get("go") and not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    sb = Sandbox(ws, cfg.gocache, allow_go=task.get("go", False)); t0 = time.time()
    run = run_agent(chat, task, sb, cfg)
    _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "steps": run["steps"], "protocol": run["protocol"],
        "transcript": run["transcript"], "tool_calls": sb.calls,
        "final_files": {str(p.relative_to(sb.root)): p.read_text(errors="replace")[:4000]
                        for p in sb.root.rglob("*") if p.is_file()},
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
           "needle": run_needle_task, "struct": run_struct_task, "tools": run_tools_task}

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
    return GO_TASKS + HTML_TASKS + AGENT_TASKS + NEEDLE_TASKS + STRUCT_TASKS + TOOLS_FC_TASKS

def select_tasks(cfg):
    ts = all_tasks()
    if cfg.only:
        w = set(cfg.only); ts = [t for t in ts if t["cat"] in w or t["id"] in w]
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
          ["tg@%d" % d for d in depths] + ["ngl", "VRAMΔ", "VRAMpk"]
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
                    [ngl, str(b.get("vram_delta") or "–"), str(vram or "–")])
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
           ["ngl", "ncmoe", "vram_delta", "vram_peak", "bench_status", "build_commit"]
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
                (r.get("vram") or {}).get("peak"), b.get("status"), b.get("build_commit")]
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
    """Mock для self-test агентного цикла (этап 2)."""
    def __init__(self, script):
        self.script = list(script); self.i = 0

    def ask(self, messages, max_tokens=1024, tools=None):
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

        print("-" * 60); print("Инфраструктура (этап 2)")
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
        print("-" * 60); print("Метрики и статистика (этап 4)")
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
            "determinism_check": self.determinism_check})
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
                "env": self.env_info, "version": VERSION}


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


def build_parser():
    p = argparse.ArgumentParser(description="Стенд навыков GGUF: Go, HTML, агент + скорость.")
    p.add_argument("model_dir", nargs="?",
                   help="папка с GGUF-моделями (по одному файлу .gguf на модель)")
    p.add_argument("--list-tasks", action="store_true",
                   help="показать список задач и завершить работу")
    p.add_argument("--self-test", action="store_true",
                   help="проверить грейдеры и инфраструктуру без модели")
    p.add_argument("--port", type=int, default=env_int("LLAMA_PORT", 8080),
                   help="порт llama-server (по умолчанию 8080)")
    p.add_argument("--ready-timeout", type=int, default=env_int("READY_TIMEOUT", 300),
                   help="секунд ожидания готовности сервера (по умолчанию 300)")
    p.add_argument("--server-bin", default=env("LLAMA_SERVER_BIN", "llama-server"),
                   help="имя или путь к llama-server (по умолчанию llama-server)")
    p.add_argument("--server-args", default=env("LLAMA_EXTRA_ARGS", "-c 16384 -np 1 --reasoning off"),
                   help="доп. аргументы llama-server (по умолчанию -c 16384 -np 1 --reasoning off)")
    p.add_argument("--results-dir", default=env("RESULTS_DIR", "skill_results"),
                   help="папка с результатами (по умолчанию skill_results)")
    p.add_argument("--gocache", default=env("SKILL_GOCACHE", "~/.cache/gguf_skill_bench/gocache"),
                   help="папка кэша сборки Go (по умолчанию ~/.cache/gguf_skill_bench/gocache)")
    p.add_argument("--bench-bin", default=env("LLAMA_BENCH_BIN", "llama-bench"),
                   help="имя или путь к llama-bench (по умолчанию llama-bench)")
    p.add_argument("--skip-bench", action="store_true", default=env("SKIP_LLAMA_BENCH") == "1",
                   help="не запускать llama-bench для подбора параметров")
    p.add_argument("--no-bench-first", action="store_true",
                   help="не делать fit-пробу до сервера (порядок как в v2.1)")
    p.add_argument("--resume", action="store_true",
                   help="переиспользовать завершённые модели из results.json при совпадении отпечатка")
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
                   help="число GPU-слоёв для llama-bench (по умолчанию 0)")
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
                   help="лимит токенов в задаче (по умолчанию 8192)")
    p.add_argument("--use-reasoning-fallback", action="store_true",
                   help="при провале reasoning-ответа повторить без него")
    p.add_argument("--speed-tokens", type=int, default=env_int("SPEED_TOKENS", 256),
                   help="число токенов в замере скорости (по умолчанию 256)")
    p.add_argument("--quick", action="store_true",
                   help="быстрый режим: минимум прогонов для быстрой оценки")
    p.add_argument("--only", default="", help="фильтр по категориям или id: go,html,agent")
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
                   help="кому делать повторы: категории/сложности через запятую, или all")
    p.add_argument("--temperature", type=float, default=env_float("SKILL_TEMPERATURE", 0.0),
                   help="temperature ТОЛЬКО для повторов; greedy всегда 0")
    p.add_argument("--seed", type=int, default=env_int("SKILL_SEED", 1234),
                   help="seed для перемешивания и повторов (по умолчанию 1234)")
    p.add_argument("--pass-k", type=int, default=env_int("SKILL_PASS_K", 0),
                   help="k для pass@k; 0 = k по числу прогонов (any-pass)")
    # 4.2: веса сложностей
    p.add_argument("--weights", default=env("SKILL_WEIGHTS", "1,2,3"),
                   help="веса easy,medium,hard для SkillW")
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
    return p


def main():
    a = build_parser().parse_args()
    LOG.quiet = a.quiet; LOG.verbose_fails = a.verbose_fails
    if a.self_test:
        return self_test(a)
    if a.list_tasks:
        for t in all_tasks():
            extra = ("%d тестов" % t["tests"].count("func Test")) if t["cat"] == "go" else \
                ("%d проверок" % len(t["checks"])) if t["cat"] == "html" else \
                ("инструменты, go=%s" % t.get("go", False))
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
               "model_key": key, "fingerprint": fp, "completed": False}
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
        streak = 0
        for t in tasks:
            if not srv.alive():
                res = infra_result(t, "процесс сервера завершился")
            elif streak >= cfg.infra_abort:
                res = infra_result(t, "пропуск: %d infra-сбоев подряд" % streak)
            else:
                try:
                    res = run_task_with_repeats(chat, t, cfg, wr)
                except Exception as e:
                    res = base_result(t, status="error",
                                      detail="%s: %s" % (type(e).__name__, e))
            streak = streak + 1 if res["status"] in INFRA_STATUSES else 0
            row["tasks"].append(res)
            mark = "✅" if res["ok"] else ("⏭" if res["status"] == "skip" else
                   ("⚠" if res["status"] in INFRA_STATUSES else "❌"))
            extra_s = " [%s, шагов %s, вызовов %s]" % (res.get("protocol", "?"), res.get("steps", "?"),
                res.get("tool_calls", "?")) if res["cat"] == "agent" else ""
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