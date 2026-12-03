# Задача: апгрейд gguf_skill_bench.py до ролевого отбора моделей под llama-runner

## Контекст
gguf_skill_bench.py (v3.0b2) — стенд навыков локальных GGUF-моделей
(go/html/agent/needle/struct/tools + скорость). Он не проверяет главные контракты
llama-runner v1.11.4 и потому не позволяет надёжно выбрать модель для auto-режима.
Доработай скрипт так, чтобы он выдавал ролевой вердикт на каждую модель:
**планировщик / исполнитель шагов / интерактивный агент**.

Три контракта llama-runner (источник истины — исходники, не пересказ):
1. **Planner** — internal/planner/{planner.go,prompt.go,plan.go} + internal/preflight/preflight.go:
   OpenAI /v1/chat/completions, temperature=0, max_tokens=4096, stream=false;
   читается ТОЛЬКО message.content (reasoning_content планировщик не видит);
   один repair-раунд (repairPrompt), затем fallback; MaxSteps=32;
   Parse (fences/проза/think-trace/bare array), Validate (trim, canonical alias
   case-insensitive, unique id, deps, self-dep, acyclic), Order (детерминированный topo);
   preflight: sh -n -c, PATH-lookup с эвристикой commandName (токены с $=/.'"(){}[]`
   и цифрами пропускаются, builtins не ищутся), dangerous-паттерны и артефакт вне
   workdir — Warning, синтаксис и отсутствующая команда — Error.
2. **Executor** — internal/orchestrator/{step.go,orchestrator.go,retry.go}:
   claude -p; stepPrompt (английский wrapper) + buildPriorBlock
   («--- begin artifact <path> ---», cap 4096 байт, priorContextCap=8, бинарные/проза-
   артефакты пропускаются) + retryBlock («Previous attempt of this step FAILED…»,
   capRunes 1200/600); pickSummary (последний содержательный абзац ≥40 рун, cap 300,
   prefers stdout); verify через sh -c, шаг проходит только при exit 0;
   retryable = failExec|failArtifact|failVerify (setup/timeout — нет).
3. **Interactive** — НАТИВНЫЙ Anthropic /v1/messages на llama-server
   (proxy/passthrough.go — verbatim; конвертер internal/convert участвует ТОЛЬКО
   для внешнего провайдера, локальные модели его не проходят). Проверять:
   tool_use/tool_result (content массивом текстовых блоков, is_error:true),
   SSE: message_start → content_block_start/delta/stop → message_delta
   (stop_reason, usage) → message_stop; event:error / обрыв — провал.

## Файлы
- Изменяемый: **gguf_skill_bench.py — единственный файл, который правишь.**
- Источник контрактов: репозиторий llama-runner (путь: <УКАЖИ>) или дамп
  llama-runner.txt рядом со скриптом. Строки промптов и правила валидации
  портируй ДОСЛОВНО из перечисленных Go-файлов. Если источника нет —
  остановись и спроси, не выдумывай.

## Жёсткие ограничения
- Python 3, только stdlib, один файл (как сейчас).
- Аддитивность: существующие категории, задачи, грейдеры, флаги, self-test и
  формат results.json/tsv/md не ломать; новые TSV-колонки — в конец.
- VERSION → "3.1b1"; новые задачи попадают в all_tasks/select_tasks
  (fingerprint инвалидирует старый resume автоматически).
- Тесты — часть каждой правки: каждая новая функция/грейдер покрыта self-test
  (эталон + антиэталон). Существующие проверки не ослаблять и не удалять.
- Исполнение shell-команд, сгенерированных моделью, — только через safe_sh:
  статический allow-list (test,[,echo,printf,cat,ls,head,tail,wc,grep,awk,sed,
  sort,uniq,tr,cut,mkdir,cp,mv,touch,find,go,python3,sh,bash), PATH-шим
  (symlink'и только на разрешённые), env -i, RLIMIT_CPU/FSIZE/NPROC,
  cwd=песочница, wall-timeout, запрет абсолютных путей и "..".
  Флаг --no-plan-exec: исполнение выключено → status="skip", не infra.
- Нет фичи сервера (/v1/messages, response_format=json_schema) →
  status="skip" с причиной, не infra_error.
- plan/verify всегда temp=0 (контракт планировщика детерминирован);
  в repeats-scope их не включать.
- Новые флаги документировать в help и в шапке-докстринге с примерами.
- Не коммить без прямой просьбы.

## Фаза 1 — plan + verify (критические разрывы 3.1/3.2)
1. Раздел runner_contract: константы-пины (RUNNER_PIN="1.11.4", MAX_STEPS=32,
   PLANNER_MAX_TOKENS=4096, PLANNER_REPAIRS=1, SUMMARY_MIN_RUNES=40,
   SUMMARY_CAP=300, ARTIFACT_CAP=4096, PRIOR_CAP=8, DANGEROUS, SHELL_BUILTINS)
   и функции-порты: planner_system, repair_prompt, parse_plan, validate_plan,
   order_plan, preflight_plan, step_prompt, prior_block, retry_block,
   pick_summary, looks_like_path. В self-test — sha1-пины ключевых строк.
2. safe_sh по ограничениям выше; shim-dir один на results_dir.
3. Категория **plan**, 5 задач: plan_go_func_tests, plan_readme_lines,
   plan_review_fix, plan_prose_words, plan_multi_deliverable.
   Каталог-фикстура зеркалит install.sh: auto (planner), qwen2.5-0.5b (light),
   qwen3.8-a3b (complex). Протокол — дословно как planner.Build: system +
   user, temp=0, max_tokens=4096; при невалидности один repair-раунд с
   repair_prompt(ошибка); итог first_pass / repaired / fallback.
   Признак answer_in_thinking: content пуст, reasoning_content непуст.
   Грейд: parse .10, schema .20, preflight .15, verify_disc .25,
   structure .20, grouping .10; ok = final_valid AND verify_disc.
   verify_disc — ключевое: фикстуры good/bad содержимого артефакта каждого
   шага, safe_sh: rc==0 на good, rc!=0 на bad; голые «wc -l FILE», «test -f X»
   без содержательной проверки — провал discrimination.
   grouping: est_swaps = число смен alias в порядке order_plan.
4. Категория **verify**, 3 задачи: verify_lines, verify_words_sections,
   verify_go_tests. Модель выдаёт ТОЛЬКО verify-команду;
   score=(good_pass+bad_rejected)/(1+n_bad); статический анти-паттерн-чек:
   «|| true», «| head», «| tail», голые wc/awk без exit — мгновенный провал.
5. Отчёт: колонки plan_first, plan_repair, plan_fallback, verify_disc
   в results.tsv/md; транскрипты планов и rc-логи good/bad — через _save_transcript.
Приёмка: --self-test зелёный (~15 новых проверок: цикл, dup id, unknown alias,
>32 шагов, self-dep, prose-verify, «|| true», awk без exit, кейсы pick_summary,
safe_sh dangerous/timeout/$(rm …)); --list-tasks содержит plan_* и verify_*.

## Фаза 2 — step + msgs (разрывы 3.3–3.6/3.8)
1. Рефакторинг run_agent(chat, task, sb, cfg, system=None, user=None);
   в результат добавить final_text; существующие вызовы не меняются.
2. Категория **step**, 5 задач:
   - step_prior_tests: prior-блок встроен в промпт; prior_use = тесты вызывают
     именно функцию из prior-артефакта;
   - step_retry_fix: дословный retry_block с реальным выводом падающего verify;
     ok = verify зелёный AND sha256 всех *_test.go не изменился AND маркер
     «// keep-me» из prior-работы сохранён;
   - step_prose_artifact: численный verify (wc), артефакт существует;
   - step_summary_shape: порт pick_summary к финальному тексту;
   - step_no_clarify: нет уточняющих вопросов вместо работы.
   Промпт — дословный step_prompt + prior_block/retry_block; инструменты —
   существующие + run_sh через safe_sh.
3. Категория **msgs**: feature_supports_messages (пробный POST /v1/messages);
   задачи msg_shape, msg_tool_roundtrip (Anthropic-tools {name,description,
   input_schema}; tool_result массивом текстовых блоков), msg_tool_error
   (is_error:true — модель признаёт ошибку, не галлюцинирует успех),
   msg_stream_contract (SSE-валидатор), msg_thinking_split.
4. В Chat.stream(): фиксация finish_reason/usage/[DONE] → checks
   stream_contract в speed-результате.
Приёмка: антиэталоны в self-test (изменённый тест-файл ловится хэшем;
SSE без message_stop ловится; проигнорированный is_error — провал).

## Фаза 3 — ru + вердикты + UX (разрыв 3.7)
1. Категория **ru**: ru_summary (кириллица ≥60% букв, 3–5 предложений,
   обязательные термины-основы, нет «Sure/Here is/As an AI»), ru_readme
   (wc -w численно, заголовки ##), ru_style (regex-проверяемые правила).
2. role_verdicts(row, cfg) → {planner, executor, interactive}, каждый —
   {verdict: good|marginal|no, reasons:[…]}:
   planner: (first≥.7 или first+repair≥.85) AND verify_disc≥.7 AND
            struct_schema≥.8 AND content жив во всех plan-задачах;
   executor: step_pass≥.75 AND retry_fix≥.5 AND go_compile≥.6;
   interactive: msg_tools AND msg_stream AND tools_fc≥.7 AND agent≥.6 AND
            tok_s≥минимума.
3. Флаги: --role {all,planner,executor,interactive} (маппинг на категории:
   planner=plan,verify,struct,needle; executor=step,go,agent;
   interactive=msgs,tools,agent,html); --cat-args "plan=--reasoning on
   --reasoning-budget 256" (перезапуск сервера между группами категорий);
   --quick пополнить: plan_go_func_tests, verify_lines, step_prior_tests,
   msg_tool_roundtrip, ru_summary.
4. results.md: таблица ролей с причинами; print_table — колонки вердиктов.
Приёмка: --role planner не запускает step/msgs; вердикты на reference-моделях
совпадают с ручным прогоном.

## Фаза 4 — e2e (опционально, ground truth / drift guard)
1. --runner-bin: реальный llama-runner -p auto -task … -plan-only -preflight
   -repo-map во временном config.json; грейд тем же validate_plan/preflight_plan;
   1–2 задачи на модель; сравнение validity rate с HTTP-уровнем (<10 пп).
2. --claude-bin: реальный claude -p с портом BuildClaudeEnv
   (ANTHROPIC_BASE_URL/AUTH_TOKEN/API_KEY, DEFAULT_{OPUS,SONNET,HAIKU,FABLE}_MODEL,
   CLAUDE_CODE_MAX_CONTEXT_TOKENS, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1),
   изолированный HOME с settings allow-list; cwd=песочница с prior-артефактами.
3. --runner-src: регенерация planner_system из prompt.go (литералы b.WriteString).
Отсутствие бинарников → skip, не infra.

## Процесс
- Фаза за фазой, внутри — маленькие логически завершённые шаги.
- После каждой фазы: ./gguf_skill_bench.py --self-test (обязательно зелёный),
  ./gguf_skill_bench.py --list-tasks, краткий отчёт: что сделано, какие проверки
  запущены, что осталось. К следующей фазе с красным self-test не переходить.
- В конце: smoke-прогон на одной доступной модели
  (--quick --only plan,verify,step,msgs,ru --limit 1) и показать хвост таблицы.