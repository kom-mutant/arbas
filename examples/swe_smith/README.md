# Обучение ARBAS и одиночного агента

Оба режима обучают Qwen3.5-2B через GRPO. Ревизия весов, Full FT, FP8-роллауты,
песочница и тестовая награда заданы общим конфигом. В режиме `hierarchical`
оркестратор делегирует работу моделям OpenRouter и обучает LinUCB. В режиме
`single` модель сама вызывает `read_file`, `edit_file` и `bash`.

## Модели OpenRouter

Пул LinUCB и резервные цены в долларах за миллион токенов заданы в `training.yaml`.
LinUCB учитывает качество назначения и плавно штрафует расход токенов и стоимость
API с одинаковым весом. У каждого компонента штраф достигает половины своего
максимума на `25 000` токенов и `$0.003` соответственно. Стоимость берётся из
ответов API, при отсутствии стоимости используется таблица цен.

| Роль | Модель | Вход | Выход |
| --- | --- | ---: | ---: |
| Субагент, модель по умолчанию | `qwen/qwen3.7-flash` | 0.030 | 0.130 |
| Субагент | `deepseek/deepseek-v4.1-flash` | 0.051 | 0.203 |
| Субагент | `minimax/minimax-m3.1-flash` | 0.075 | 0.300 |
| Судья | `google/gemma-4-26b-a4b-it` | 0.048 | 0.173 |

OpenRouter выбирает по цене среди провайдеров, поддерживающих параметры запроса
и квантизацию из списка `bf16`, `fp16`, `fp8`, `mxfp8`, `unknown`.
Субагенты используют `reasoning.effort: low`, у судьи reasoning выключен.
На ход оркестратора и субагента отводится до 4 096 токенов, на ответ судьи — 1 024.
У оркестратора до семи делегирований, у субагента до семи ходов с инструментами.
Для каждого зарезервирован отдельный ход на финальный отчёт. У одиночного агента
до 20 ходов, включая отчёт.

В обоих режимах GRPO получает ноль за нерешённый эпизод. Для решённого
эпизода штраф растёт с суммой входных и выходных токенов политики и всех её
субагентов. На 120 000 токенов он равен 0.1 и при дальнейшем росте расхода
приближается к 0.2. Вызовы судьи относятся к обучению LinUCB и учитываются
отдельно в метриках.

## Данные и окружение

Положите готовый набор в постоянный каталог с файлами `train.jsonl`,
`val.jsonl` и `sources.json`. В train 2 000 задач Nemotron/SWE-smith,
в val 500 задач SWE-bench Verified. При старте лаунчер проверяет SHA-256,
уникальность задач и пересечения репозиториев.

`training_pilot.yaml` использует первые 4 задачи и батч из 2 задач.
`training.yaml` использует все 2 000 задач и батч из 8.
Оба конфига делают по 4 попытки на задачу. Для обучения запускаются целевые
тесты и регрессии из тех же файлов. Все тесты Verified запускает официальный
harness после обучения.

Установите окружение из выделения Linux x86_64 с доступом к источникам пакетов.

```bash
bash examples/swe_smith/setup_training.sh
bash examples/swe_smith/setup_training.sh --verified
```


Первый вызов синхронизирует `.venv` на Python 3.12 с `requirements.txt`.
Стек обучения использует PyTorch 2.11.0 и vLLM 0.24.0, оба с CUDA 12.9,
и Transformers 5.10.4. veRL 0.9.1 собирается из архива PyPI с проверкой
SHA-256 и локальным патчем для FP8 Qwen3.5, изоляции сокетов между запусками
и передачи ошибок vLLM тренеру.

Второй вызов ставит `swebench==5.0.2` из `verified-requirements.txt`
в `.venv-verified`. При изменении зависимостей обучения обновите
`requirements.in` и пересоберите lockfile через `setup_training.sh --lock`.
Команда пересборки lockfile Verified записана в его заголовке.

В режиме `hierarchical` субагенты и судья обращаются к OpenRouter через VPS.
Храните ключ доступа к VPS в переменной `OPENROUTER_API_KEY` в
`~/.config/arbas/machine.env` с правами 600. Туда же можно добавить
`WANDB_API_KEY`. Для `single` нужен только ключ W&B. При уже выполненном
`wandb login` можно использовать сохранённую авторизацию.
`WANDB_MODE=offline` включает запись метрик без отправки в W&B.
Имя запуска в W&B совпадает с именем каталога эксперимента. При возобновлении
из того же каталога метрики продолжают записываться в тот же запуск W&B.

## Пилоты на Slurm

Отправляйте задания с login-ноды из корня репозитория. Создайте `outputs/slurm`
до первого `sbatch`. Slurm открывает файлы вывода до выполнения скрипта и
дописывает в них при повторном запуске с тем же JobID.

Пилот использует `brainlab-short` с лимитом в два часа. В этом классе задания
защищены от вытеснения заданиями `normal`, `highmem` и `batch` своей лаборатории.
Четыре задачи проходят за два шага. При штатном завершении сохраняется только
чекпойнт второго шага.

```bash
data_dir="$HOME/arbas-data/experiment"
mkdir -p outputs/slurm

sbatch --job-name=arb-pilot --qos=brainlab-short --time=02:00:00 \
  examples/swe_smith/train.sbatch "$HOME/arbas-runs/arb-pilot" \
  --data-dir "$data_dir" --config examples/swe_smith/training_pilot.yaml --agent-mode hierarchical

sbatch --job-name=single-pilot --qos=brainlab-short --time=02:00:00 \
  examples/swe_smith/train.sbatch "$HOME/arbas-runs/single-pilot" \
  --data-dir "$data_dir" --config examples/swe_smith/training_pilot.yaml --agent-mode single
```


`train.sbatch` открывает rootless Docker через `slurm-docker-session`.
Имя workspace зависит от каталога запуска. Кэш Hugging Face хранится в
`SLURM_CACHE_DIR`, чекпойнты живут в указанном постоянном каталоге.
Изнутри уже выделенной сессии с Docker ту же конфигурацию можно запустить через
`run.sh train --run-dir … --data-dir … --config … --agent-mode …`.

Для проверки восстановления отправьте `USR1` скрипту задания ещё во время
сбора первого батча.

```bash
scancel --batch --signal=USR1 JOB_ID
```


За час до лимита времени Slurm отправляет `USR1` в batch-shell. Тренер завершает
текущий шаг и публикует чекпойнт. Если обучение ещё не закончено, скрипт пробует
`scontrol requeue`. При отказе скрипт указывает путь к чекпойнту и завершает задание
с кодом 0. Для продолжения повторите тот же `sbatch`.
[Сигнал по лимиту времени](https://slurm.schedmd.com/sbatch.html#OPT_signal)

При вытеснении `brainlab-batch` получает `SIGTERM` в шаге `srun` и до 120 секунд
на завершение. Slurm сам возвращает задание в очередь. Возобновление берёт
последний опубликованный чекпойнт с оптимизатором, позицией в данных и LinUCB.
Работа после этой точки может повториться. В полном конфиге чекпойнт пишется
после каждого шага.

Перед большим запуском сверяйте на обоих пилотах ненулевой градиент, конечные
log-probs, ноль разрывов траекторий, загрузку обновлённых весов в vLLM и следующий
шаг после возобновления. Пилот даёт 16 попыток на режим.
Для запуска с изменившимся конфигом укажите новый каталог эксперимента.
Проверьте RAM в строках `.batch` и `.0` команды
`sacct` по JobID пилота. `MaxRSS` показывает максимум по задачам шага.
[Поля sacct](https://slurm.schedmd.com/sacct.html#SECTION_Job-Accounting-Fields)

```bash
sacct -j JOB_ID --format=JobID,State,ExitCode,AllocTRES,MaxRSS
```

### Логи и метрики обучения

- `*-controller.log` показывает подготовку задачи, делегирования, запуск оценки и итог `done:`. У каждой строки есть ID роллаута. Итог содержит статус, число ходов, токены обеих ролей и результаты F2P/P2P. Траектория с командами, выводом, отчётами и патчем лежит в `rollouts/` под тем же ID. Старые траектории удаляются при достижении лимита хранения.
- В `.out` задания `completed` считает законченные роллауты, а `solved` показывает, сколько прошли тесты из числа оценённых. `retries` показывает количество повторов в текущем батче. `Batch outcomes` появляется после сбора батча, до обновления весов.
- В W&B `quality/rollout_solve_rate` делит успешные попытки на валидно оценённые. `quality/task_solve_rate` делит задачи с хотя бы одним решением на все задачи батча. `quality/*_without_evaluation` показывает пробелы в покрытии. `quality/mean_f2p_pass_fraction` отражает долю прошедших F2P в среднем по попыткам. `training/reward` содержит обучающую награду с учётом штрафа.
- `efficiency/` показывает входные и выходные токены политики и субагентов на запланированный роллаут, а также общий вход субагентов на шаг. В числитель входит полученная телеметрия повторов. `attempt_telemetry_coverage` показывает долю попыток, для которых пришла телеметрия воркера. `actual_usd_per_step` и `estimated_usd_per_step` разделяют стоимость по данным API и оценку по заданному тарифу. В `timing_s/` измеряется время этапов шага. `timing/worker_*` показывает среднее суммарное время воркеров на роллаут, включая повторы и параллельную работу.
- `agentlightning.wandb_metrics` задаёт список метрик, которые тренер отправляет в W&B после шага. Полная диагностика сохраняется в выводе тренера.

## Полное обучение на Slurm

Каждое задание запрашивает одну H200 и 128 GiB RAM. Два таких задания одного
пользователя одновременно помещаются только на разных нодах при лимите
128 GiB на ноду. Отправляйте их без `--nodelist`, чтобы Slurm мог выбрать
любую свободную ноду и при первом запуске, и после вытеснения.

```bash
data_dir="$HOME/arbas-data/experiment-deepseek"
mkdir -p outputs/slurm

sbatch --qos=brainlab-short --time=04:00:00 --job-name=hierarch-grpo examples/swe_smith/train.sbatch \
  "$HOME/arbas-runs/hierarch-grpo-deepseek" hierarch-grpo \
  --data-dir "$data_dir" --config examples/swe_smith/training.yaml --agent-mode hierarchical

sbatch --qos=brainlab-short --time=04:00:00 --job-name=single-full examples/swe_smith/train.sbatch "$HOME/arbas-runs/single-full" \
  --data-dir "$data_dir" --config examples/swe_smith/training.yaml --agent-mode single
```

В полном hierarchical-профиле работают до 32 воркеров с DeepSeek через VPS.
`max_train_instances: null` загружает весь train split из проверенного manifest.
Профиль `experiment-deepseek` использует набор запуска 11705 с исключениями
из `sources.json`. При 1 899 задачах veRL формирует 237 полных батчей по 8
и пропускает последний неполный батч.
У запуска в новом каталоге будет собственный ID W&B. Первые два чекпойнта
этого же запуска позволяют сверить слияние траекторий, награды, расход API
и память. Для возобновления повторите исходную команду с тем же каталогом.

В примерах указан `brainlab-short` с лимитом 4 часа. Храните каталоги
запусков в `$HOME`, чтобы они были доступны на обеих нодах. Пути к данным, лимит
воркеров и локальные ресурсы Ray можно менять при неизменном содержимом
датасета и параметрах обучения.

## Артефакты и ресурсы

- `checkpoints/` хранит последнюю опубликованную точку. При сохранении нужно
  место для двух полных чекпойнтов. Предыдущий удаляется после публикации
  нового. В `run_identity.json` записаны SHA-256 данных,
  параметры обучения и постоянный ID W&B.
- Завершённые эпизоды сжимаются в `.json.gz`. При публикации чекпойнта
  старые эпизоды удаляются до лимита `rollout_trace_limit_gib` (8 GiB).
  Логи тренера, шлюза и контроллера пишутся отдельно.
- Образы скачиваются по мере надобности. `--prefetch-images`
  заполняет кэш заранее. Настройка `image_cache_gib` (120 GiB)
  ограничивает объём учтённых образов. Удаляются только образы,
  загруженные этим кэшем, когда у них нет контейнеров. Хранилище Docker на
  `/data` остаётся на ноде между заданиями. При нехватке свободного места
  Docker-сессия может не запуститься. В своей сессии проверьте `docker system df`
  и удалите ненужные собственные образы командой `docker image rm IMAGE`.
- Песочницы запускаются с `--network=none`, без монтирований и секретов.
  В `slurm-docker-session` контейнеры и хостовые процессы делят общий бюджет
  CPU, RAM и 4 096 процессов и потоков на задание на каждой ноде. Пределы задаёт
  cgroup Slurm. Действие флагов Docker `--memory`, `--cpus` и `--pids-limit`
  в этой схеме не гарантируется. `train.sbatch` задаёт по одному потоку для
  OpenMP и BLAS и отключает параллелизм токенизаторов.
- Полный профиль запускает до 32 воркеров. Песочница запрашивает 1 CPU
  и 6 GiB RAM. После снятия патча рабочий контейнер закрывается, затем evaluator
  применяет этот патч в свежем контейнере с Python и зависимостями из образа.
  `AGL_MAX_LOCAL_JOBS` переопределяет число воркеров.
- Для памяти смотрите cgroup всей джобы. Путь можно найти по `/proc/<PID тренера>/cgroup`
  и подняться до родителя, охватывающего все шаги джобы. Читайте `memory.current`,
  `anon` и `inactive_file` в `memory.stat`, `memory.pressure` и прирост
  `oom_kill` в `memory.events`. Читайте `memory.max` как есть. Если он равен
  `max`, проверьте ограничение родительской cgroup.
- Для офлайн-тестов SunPy песочница обновляет таблицу leap seconds Astropy
  из зафиксированной [таблицы IERS](https://hpiers.obspm.fr/eoppc/bul/bulc/Leap_Second.dat).
  Версия из бюллетеня 72 действительна до 28 июня 2027 года.

### Сравнение лимитов вывода DeepSeek

Команда ниже отправляет два платных запроса. После первых чекпойнтов выберите
`.json.gz` эпизода с содержательным поручением `fix`. Оба запроса используют
одинаковую сохранённую историю до вызова инструмента и текущие настройки
модели. Инструменты из ответа не исполняются.

```bash
.venv/bin/python - /path/to/episode.json.gz <<'PY_COMPARE'
import gzip
import json
import os
import sys
from pathlib import Path

from openai import OpenAI

from examples.swe_smith.hierarchical.agents import _WORKER_TOOLS, _tool_schema
from examples.swe_smith.hierarchical.config import AgentSettings, resolve_worker_api_keys
from examples.swe_smith.train_smith_agent import build_agent_config

with gzip.open(sys.argv[1], "rt") as file:
    episode = json.load(file)
assignment = next(a for a in episode["assignments"] if a["profile"] == "fix" and any(
    message.get("tool_calls") for message in a["messages"]
))
history = assignment["messages"]
end = next(i for i, message in enumerate(history) if message.get("tool_calls"))
settings = AgentSettings.model_validate_json(build_agent_config(Path("examples/swe_smith/training.yaml")))
key, _ = resolve_worker_api_keys(settings, os.environ)
tools = [_tool_schema(name, *spec) for name, spec in _WORKER_TOOLS.items()]
with OpenAI(base_url=settings.subagent.base_url, api_key=key, max_retries=0) as client:
    request = settings.subagent.request_kwargs(base_url=str(client.base_url))
    for limit in (4096, 8192):
        request["max_tokens"] = limit
        response = client.chat.completions.create(messages=history[:end], tools=tools, **request)
        choice = response.choices[0]
        print(limit, getattr(response, "provider", None), choice.finish_reason)
        print(response.usage.model_dump_json() if response.usage is not None else None)
        for call in choice.message.tool_calls or ():
            print(call.function.name, _WORKER_TOOLS[call.function.name][0].model_validate_json(call.function.arguments))
PY_COMPARE
```

Сверьте `finish_reason`, полноту аргументов, пригодность выбранных команд
и стоимость. Одной пары достаточно, чтобы увидеть конкретное усечение.
Влияние лимита на решаемость требует сравнения на нескольких задачах.

## Оценка на 500 задачах Verified

Запускайте оценку в выделении с GPU и отдельным Docker workspace. Пример
из корня репозитория на login-ноде.

```bash
srun -p gpu --qos=brainlab-normal --time=1-00:00:00 --gres=gpu:h200:1 \
  --ntasks=1 -c16 --mem=112G --pty slurm-docker-session --workspace arbas-verified -- bash
```

Если открываете несколько Docker-сессий на одной ноде, задайте каждой своё имя
workspace. Команды оценки выполняйте внутри открытой сессии. По умолчанию берётся
последний полный чекпойнт, `--checkpoint` выбирает конкретный. Веса экспортируются
на время генерации. Предсказания и отчёт harness сохраняются в
`RUN_DIR/verified/` под хешем весов, конфига, датасета и состояния LinUCB.
Повторный запуск продолжает с сохранённых предсказаний.

```bash
bash examples/swe_smith/run.sh evaluate --run-dir "$HOME/arbas-runs/arb-full" \
  --data-dir "$HOME/arbas-data/experiment"

bash examples/swe_smith/run.sh evaluate --run-dir "$HOME/arbas-runs/single-full" \
  --data-dir "$HOME/arbas-data/experiment"
```


`--max-workers` задаёт размер батча и параллелизм генерации и оценки (по умолчанию 4).
Harness проверяет каждый батч на уже загруженных образах. Образы батча удерживаются
в Docker-кэше до окончания проверки. Если они вместе превышают лимит кэша,
уменьшите `--max-workers`. В Verified-песочнице используется conda-окружение
`testbed`, если оно есть в образе.

При оценке LinUCB выбирает модель с максимальной предсказанной наградой.
Для проверки вклада роутера добавьте к запуску ARBAS
`--fixed-subagent qwen/qwen3.7-flash`. Эта оценка попадёт в отдельную папку.

## Отдельная машина с Docker

Для GPU-сервера без Docker запустите `run.sh train --remote` с теми же
`--data-dir` и `--config`. В `~/.config/arbas/machine.env` задайте общий
`AGL_KEY` для сервера и воркера. На машине с Docker установите воркер
`uv venv --python 3.12 .venv && uv pip install -e '.[worker]'`.

Создайте там профиль `~/.config/arbas/ipavlov.env` с `SSH_TARGET`,
`REMOTE_REPO_DIR`, `AGL_KEY` и ключом OpenRouter для `hierarchical`.
Команда `bash examples/swe_smith/run.sh worker ipavlov` откроет loopback-туннель
на сервер и запустит контроллер. На двух машинах используйте одну версию кода.
Для общего чекпойнта LinUCB тренер и воркеры должны видеть один каталог
запуска через общую файловую систему.
