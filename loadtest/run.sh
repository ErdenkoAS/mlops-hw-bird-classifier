#!/bin/bash
# Нагрузочный тест контейнера под лимитами проверяющего сервера (4 CPU, 16 ГБ).
#
#   loadtest/run.sh                 # образ bird:local, ступени 1 2 4 8 16 клиентов по 60 с
#   loadtest/run.sh <образ>         # другой образ
#   STAGES="1 4" DURATION=20s SOAK_DURATION=30s loadtest/run.sh   # быстрый пробный прогон
#
# Результаты складываются в loadtest/results/.
set -uo pipefail

IMAGE="${1:-bird:local}"
STAGES="${STAGES:-1 2 4 8 16}"
DURATION="${DURATION:-60s}"
SOAK_USERS="${SOAK_USERS:-4}"
SOAK_DURATION="${SOAK_DURATION:-180s}"
CPUS="${CPUS:-4}"
MEMORY="${MEMORY:-16g}"
PORT="${PORT:-8080}"
NAME=bird-loadtest

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/loadtest/results"
mkdir -p "$OUT"
: > "$OUT/stats.csv"
: > "$OUT/stages.csv"

docker rm -f "$NAME" >/dev/null 2>&1
docker run --detach --name "$NAME" --cpus "$CPUS" --memory "$MEMORY" --publish "$PORT:8080" "$IMAGE" >/dev/null || exit 1
trap 'kill "$SAMPLER" 2>/dev/null; docker rm -f "$NAME" >/dev/null 2>&1' EXIT

python "$ROOT/scripts/smoke_test.py" "http://localhost:$PORT" || exit 1

{
  echo "date: $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "image: $IMAGE"
  echo "image_id: $(docker image inspect "$IMAGE" --format '{{.Id}}')"
  echo "image_arch: $(docker image inspect "$IMAGE" --format '{{.Os}}/{{.Architecture}}')"
  echo "container_limits: cpus=$CPUS memory=$MEMORY"
  echo "host_cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo 2>/dev/null)"
  echo "host_os: $(uname -srm)"
  echo "docker_cpus: $(docker info --format '{{.NCPU}}')"
  echo "docker_memory_bytes: $(docker info --format '{{.MemTotal}}')"
  echo "docker_version: $(docker version --format '{{.Server.Version}}')"
  echo "locust: $(locust --version 2>/dev/null | head -1)"
  echo "stages: $STAGES x $DURATION, soak: $SOAK_USERS x $SOAK_DURATION"
} > "$OUT/environment.txt"

# Потребление CPU и памяти контейнером, примерно раз в 2-3 секунды
(
  while true; do
    line="$(docker stats --no-stream --format '{{.CPUPerc}};{{.MemUsage}}' "$NAME" 2>/dev/null)"
    [ -n "$line" ] && echo "$(date +%s);$line" >> "$OUT/stats.csv"
    sleep 1
  done
) &
SAMPLER=$!

run_stage() {  # имя ступени, число клиентов, длительность
  echo "--- $1: клиентов $2, длительность $3"
  echo "$1;$2;start;$(date +%s)" >> "$OUT/stages.csv"
  locust -f "$ROOT/loadtest/locustfile.py" --headless --only-summary \
    --users "$2" --spawn-rate "$2" --run-time "$3" \
    --host "http://localhost:$PORT" \
    --csv "$OUT/$1" --html "$OUT/$1.html" 2>&1 | grep -E '^(Type|-+\||POST|\s+Aggregated)' | head -4
  echo "$1;$2;end;$(date +%s)" >> "$OUT/stages.csv"
  sleep 5
}

for users in $STAGES; do
  run_stage "users_$(printf '%02d' "$users")" "$users" "$DURATION"
done
run_stage "soak" "$SOAK_USERS" "$SOAK_DURATION"

kill "$SAMPLER" 2>/dev/null
docker logs "$NAME" 2>&1 | grep -c ' 500 ' > "$OUT/server_500_count.txt"
python "$ROOT/loadtest/make_summary.py"
