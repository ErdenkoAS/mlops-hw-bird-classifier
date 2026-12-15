#!/bin/bash
# Локальная проверка ДЗ2 по критериям задания. Применяет манифесты во временном
# namespace текущего кластера, как это сделает скрипт курса, и проходит по пунктам.
#
#   scripts/k8s_check.sh            # всё, включая доп. задания
#   KEEP=1 scripts/k8s_check.sh     # не удалять namespace после проверки
#   SKIP_HPA=1 SKIP_UPDATE=1 scripts/k8s_check.sh   # только обязательная часть
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NS="hw2-check-$(date +%s)"
LOCAL_PORT="${LOCAL_PORT:-18080}"
URL="http://localhost:$LOCAL_PORT"
IMAGE_V2="${IMAGE_V2:-ghcr.io/erdenkoas/mlops-hw-bird-classifier:1.2.0}"
PASSED=0
FAILED=0
PF_PID=""

k() { kubectl -n "$NS" "$@"; }
section() { echo; echo "=== $*"; }
ok() { echo "ok   $*"; PASSED=$((PASSED + 1)); }
fail() { echo "FAIL $*"; FAILED=$((FAILED + 1)); }
check() { if [ "$1" = "$2" ]; then ok "$3 ($1)"; else fail "$3: получено '$1', ожидалось '$2'"; fi; }

cleanup() {
  [ -n "$PF_PID" ] && kill "$PF_PID" 2>/dev/null && wait "$PF_PID" 2>/dev/null
  if [ "${KEEP:-0}" = "1" ]; then
    echo; echo "namespace $NS оставлен, удалить: kubectl delete namespace $NS"
  else
    kubectl delete namespace "$NS" --wait=false >/dev/null 2>&1
  fi
}
trap cleanup EXIT

port_forward() {  # (пере)запускает проброс порта к Service
  [ -n "$PF_PID" ] && kill "$PF_PID" 2>/dev/null && wait "$PF_PID" 2>/dev/null
  k port-forward service/inference "$LOCAL_PORT:8080" >/dev/null 2>&1 &
  PF_PID=$!
  for _ in $(seq 1 20); do
    curl -fs "$URL/v2/health/live" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  return 1
}

# После rollout старые Pod ещё несколько секунд завершаются, а port-forward к Service
# может выбрать именно такой Pod. Ждём, пока останутся только актуальные.
settle() {
  k rollout status deployment/inference --timeout=300s >/dev/null 2>&1
  for _ in $(seq 1 60); do
    total="$(k get pods -l app=inference --no-headers 2>/dev/null | wc -l | tr -d ' ')"
    want="$(k get deployment inference -o jsonpath='{.status.replicas}')"
    [ "$total" = "$want" ] && [ "$(ready_replicas)" = "$want" ] && break
    sleep 1
  done
  port_forward
}

# Версия сервиса в каждом Pod, спрошенная изнутри: "1.1.0 1.1.0"
pod_versions() {
  for pod in $(pods); do
    k exec "$pod" -- python -c "import json,urllib.request as u; print(json.load(u.urlopen('http://localhost:8080/v2', timeout=10))['version'])" 2>/dev/null
  done | sort -u | tr '\n' ' ' | sed 's/ $//'
}

http_code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
json_field() { python3 -c "import json,sys; print(json.load(sys.stdin)$1)" 2>/dev/null; }
ready_replicas() { k get deployment inference -o jsonpath='{.status.readyReplicas}'; }
pods() { k get pods -l app=inference --field-selector=status.phase=Running -o jsonpath='{.items[*].metadata.name}'; }

# Запрос на предсказание изнутри Pod: печатает "<код> <число значений в ответе>"
IN_POD_INFER='import json,sys,urllib.request as u
b=json.dumps({"inputs":[{"name":"pixel_values","shape":[1,3,260,260],"datatype":"FP32","data":[0]*202800}]}).encode()
r=u.urlopen(u.Request(sys.argv[1]+"/v2/models/"+sys.argv[2]+"/infer",data=b,headers={"Content-Type":"application/json"}),timeout=120)
print(r.status,len(json.load(r)["outputs"][0]["data"]))'

# Нагрузка изнутри кластера: N потоков без пауз шлют запросы на Service
IN_POD_LOAD='import json,sys,threading,urllib.request as u
b=json.dumps({"inputs":[{"name":"pixel_values","shape":[1,3,260,260],"datatype":"FP32","data":[0]*202800}]}).encode()
def loop():
    while True:
        try: u.urlopen(u.Request("http://inference:8080/v2/models/"+sys.argv[1]+"/infer",data=b,headers={"Content-Type":"application/json"}),timeout=120).read()
        except Exception: pass
ts=[threading.Thread(target=loop) for _ in range(int(sys.argv[2]))]
[t.start() for t in ts]; [t.join() for t in ts]'

# ---------------------------------------------------------------------------
section "Кластер"
echo "контекст: $(kubectl config current-context)"
check "$(kubectl auth can-i '*' '*' --all-namespaces 2>/dev/null)" "yes" "права администратора кластера"
kubectl create namespace "$NS" >/dev/null || exit 1
echo "namespace: $NS"
k apply -f "$ROOT/k8s/" || { fail "kubectl apply -f k8s/"; exit 1; }
ok "манифесты применены"

# ---------------------------------------------------------------------------
section "Job и том с моделью"
if k wait --for=condition=complete job/model-download --timeout=300s >/dev/null 2>&1; then
  ok "Job model-download завершён"
else
  fail "Job model-download не завершился за 300 с"; k describe job model-download | tail -15
fi
k logs job/model-download 2>/dev/null | sed 's/^/     /'
check "$(k get pvc inference-data -o jsonpath='{.status.phase}')" "Bound" "PVC inference-data"

# ---------------------------------------------------------------------------
section "Deployment: реплики, версия образа, ресурсы"
if k rollout status deployment/inference --timeout=300s >/dev/null 2>&1; then ok "rollout завершён"; else fail "rollout не завершился"; k get pods; fi
check "$(ready_replicas)" "2" "готовых реплик"
IMAGE="$(k get deployment inference -o jsonpath='{.spec.template.spec.containers[0].image}')"
echo "     образ: $IMAGE"
case "$IMAGE" in
  *@sha256:*) ok "версия образа зафиксирована (digest)" ;;
  *:latest) fail "образ с тегом latest: версия не зафиксирована" ;;
  *:*) ok "версия образа зафиксирована (тег ${IMAGE##*:})" ;;
  *) fail "у образа нет тега" ;;
esac
RES="$(k get deployment inference -o jsonpath='{.spec.template.spec.containers[0].resources}')"
echo "     ресурсы: $RES"
for key in requests limits; do
  for res in cpu memory; do
    value="$(k get deployment inference -o jsonpath="{.spec.template.spec.containers[0].resources.$key.$res}")"
    [ -n "$value" ] && ok "$key.$res = $value" || fail "$key.$res не задан"
  done
done
check "$(k get service inference -o jsonpath='{.spec.type}')" "ClusterIP" "тип Service"

# ---------------------------------------------------------------------------
section "Доступность: DNS из отдельного Pod и port-forward"
MODEL_NAME="$(k get configmap inference-config -o jsonpath='{.data.MODEL_NAME}')"
DNS="$(k run dns-check --rm -i --quiet --restart=Never --image="$IMAGE" --command -- \
  python -c "import urllib.request as u; print(u.urlopen('http://inference:8080/v2/health/ready', timeout=10).read().decode())" 2>/dev/null | tail -1)"
check "$DNS" '{"ready":true}' "http://inference:8080 из отдельного Pod"

port_forward && ok "port-forward на localhost:$LOCAL_PORT" || fail "port-forward"
check "$(curl -s "$URL/v2/models/$MODEL_NAME" | json_field '["name"]')" "$MODEL_NAME" "метаданные модели: name"
echo "     вход: $(curl -s "$URL/v2/models/$MODEL_NAME" | json_field '["inputs"]')"
INFER="$(curl -s -X POST -H 'Content-Type: application/json' --data-binary "@$ROOT/examples/infer-request.json" "$URL/v2/models/$MODEL_NAME/infer")"
check "$(echo "$INFER" | json_field '["outputs"][0]["shape"]')" "[1, 525]" "inference по examples/infer-request.json"

# ---------------------------------------------------------------------------
section "Том: обе реплики считают с него, запись запрещена"
MODEL_PATH="$(k get configmap inference-config -o jsonpath='{.data.MODEL_PATH}')"
for pod in $(pods); do
  check "$(k exec "$pod" -- python -c "$IN_POD_INFER" http://localhost:8080 "$MODEL_NAME" 2>/dev/null)" "200 525" "inference в $pod"
  check "$(k exec "$pod" -- sh -c 'echo $MODEL_PATH')" "$MODEL_PATH" "MODEL_PATH из ConfigMap в $pod"
  if k exec "$pod" -- sh -c 'touch /models/.write-test' >/dev/null 2>&1; then fail "том в $pod доступен на запись"; else ok "том в $pod только для чтения"; fi
done
STAMP_BEFORE="$(k exec "$(pods | cut -d' ' -f1)" -- stat -c '%Y %s' "$MODEL_PATH")"

# ---------------------------------------------------------------------------
section "Пробы и восстановление после удаления Pod"
for probe in readinessProbe livenessProbe; do
  path="$(k get deployment inference -o jsonpath="{.spec.template.spec.containers[0].$probe.httpGet.path}")"
  [ -n "$path" ] && ok "$probe: $path" || fail "$probe не настроена"
done
BEFORE_DELETE="$(pods)"
VICTIM="$(echo "$BEFORE_DELETE" | cut -d' ' -f1)"
k delete pod "$VICTIM" --wait=false >/dev/null
sleep 3
k rollout status deployment/inference --timeout=180s >/dev/null 2>&1
k wait --for=condition=Ready pod -l app=inference --timeout=180s >/dev/null 2>&1
check "$(ready_replicas)" "2" "готовых реплик после удаления $VICTIM"
NEW_POD=""
for pod in $(pods); do
  case " $BEFORE_DELETE " in *" $pod "*) ;; *) NEW_POD="$pod" ;; esac
done
[ -n "$NEW_POD" ] && echo "     новая реплика: $NEW_POD" || fail "новая реплика не найдена"
check "$(k exec "$NEW_POD" -- stat -c '%Y %s' "$MODEL_PATH")" "$STAMP_BEFORE" "новая реплика видит тот же файл модели (время изменения и размер)"
check "$(k get job model-download -o jsonpath='{.status.succeeded}')" "1" "Job не запускался повторно"
check "$(k exec "$NEW_POD" -- python -c "$IN_POD_INFER" http://localhost:8080 "$MODEL_NAME" 2>/dev/null)" "200 525" "inference в новой реплике $NEW_POD"

# ---------------------------------------------------------------------------
section "ConfigMap: смена MODEL_NAME"
k patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"renamed-model"}}' >/dev/null
k rollout restart deployment/inference >/dev/null
settle
check "$(curl -s "$URL/v2/models/renamed-model" | json_field '["name"]')" "renamed-model" "новое имя в метаданных"
check "$(http_code "$URL/v2/models/$MODEL_NAME")" "404" "старое имя больше не отвечает"
k patch configmap inference-config --type merge -p "{\"data\":{\"MODEL_NAME\":\"$MODEL_NAME\"}}" >/dev/null
k rollout restart deployment/inference >/dev/null
settle

# ---------------------------------------------------------------------------
if [ "${SKIP_FEATURES:-0}" != "1" ]; then
  section "Доп. 8: база признаков"
  post() { curl -s -X POST -H 'Content-Type: application/json' --data-binary "@$ROOT/examples/$1" "$URL/v2/models/$MODEL_NAME/infer"; }
  # разница оценки класса 211 между запросом с регионом и запросом без него
  region_delta() {
    python3 - "$1" "$2" 2>/dev/null <<'PY'
import json, sys
plain, region = (json.loads(x)["outputs"][0]["data"][211] for x in sys.argv[1:3])
print(round(region - plain, 2))
PY
  }
  set_feature() { k exec deploy/feature-db -- sh -c "redis-cli -a \"\$REDIS_PASSWORD\" --no-auth-warning HSET features:region:antarctica 211 $1" >/dev/null 2>&1; }

  check "$(k get secret inference-db -o jsonpath='{.metadata.name}' 2>/dev/null)" "inference-db" "Secret"
  for name in FEATURE_DB_USERNAME FEATURE_DB_PASSWORD; do
    check "$(k get deployment inference -o jsonpath="{.spec.template.spec.containers[0].env[?(@.name==\"$name\")].valueFrom.secretKeyRef.name}")" "inference-db" "$name приходит из Secret"
  done
  k rollout status deployment/feature-db --timeout=180s >/dev/null 2>&1 && ok "база признаков запущена" || { fail "база признаков не запустилась"; k get pods -l app=feature-db; }

  PLAIN="$(post infer-request.json)"
  REGION="$(post infer-request-region.json)"
  check "$(echo "$REGION" | json_field '["parameters"]')" "{'region': 'antarctica', 'features_applied': 3}" "ответ с признаками региона"
  check "$(region_delta "$PLAIN" "$REGION")" "4.0" "оценка класса 211 выросла на значение признака из базы"

  set_feature 10.0
  check "$(region_delta "$PLAIN" "$(post infer-request-region.json)")" "10.0" "после изменения признака в базе ответ изменился"
  set_feature 4.0

  # Учётные данные действительно берутся из Secret: меняем пароль, перезапускаем базу и сервис
  k patch secret inference-db --type merge -p "{\"stringData\":{\"password\":\"rotated-$(date +%s)\"}}" >/dev/null
  k rollout restart deployment/feature-db deployment/inference >/dev/null
  k rollout status deployment/feature-db --timeout=180s >/dev/null 2>&1
  settle
  check "$(region_delta "$(post infer-request.json)" "$(post infer-request-region.json)")" "4.0" "после смены пароля в Secret сервис подключается к базе"
fi

# ---------------------------------------------------------------------------
if [ "${SKIP_UPDATE:-0}" != "1" ]; then
  section "Доп. 6: обновление и откат"
  V1="$(curl -s "$URL/v2" | json_field '["version"]')"
  echo "     версия до обновления: $V1"
  k set image deployment/inference "inference=$IMAGE_V2" >/dev/null
  if k rollout status deployment/inference --timeout=300s >/dev/null 2>&1; then
    settle
    V2="$(curl -s "$URL/v2" | json_field '["version"]')"
    [ -n "$V2" ] && [ "$V2" != "$V1" ] && ok "после обновления версия $V2" || fail "версия после обновления: '$V2'"
    check "$(pod_versions)" "${IMAGE_V2##*:}" "версия во всех репликах после обновления"
    check "$(ready_replicas)" "2" "готовых реплик после обновления"
    k rollout undo deployment/inference >/dev/null 2>&1
    settle
    check "$(curl -s "$URL/v2" | json_field '["version"]')" "$V1" "после отката версия"
    check "$(pod_versions)" "$V1" "версия во всех репликах после отката"
    check "$(ready_replicas)" "2" "готовых реплик после отката"
  else
    fail "обновление на $IMAGE_V2 не завершилось"; k get pods
    k rollout undo deployment/inference >/dev/null
  fi
fi

# ---------------------------------------------------------------------------
if [ "${SKIP_HPA:-0}" != "1" ]; then
  section "Доп. 7: HPA"
  check "$(k get hpa inference -o jsonpath='{.spec.minReplicas}-{.spec.maxReplicas}')" "2-3" "диапазон реплик"
  if ! kubectl top nodes >/dev/null 2>&1; then
    fail "в кластере нет metrics-server, HPA не получает загрузку CPU"
  else
    echo "     нагрузка: 4 клиента шлют запросы на http://inference:8080"
    k run load --restart=Never --image="$IMAGE" --command -- python -c "$IN_POD_LOAD" "$MODEL_NAME" 4 >/dev/null
    SCALED=0
    for i in $(seq 1 36); do
      sleep 5
      current="$(k get hpa inference -o jsonpath='{.status.currentReplicas}')"
      cpu="$(k get hpa inference -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}')"
      echo "     $((i * 5)) с: реплик ${current:-?}, CPU ${cpu:-нет данных} %"
      [ "$current" = "3" ] && SCALED=1 && break
    done
    [ "$SCALED" = "1" ] && ok "под нагрузкой реплик стало 3" || fail "за 180 с число реплик не выросло до 3"
    k delete pod load --wait=false >/dev/null 2>&1
    echo "     нагрузка снята"
    DOWN=0
    for i in $(seq 1 48); do
      sleep 5
      current="$(k get hpa inference -o jsonpath='{.status.currentReplicas}')"
      [ $((i % 4)) = 0 ] && echo "     $((i * 5)) с: реплик $current"
      [ "$current" = "2" ] && DOWN=1 && break
    done
    [ "$DOWN" = "1" ] && ok "после снятия нагрузки реплик снова 2" || fail "за 240 с число реплик не вернулось к 2"
  fi
fi

# ---------------------------------------------------------------------------
section "Итог"
echo "пройдено проверок: $PASSED, не пройдено: $FAILED"
[ "$FAILED" = "0" ]
