#!/usr/bin/env bash
#############################################################################
# Build (and verify) the local-mode snapshot for EvidenceQuest.
#
# Steps:
#   check     preflight: python, `local` extra, credentials, host reachability
#   inventory what the sources need (no network)         -> $LOG_DIR/inventory.json
#   trial     tiny build on $TRIAL_TASKS tasks           -> $TRIAL_DIR
#   build     full build (network, cached)               -> $OUT_DIR
#   rebuild   offline rebuild from the cache (e.g. after reviewing leak flags)
#   verify    checksums + replay every task source through the tools (no network)
#
# Needs a machine with unrestricted internet for `trial`/`build`.
# See docs/local-environment.md.
#############################################################################
set -euo pipefail

#############################################
# What to run?
#############################################

STEPS="check,inventory,trial,build,verify"

#############################################
# Paths
#############################################

REPO_DIR="/home/nicholas/Documents/EvidenceQuest"
EVAL_FILE="$REPO_DIR/data/eval.jsonl"
OUT_DIR="$REPO_DIR/local_snapshot"         # the snapshot directory
CACHE_DIR="$REPO_DIR/.cache/local_build"   # raw-response cache (keep it!)
TRIAL_DIR="$REPO_DIR/.cache/local_build_trial"
LOG_DIR="$REPO_DIR/.cache/local_build_logs"
PYTHON="$REPO_DIR/.venv/bin/python"        # venv with `.[local]`

#############################################
# Credentials
#############################################

# Contact e-mail sent in the User-Agent (arXiv, Crossref and Wikipedia ask for one).
EVIDENCEQUEST_CONTACT="kluge@uni-bonn.de"
# SerpAPI key: Google results + Google's own snippets. Leave empty to use DuckDuckGo.
SERPAPI_API_KEY=""   # none configured on this machine -> DuckDuckGo
# Also read both from the repo's .env file when still empty (same as the harness).
LOAD_DOTENV="1"

#############################################
# Corpus
#############################################

MAX_CONFOUNDERS="15"           # cap per gold source (pools: wiki ~40, crossref ~20, arxiv ~14, web ~10/query)
WEB_SEARCH="ddg"               # auto (serpapi if key, else ddg) | serpapi | ddg | none
SERPAPI_FALLBACK="250"         # number of new SerpAPI searches allowed per run when WEB_SEARCH="ddg" and DuckDuckGo returns nothing
IBGE_SOURCE="sidra"            # Where the IBGE agregados/localidades data comes from (auto | sidra)

#############################################
# Harvesting from real traces
#############################################

# Space-separated globs of tool_calls.jsonl files (quoted, expanded by the builder).
HARVEST_GLOBS="$REPO_DIR/results/closed-book/**/raw_traces/tool_calls.jsonl"
HARVEST_WEB_SEARCH="500"  # replay up to N harvested web_search queries (0 = none; costs search quota)

# Leak handling / rebuild
DROP_FLAGGED="0"   # 1 = drop confounders flagged by the answer-leak scan (use after reviewing)

# Snapshot metadata
SNAPSHOT_DATE="$(date +%F)"   # recorded in manifest.json and every run_config.json

# Trial
TRIAL_TASKS="3"

# Verification
VERIFY_TASKS="1"          # 1 = also replay every task source through the tools
VERIFY_LIMIT=""           # empty = all tasks
FAIL_ON_UNDERIVABLE="0"   # 1 = exit non-zero when a task is not fully derivable

# Misc
PAGE_USER_AGENT=""     # empty = same as the live visit_webpage tool (recommended)
EXTRA_BUILD_ARGS=""    # anything else to pass to build_local_snapshot.py

#############################################
# Helpers
#############################################

BUILDER="$REPO_DIR/tools/build_local_snapshot.py"
mkdir -p "$LOG_DIR"
RUN_ID="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="$LOG_DIR/build-$RUN_ID.log"

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG_FILE"; }
die()  { log "ERROR: $*"; exit 1; }
want() { [[ ",$STEPS," == *",$1,"* ]]; }

if [[ "$LOAD_DOTENV" == "1" && -f "$REPO_DIR/.env" ]]; then
    # Only pick up the two variables we need, and only when not already set.
    while IFS='=' read -r key value; do
        value="${value%%#*}"; value="${value%"${value##*[![:space:]]}"}"; value="${value%\"}"; value="${value#\"}"
        case "$key" in
            EVIDENCEQUEST_CONTACT) [[ -z "$EVIDENCEQUEST_CONTACT" ]] && EVIDENCEQUEST_CONTACT="$value" ;;
            SERPAPI_API_KEY)       [[ -z "$SERPAPI_API_KEY" ]] && SERPAPI_API_KEY="$value" ;;
        esac
    done < <(grep -E '^(EVIDENCEQUEST_CONTACT|SERPAPI_API_KEY)=' "$REPO_DIR/.env" || true)
fi
export SERPAPI_API_KEY EVIDENCEQUEST_CONTACT

# Arguments shared by trial / build / rebuild.
common_args() {
    local args=(--eval "$EVAL_FILE" --cache "$CACHE_DIR"
                --max-confounders "$MAX_CONFOUNDERS" --web-search "$WEB_SEARCH"
                --snapshot-date "$SNAPSHOT_DATE")
    [[ -n "$EVIDENCEQUEST_CONTACT" ]] && args+=(--contact "$EVIDENCEQUEST_CONTACT")
    [[ -n "$PAGE_USER_AGENT" ]] && args+=(--page-user-agent "$PAGE_USER_AGENT")
    args+=(--ibge-source "$IBGE_SOURCE")
    if [[ -n "$SERPAPI_API_KEY" && "$SERPAPI_FALLBACK" != "0" && "$WEB_SEARCH" == "ddg" ]]; then
        args+=(--serpapi-fallback "$SERPAPI_FALLBACK")
    fi
    if [[ -n "$HARVEST_GLOBS" ]]; then
        # Split on spaces but do NOT let bash expand the globs: the builder expands
        # them itself (recursively, so `**` works).
        local globs=()
        set -f
        # shellcheck disable=SC2206  # word-split on purpose: one glob per word
        globs=($HARVEST_GLOBS)
        set +f
        args+=(--harvest "${globs[@]}")
        [[ "$HARVEST_WEB_SEARCH" != "0" ]] && args+=(--harvest-web-search "$HARVEST_WEB_SEARCH")
    fi
    [[ "$DROP_FLAGGED" == "1" ]] && args+=(--drop-flagged)
    if [[ -n "$EXTRA_BUILD_ARGS" ]]; then
        local extra=()
        set -f
        # shellcheck disable=SC2206
        extra=($EXTRA_BUILD_ARGS)
        set +f
        args+=("${extra[@]}")
    fi
    printf '%s\0' "${args[@]}"
}

# SerpAPI searches left on the account (account.json is free); empty if unknown.
serpapi_left() {
    curl -s -m 20 --get --data-urlencode "api_key=$SERPAPI_API_KEY" https://serpapi.com/account.json 2>/dev/null \
        | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin).get("total_searches_left",""))' 2>/dev/null || true
}

# Cap the SerpAPI fallback at what the account still has (called before trial/build).
check_serpapi_budget() {
    [[ -n "$SERPAPI_API_KEY" && "$SERPAPI_FALLBACK" != "0" && "$WEB_SEARCH" == "ddg" ]] || return 0
    local left; left=$(serpapi_left)
    if [[ -z "$left" ]]; then
        log "  WARNING: could not read the SerpAPI account (wrong key or no network); fallback budget stays $SERPAPI_FALLBACK"
    elif (( left < SERPAPI_FALLBACK )); then
        log "  SerpAPI: $left searches left on the account; fallback capped at $left (was $SERPAPI_FALLBACK)"
        SERPAPI_FALLBACK="$left"
    else
        log "  SerpAPI: $left searches left on the account; fallback budget $SERPAPI_FALLBACK"
    fi
}

run_builder() {  # run_builder <out_dir> [extra args...]
    local out="$1"; shift
    local args=()
    while IFS= read -r -d '' a; do args+=("$a"); done < <(common_args)
    log "+ $PYTHON $BUILDER build --out $out ${args[*]} $*"
    set +e
    "$PYTHON" "$BUILDER" build --out "$out" "${args[@]}" "$@" 2>&1 | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    set -e
    return "$status"
}

summary() {  # summary <snapshot_dir>
    local dir="$1"
    [[ -f "$dir/manifest.json" ]] || return 0
    "$PYTHON" - "$dir" <<'PY' | tee -a "$LOG_FILE"
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); m = json.loads((d / "manifest.json").read_text())
size = sum(f["bytes"] for f in m["files"].values()) / 1e6
print(f"  snapshot date : {m['snapshot_date']}")
print(f"  snapshot sha  : {m['files']['snapshot.parquet']['sha256']}")
print(f"  size          : {size:.1f} MB")
print(f"  rows/service  : {m['rows_per_service']}")
b = m.get("build", {})
print(f"  leak flags    : {b.get('leak_flags')}  (dropped: {b.get('dropped_flagged')})")
print(f"  gold misses   : {b.get('misses')}  -> see {d / 'build_review.md'}")
if b.get("search_stats"):
    print(f"  web searches  : {b['search_stats']}")
i = m.get("ibge") or {}
if i:
    print(f"  IBGE          : agregados from {i.get('agregados_source')} (mode {i.get('source')}); "
          f"{i.get('golden_samples_skipped', 0)} golden samples skipped")
PY
}

#############################################
# Configuration echo
#############################################
log "EvidenceQuest snapshot build  (log: $LOG_FILE)"
log "  steps=$STEPS  eval=$EVAL_FILE"
log "  out=$OUT_DIR  cache=$CACHE_DIR"
log "  max_confounders=$MAX_CONFOUNDERS  web_search=$WEB_SEARCH  ibge_source=$IBGE_SOURCE"
log "  harvest=${HARVEST_GLOBS:-none}  harvest_web_search=$HARVEST_WEB_SEARCH  drop_flagged=$DROP_FLAGGED"
log "  contact=${EVIDENCEQUEST_CONTACT:-<unset>}  serpapi_key=$([[ -n "$SERPAPI_API_KEY" ]] && echo set || echo unset)  serpapi_fallback=$SERPAPI_FALLBACK"

#############################################
# Step: check
#############################################
if want check; then
    log "== check"
    [[ -f "$BUILDER" ]] || die "builder not found: $BUILDER"
    [[ -f "$EVAL_FILE" ]] || die "eval file not found: $EVAL_FILE"
    "$PYTHON" -c "import evidencequest" 2>/dev/null \
        || die "'$PYTHON' cannot import evidencequest; run: $PYTHON -m pip install -e '.[local]'"
    "$PYTHON" -c "import fastapi, uvicorn, pyarrow" 2>/dev/null \
        || die "the 'local' extra is missing. Run: pip install -e '.[local]'"
    if want build || want trial; then
        [[ -n "$EVIDENCEQUEST_CONTACT" ]] || die "EVIDENCEQUEST_CONTACT is empty (set it at the top of this script)"
        if [[ "$WEB_SEARCH" == "serpapi" && -z "$SERPAPI_API_KEY" ]]; then
            die "WEB_SEARCH=serpapi needs SERPAPI_API_KEY"
        fi
        if [[ "$WEB_SEARCH" == "ddg" || ( "$WEB_SEARCH" == "auto" && -z "$SERPAPI_API_KEY" ) ]]; then
            "$PYTHON" -c "import ddgs" 2>/dev/null || die "DuckDuckGo search needs the 'ddgs' package"
        fi
        hosts=(https://pt.wikipedia.org/w/api.php https://apisidra.ibge.gov.br/values/t/200/n1/all/v/93/p/2000
               https://api.crossref.org/works?rows=0
               "https://export.arxiv.org/api/query?id_list=1205.2469")
        [[ "$IBGE_SOURCE" != "sidra" ]] && hosts+=(https://servicodados.ibge.gov.br/api/v1/localidades/estados)
        [[ -n "$SERPAPI_API_KEY" && "$WEB_SEARCH" != "ddg" && "$WEB_SEARCH" != "none" ]] && hosts+=(https://serpapi.com/account.json)
        unreachable=0
        for url in "${hosts[@]}"; do
            # curl still prints the -w code on timeout ("000"), so override on failure
            # instead of appending, otherwise the compare below never matches.
            code=$(curl -s -o /dev/null -m 20 -w '%{http_code}' -A "EvidenceQuest-snapshot-builder (mailto:$EVIDENCEQUEST_CONTACT)" "$url" 2>/dev/null) || code=000
            if [[ "$code" == "000" && "$url" == *servicodados.ibge.gov.br* ]]; then
                # Optional: with IBGE_SOURCE=auto the builder falls back to SIDRA.
                log "  UNREACHABLE  $url  (not fatal: agregados/localidades will be derived from SIDRA;"
                log "               set IBGE_SOURCE=\"sidra\" to skip this host entirely)"
            elif [[ "$code" == "000" ]]; then
                log "  UNREACHABLE  $url"; unreachable=1
            else
                log "  HTTP $code     ${url%%\?*}"
            fi
        done
        [[ "$unreachable" == "0" ]] || die "some services are unreachable from this machine; build where they are reachable"
    fi
    log "  ok"
fi

#############################################
# Step: inventory
#############################################
if want inventory; then
    log "== inventory"
    inventory_file="$LOG_DIR/inventory.json"
    "$PYTHON" "$BUILDER" inventory --eval "$EVAL_FILE" -o "$inventory_file" 2>&1 | tee -a "$LOG_FILE"
    "$PYTHON" - "$inventory_file" <<'PY' | tee -a "$LOG_FILE"
import json, sys
r = json.load(open(sys.argv[1]))
print(f"  {r['tasks']} tasks, {r['sources']} sources, {r['distinct_requests']} distinct requests")
print(f"  per service : {r['requests_per_service']}")
for t, info in r["ibge_tables"].items():
    print(f"  IBGE table {t}: variables {info['variables']}, cited periods {info['periods']}")
PY
    log "  written to $inventory_file"
fi

#############################################
# Step: trial
#############################################
if want trial; then
    log "== trial ($TRIAL_TASKS tasks -> $TRIAL_DIR)"
    rm -rf "$TRIAL_DIR"
    check_serpapi_budget
    run_builder "$TRIAL_DIR" --limit-tasks "$TRIAL_TASKS" || die "trial build failed (see $LOG_FILE)"
    summary "$TRIAL_DIR"
fi

#############################################
# Step: build
#############################################
if want build; then
    log "== build -> $OUT_DIR (resumes from the cache if interrupted)"
    start=$SECONDS
    check_serpapi_budget
    run_builder "$OUT_DIR" || die "build failed; rerun the same command to resume from the cache"
    log "  done in $(( (SECONDS - start) / 60 )) min"
    summary "$OUT_DIR"
fi

#############################################
# Step: rebuild (offline, from the cache)
#############################################
if want rebuild; then
    log "== rebuild (offline) -> $OUT_DIR"
    run_builder "$OUT_DIR" --offline || die "offline rebuild failed (see $LOG_FILE)"
    log "  requests missing from the cache are listed in $OUT_DIR/build_review.md"
    summary "$OUT_DIR"
fi

#############################################
# Step: verify
#############################################
if want verify; then
    log "== verify $OUT_DIR"
    [[ -f "$OUT_DIR/manifest.json" ]] || die "no snapshot in $OUT_DIR (run the build step first)"
    verify_args=(verify --data "$OUT_DIR" --eval "$EVAL_FILE")
    if [[ "$VERIFY_TASKS" == "1" ]]; then
        verify_args+=(--tasks --report "$OUT_DIR/verify.json")
        [[ -n "$VERIFY_LIMIT" ]] && verify_args+=(--limit "$VERIFY_LIMIT")
    fi
    set +e
    "$PYTHON" -m evidencequest.local.cli "${verify_args[@]}" 2>&1 | tee -a "$LOG_FILE"
    status=${PIPESTATUS[0]}
    set -e
    case "$status" in
        0) log "  all checks passed" ;;
        2) log "  WARNING: some tasks are not fully derivable from the snapshot -> $OUT_DIR/verify.md"
           [[ "$FAIL_ON_UNDERIVABLE" == "1" ]] && exit 2 ;;
        *) die "snapshot files failed verification" ;;
    esac
fi

log "Finished. Review: $OUT_DIR/build_review.md  $OUT_DIR/verify.md  (log: $LOG_FILE)"
