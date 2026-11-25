#!/bin/bash -l

#############################################
# SLURM Job Configuration
#############################################
# Learn about SLURM sbatch options at:
# - https://slurm.schedmd.com/sbatch.html
#
# Learn about job submissions (Marvin|Bender) at:
# - https://wiki.hpc.uni-bonn.de/en/running_jobs
#
# Learn about Marvin|Bender dual software stacks at:
# - https://wiki.hpc.uni-bonn.de/en/dualstacks
#############################################
#SBATCH --job-name=evidencequest
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:a40:1
#SBATCH --oversubscribe

#############################################
# Working Directory Setup
#############################################

# Set this to your traces project root.
workdir="/lustre/scratch/data/polyglot"
mkdir -p "$workdir/logs"
cd "$workdir"
ulimit -c 0

out="$workdir/logs/out-evidencequest.$SLURM_JOB_ID"
err="$workdir/logs/err-evidencequest.$SLURM_JOB_ID"

#############################################
# Modules & Libraries Setup
#############################################

source $workdir/EvidenceQuest/slurm/.modules.sh > "$out" 2>&1
# python3 -m venv $workdir/.venv_evidencequest
source $workdir/.venv_evidencequest/bin/activate

# ===== Installation (only needed once) =====
# pip3 install --upgrade pip --no-cache-dir
# pip3 install uv --no-cache-dir
# git clone --depth 1 --branch main https://github.com/Polygl0t/EvidenceQuest.git
# uv pip install -e "$workdir/EvidenceQuest[vllm,local]" --no-cache   # `local` = deterministic local mode

#############################################
# Environment Setup
#############################################

# ─── Cache Directories ──────────────────────────────────────────── #
export CLEAN_CACHE="0"                                               # <-- Set to "1" to clean cache after job completion
export HF_DATASETS_CACHE="$workdir/.cache/$SLURM_JOB_ID"
export HUGGINGFACE_HUB_CACHE="$HF_DATASETS_CACHE"
export PYTHONPYCACHEPREFIX="$HF_DATASETS_CACHE/.pycache"
export TRITON_CACHE_DIR="$HF_DATASETS_CACHE/triton_cache"
export FLASHINFER_WORKSPACE_DIR="$HF_DATASETS_CACHE/flashinfer"

# ─── vLLM / FlashInfer / GDN ───────────────────────────────────── #
export VLLM_LOGGING_LEVEL=ERROR                                     # <-- Silence vLLM worker/engine INFO+WARNING logs (incl. Triton bundler spam)
export VLLM_USE_FLASHINFER_SAMPLER=0                                # <-- 0 to skip flashinfer sampler JIT entirely
export VLLM_USE_DEEP_GEMM=0                                         # <-- only needed for the FP8 model
export GDN_PREFILL_BACKEND="triton"                                 # <-- avoid FlashInfer SM90 GDN JIT on the BAF CUDA 12 toolkit

# ─── Model ─────────────────────────────────────────────────────── #
# Model type: "litellm" (remote API), "transformers" (local HF), or "vllm" (local vLLM server)
export MODEL_TYPE="vllm"                                            # <-- Change to "transformers" or "vllm" for local models
export MODEL_ID="$workdir/models/qwen3.6-35b-a3b"                   # <-- Model identifier (HF name or LiteLLM id)
# NOTE: For local models (transformers/vllm) we recommend setting MODEL_REVISION
# yourself (e.g. "main" or a commit SHA). The harness' automatic revision lookup
# (resolve_hf_revision) only resolves models published on the HuggingFace Hub,
# not locally saved checkpoints.
export API_KEY=""                                                   # <-- API key for LiteLLM models (can also set in an .env)
export API_BASE=""                                                  # <-- API base URL for LiteLLM (can also set in an .env)
export SERPAPI_API_KEY=""                                           # <-- API key for SerpAPI. Used by the RegionGoogleSearchTool (can also set in an .env)
export MAX_NEW_TOKENS=4096                                          # <-- Max tokens generated in one model call / agent step
export MODEL_MAX_LEN=""                                             # <-- Model context window in tokens (empty = inferred from the model config: vLLM max_model_len > max_position_embeddings > config.json > tokenizer; set it explicitly whenever the served window differs from the checkpoint's config.json)
export TOOL_OUTPUT_MAX_CHARS=20000                                  # <-- Max characters a tool may return before its full output is spilled to a file
export CONTEXT_TRIMMING="1"                                         # <-- "1" trims old observations so the agent's input fits the context window (window = MODEL_MAX_LEN if set, otherwise inferred from the model; input budget = window - MAX_NEW_TOKENS - 512); "0" disable
export ARTIFACT_SPILL="1"                                           # <-- "1" spills oversized tool outputs to <run>/artifacts and adds search_artifact/read_artifact/list_artifacts; "0" truncates in place
export ARTIFACT_DIR=""                                              # <-- Directory for spilled outputs (empty = <run>/artifacts)
export MEMORY_OFFLOAD="1"                                           # <-- "1" keeps evicted context recoverable in the memory file; "0" deletes it
export TEMPERATURE=0.7                                              # <-- Sampling temperature (empty = model default)
export TOP_P=0.80                                                   # <-- Nucleus sampling top-p (empty = model default)
export TOP_K=20                                                     # <-- Top-k sampling cutoff (empty = model default)
export DTYPE="bfloat16"                                             # <-- Model dtype (e.g. "bfloat16" / "float16"; empty = auto-detect)
export MODEL_REVISION="main"                                        # <-- Model revision to pin (e.g. "main" or a commit SHA); RECOMMENDED for local models
export TOKENIZER_REVISION="main"                                    # <-- Tokenizer revision to pin (vLLM only; recorded for transformers)
export SEED=""                                                      # <-- Random seed for local models (empty = model default)
export REQUIRE_PINNED="0"                                           # <-- Set to "1" to abort if installed deps differ from requirements.lock

# ─── Dataset ───────────────────────────────────────────────────── #
export DATASET_PATH="$workdir/EvidenceQuest/data/eval.jsonl"        # <-- Path to dataset or HF Hub ID
export SPLIT="test"                                                 # <-- Dataset split (e.g. "train", "test")

# ─── Agent ─────────────────────────────────────────────────────── #
export MAX_STEPS=20                                                 # <-- Max agent steps per example
export EXECUTOR_TIMEOUT=120                                         # <-- Max seconds per tool execution step
export NUM_TRIES=3                                                  # <-- Independent attempts per task (default: 3)
export TOOLS=""                                                     # <-- Comma-separated tool names (no spaces) the agent may use. Empty = full harness. Valid: python_interpreter, final_answer, web_search, visit_webpage, wikipedia_search, arxiv_search, ibge_municipios, ibge_dados, crossref_search. Note: final_answer and Python code execution (<code> blocks) are always available.
export NO_TOOLS="0"                                                 # <-- Set to "1" for closed-book (no tools at all, regardless of TOOLS)
export PREFLIGHT_CHECK="1"                                          # <-- Probe the network tools before the eval: "1" = abort the job if one is unreliable, "warn" = log and continue, "0" = skip (always skipped when NO_TOOLS=1). With TOOL_ENV=local it checks the snapshot instead (no network needed)

# ─── Tool environment ──────────────────────────────────────────── #
export TOOL_ENV="live"                                              # <-- "live" calls the real services; "local" serves every tool from the frozen snapshot (deterministic, no internet needed; needs the `local` extra)
export LOCAL_DATA="$workdir/EvidenceQuest/local_snapshot"           # <-- Snapshot directory for TOOL_ENV=local (empty = ./local_snapshot, else download the pinned snapshot from the Hub). The server is started in-process with --local-autostart: nothing else to launch on the node
export SYSTEM_PROMPT_FILE=""                                        # <-- Path to custom YAML prompt templates (empty = packaged `src/evidencequest/prompts/system_prompt.yaml`)

# ─── Thinking & Planning ───────────────────────────────────────── #
export ENABLE_THINKING="0"                                          # <-- Set to "1" to enable thinking/reasoning mode (Transformers/vLLM)
export ENABLE_PLANNING="1"                                          # <-- Set to "1" to run a planning step before agent execution

# ─── Code-block delimiters ─────────────────────────────────────── #
export CODE_BLOCK_OPENING_TAG="<code>"                              # <-- Opening tag for code blocks (e.g. "<code>", "<tool_call>", etc.)
export CODE_BLOCK_CLOSING_TAG="</code>"                             # <-- Closing tag for code blocks (e.g. "</code>", "</tool_call>", etc.)

# ─── Output ────────────────────────────────────────────────────── #
export OUTPUT_DIR="$workdir/EvidenceQuest/results"                  # <-- Base directory for saving traces and results
export CHECKPOINT_FOLDER=""                                         # <-- Path to a half-finished run's output folder to resume from (empty = fresh run)

mkdir -p "$OUTPUT_DIR"

echo "# [${SLURM_JOB_ID}] Job started at: $(date)" >> "$out"
echo "# [${SLURM_JOB_ID}] Using $SLURM_NNODES node(s)" >> "$out"
echo "# [${SLURM_JOB_ID}] Using $SLURM_NTASKS GPUs in total ($SLURM_NTASKS_PER_NODE per node)" >> "$out"
echo "# [${SLURM_JOB_ID}] Running on nodes: $(scontrol show hostnames "$SLURM_NODELIST" | tr '\n' ' ')" >> "$out"
echo "# [${SLURM_JOB_ID}] GLIBC version: $(ldd --version | head -n1)" >> "$out"
echo "# [${SLURM_JOB_ID}] Working directory: $workdir" >> "$out"
echo "# [${SLURM_JOB_ID}] Python executable: $(which python3) : $(python3 --version)" >> "$out"

#############################################
# Main Job Execution
#############################################

# Build API flags
API_KEY_FLAG=""
if [[ -n "$API_KEY" ]]; then
    API_KEY_FLAG="--api-key $API_KEY"
fi

API_BASE_FLAG=""
if [[ -n "$API_BASE" ]]; then
    API_BASE_FLAG="--api-base $API_BASE"
fi

# Build optional flags
SYSTEM_PROMPT_FLAG=""
if [[ -n "$SYSTEM_PROMPT_FILE" ]]; then
    SYSTEM_PROMPT_FLAG="--system-prompt-file $SYSTEM_PROMPT_FILE"
fi

SPLIT_FLAG=""
if [[ -n "$SPLIT" ]]; then
    SPLIT_FLAG="--split $SPLIT"
fi

ENABLE_THINKING_FLAG=""
if [ "$ENABLE_THINKING" = "1" ]; then
    ENABLE_THINKING_FLAG="--enable-thinking"
fi

ENABLE_PLANNING_FLAG=""
if [ "$ENABLE_PLANNING" = "1" ]; then
    ENABLE_PLANNING_FLAG="--enable-planning"
fi

CHECKPOINT_FOLDER_FLAG=""
if [[ -n "$CHECKPOINT_FOLDER" ]]; then
    CHECKPOINT_FOLDER_FLAG="--checkpoint-folder $CHECKPOINT_FOLDER"
fi

# Build code-block delimiter flags (only passed when explicitly set)
CODE_BLOCK_OPENING_TAG_FLAG=""
if [[ -n "$CODE_BLOCK_OPENING_TAG" ]]; then
    CODE_BLOCK_OPENING_TAG_FLAG="--code-block-opening-tag $CODE_BLOCK_OPENING_TAG"
fi

CODE_BLOCK_CLOSING_TAG_FLAG=""
if [[ -n "$CODE_BLOCK_CLOSING_TAG" ]]; then
    CODE_BLOCK_CLOSING_TAG_FLAG="--code-block-closing-tag $CODE_BLOCK_CLOSING_TAG"
fi

# Build sampling flags (only passed when explicitly set)
TEMPERATURE_FLAG=""
if [[ -n "$TEMPERATURE" ]]; then
    TEMPERATURE_FLAG="--temperature $TEMPERATURE"
fi

TOP_P_FLAG=""
if [[ -n "$TOP_P" ]]; then
    TOP_P_FLAG="--top-p $TOP_P"
fi

TOP_K_FLAG=""
if [[ -n "$TOP_K" ]]; then
    TOP_K_FLAG="--top-k $TOP_K"
fi

DTYPE_FLAG=""
if [[ -n "$DTYPE" ]]; then
    DTYPE_FLAG="--dtype $DTYPE"
fi

MODEL_MAX_LEN_FLAG=""
if [[ -n "$MODEL_MAX_LEN" ]]; then
    MODEL_MAX_LEN_FLAG="--model-max-len $MODEL_MAX_LEN"
fi

NO_CONTEXT_TRIMMING_FLAG=""
if [ "$CONTEXT_TRIMMING" = "0" ]; then
    NO_CONTEXT_TRIMMING_FLAG="--no-context-trimming"
fi

TOOL_OUTPUT_MAX_CHARS_FLAG=""
if [[ -n "$TOOL_OUTPUT_MAX_CHARS" ]]; then
    TOOL_OUTPUT_MAX_CHARS_FLAG="--tool-output-max-chars $TOOL_OUTPUT_MAX_CHARS"
fi

ARTIFACT_SPILL_FLAG=""
if [ "$ARTIFACT_SPILL" = "0" ]; then
    ARTIFACT_SPILL_FLAG="--no-artifact-spill"
fi

ARTIFACT_DIR_FLAG=""
if [[ -n "$ARTIFACT_DIR" ]]; then
    ARTIFACT_DIR_FLAG="--artifact-dir $ARTIFACT_DIR"
fi

MEMORY_OFFLOAD_FLAG=""
if [ "$MEMORY_OFFLOAD" = "0" ]; then
    MEMORY_OFFLOAD_FLAG="--no-memory-offload"
fi

MODEL_REVISION_FLAG=""
if [[ -n "$MODEL_REVISION" ]]; then
    MODEL_REVISION_FLAG="--model-revision $MODEL_REVISION"
fi

TOKENIZER_REVISION_FLAG=""
if [[ -n "$TOKENIZER_REVISION" ]]; then
    TOKENIZER_REVISION_FLAG="--tokenizer-revision $TOKENIZER_REVISION"
fi

SEED_FLAG=""
if [[ -n "$SEED" ]]; then
    SEED_FLAG="--seed $SEED"
fi

REQUIRE_PINNED_FLAG=""
if [ "$REQUIRE_PINNED" = "1" ]; then
    REQUIRE_PINNED_FLAG="--require-pinned"
fi

NUM_TRIES_FLAG=""
if [[ -n "$NUM_TRIES" ]]; then
    NUM_TRIES_FLAG="--num-tries $NUM_TRIES"
fi

TOOLS_FLAG=""
if [[ -n "$TOOLS" && "$NO_TOOLS" != "1" ]]; then
    TOOLS_FLAG="--tools $TOOLS"
fi

NO_TOOLS_FLAG=""
if [ "$NO_TOOLS" = "1" ]; then
    NO_TOOLS_FLAG="--no-tools"
fi

# Local mode: the snapshot server runs in a background thread of the harness itself.
TOOL_ENV_FLAGS=""
if [ "$TOOL_ENV" = "local" ]; then
    TOOL_ENV_FLAGS="--env local --local-autostart"
    if [[ -n "$LOCAL_DATA" ]]; then
        TOOL_ENV_FLAGS="$TOOL_ENV_FLAGS --local-data $LOCAL_DATA"
    fi
fi

#############################################
# Preflight: are the network tools reachable from this node?
#############################################
# Runs before the model is loaded so a dead API (e.g. IBGE) fails the job in
# seconds instead of after hours of max_steps traces.
if [[ "$PREFLIGHT_CHECK" != "0" && "$NO_TOOLS" != "1" && "$TOOL_ENV" = "local" ]]; then
    # Local mode needs no network: check the snapshot's checksums and schema instead.
    echo "# [${SLURM_JOB_ID}] Preflight snapshot check ($LOCAL_DATA)" >> "$out"
    if ! evidencequest-local verify --data "$LOCAL_DATA" >> "$out" 2>>"$err"; then
        echo "# [${SLURM_JOB_ID}] Snapshot check failed; aborting." >> "$out"
        exit 1
    fi
elif [[ "$PREFLIGHT_CHECK" != "0" && "$NO_TOOLS" != "1" ]]; then
    PREFLIGHT_TOOLS=""
    if [[ -n "$TOOLS" ]]; then
        PREFLIGHT_TOOLS=$(echo "$TOOLS" | tr ',' '\n' \
            | grep -E '^(web_search|visit_webpage|wikipedia_search|arxiv_search|ibge_municipios|ibge_dados|crossref_search)$' \
            | tr '\n' ' ' || true)
    fi
    # TOOLS set but with no network tool in it: nothing to probe.
    if [[ -z "$TOOLS" || -n "$PREFLIGHT_TOOLS" ]]; then
        echo "# [${SLURM_JOB_ID}] Preflight connectivity check (PREFLIGHT_CHECK=$PREFLIGHT_CHECK)" >> "$out"
        PREFLIGHT_TOOLS_FLAG=""
        [[ -n "$PREFLIGHT_TOOLS" ]] && PREFLIGHT_TOOLS_FLAG="--tools $PREFLIGHT_TOOLS"
        if ! python3 "$workdir/EvidenceQuest/tools/check_connectivity.py" \
            $PREFLIGHT_TOOLS_FLAG >> "$out" 2>>"$err"; then
            if [ "$PREFLIGHT_CHECK" = "warn" ]; then
                echo "# [${SLURM_JOB_ID}] Preflight failed; continuing because PREFLIGHT_CHECK=warn" >> "$out"
            else
                echo "# [${SLURM_JOB_ID}] Preflight failed; aborting. Set PREFLIGHT_CHECK=warn or 0 to run anyway." >> "$out"
                exit 1
            fi
        fi
    fi
fi

python3 -m evidencequest.run_eval \
    --model-type "$MODEL_TYPE" \
    --model-id "$MODEL_ID" \
    --max-new-tokens $MAX_NEW_TOKENS \
    --dataset "$DATASET_PATH" \
    --max-steps $MAX_STEPS \
    --executor-timeout $EXECUTOR_TIMEOUT \
    --output-dir "$OUTPUT_DIR" \
    $NUM_TRIES_FLAG \
    $TOOLS_FLAG \
    $NO_TOOLS_FLAG \
    $TOOL_ENV_FLAGS \
    $TEMPERATURE_FLAG \
    $TOP_P_FLAG \
    $TOP_K_FLAG \
    $DTYPE_FLAG \
    $MODEL_MAX_LEN_FLAG \
    $NO_CONTEXT_TRIMMING_FLAG \
    $TOOL_OUTPUT_MAX_CHARS_FLAG \
    $ARTIFACT_SPILL_FLAG \
    $ARTIFACT_DIR_FLAG \
    $MEMORY_OFFLOAD_FLAG \
    $API_KEY_FLAG \
    $API_BASE_FLAG \
    $SYSTEM_PROMPT_FLAG \
    $SPLIT_FLAG \
    $ENABLE_THINKING_FLAG \
    $ENABLE_PLANNING_FLAG \
    $CHECKPOINT_FOLDER_FLAG \
    $CODE_BLOCK_OPENING_TAG_FLAG \
    $CODE_BLOCK_CLOSING_TAG_FLAG \
    $MODEL_REVISION_FLAG \
    $TOKENIZER_REVISION_FLAG \
    $SEED_FLAG \
    $REQUIRE_PINNED_FLAG \
    1>>"$out" 2>>"$err"

#############################################
# Cleanup
#############################################
# Clean HF_DATASETS_CACHE folder if requested
if [ "$CLEAN_CACHE" = "1" ]; then
    echo "# [${SLURM_JOB_ID}] Cleaning HF_DATASETS_CACHE" >> "$out"
    if [ -d "$HF_DATASETS_CACHE" ]; then
        find "$HF_DATASETS_CACHE" -mindepth 1 -delete 2>/dev/null || true
    fi
else
    echo "# [${SLURM_JOB_ID}] Skipping cache cleanup (CLEAN_CACHE=$CLEAN_CACHE)" >> "$out"
fi

echo "# [${SLURM_JOB_ID}] Job finished at: $(date)" >> "$out"
