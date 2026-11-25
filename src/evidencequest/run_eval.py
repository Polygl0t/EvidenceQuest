"""
Evaluate models on EvidenceQuest using smolagents' CodeAgent Harness.

Run it as a module (or via the installed `evidencequest` console script):

Usage examples:
    # Remote model (LiteLLM)
    python -m evidencequest.run_eval \\
        --model-type litellm \\
        --model-id deepseek/deepseek-flash \\
        --output-dir results/

    # Local model (Transformers)
    python -m evidencequest.run_eval \\
        --model-type transformers \\
        --model-id Qwen/Qwen3-0.6B \\
        --dataset data/eval.jsonl \\
        --output-dir results/

    # Local model (vLLM)
    python -m evidencequest.run_eval \\
        --model-type vllm \\
        --model-id Qwen/Qwen3-8B \\
        --dataset data/eval.jsonl \\
        --output-dir results/

    # Tool ablation (search-only agent)
    python -m evidencequest.run_eval \\
        --model-type litellm \\
        --model-id deepseek/deepseek-flash \\
        --tools web_search,wikipedia_search,visit_webpage \\
        --output-dir results/

    # Closed-book probe (no tools)
    python -m evidencequest.run_eval \\
        --model-type litellm \\
        --model-id deepseek/deepseek-flash \\
        --no-tools \\
        --output-dir results/
"""

import argparse
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .artifacts import ArtifactStore
from .memory import (
    DEFAULT_DIGEST_CHARS,
    DEFAULT_INDEX_MAX_CHARS,
    DEFAULT_MEMORY_FILE_NAME,
    MemoryOffloader,
)
from .utils import (
    TRACE_STATUS_FAIL,
    TRACE_STATUS_SUCCESS,
    OutputManager,
    TraceRecord,
    append_metadata_entry,
    append_tool_calls,
    build_default_tools,
    build_model,
    build_run_manifest,
    check_dependency_pins,
    compute_results,
    execute_single_trace,
    hash_rows,
    install_context_trimmer,
    load_dataset,
    load_processed_attempts,
    load_run_manifest,
    load_system_prompt,
    log_search_tool,
    logger,
    manifest_sha256,
    prompt_fingerprint,
    reproducibility_override,
    resolve_context_window,
    save_results_json,
    save_run_config,
    save_run_manifest,
    serialize_tools,
    validate_checkpoint,
)

# Marker strings identifying an unrecoverable inference-engine crash (e.g. a
# dead vLLM EngineCore). Once this happens every subsequent trace will fail
# instantly too, so we abort the whole run instead of burning through the
# remaining rows.
FATAL_ERROR_MARKERS = (
    "EngineDeadError",
    "EngineCore encountered an issue",
)

# Secondary, error-message-agnostic guardrail: a dead/unresponsive engine
# typically makes every subsequent trace fail near-instantly (no real
# generation happens), e.g. duration_seconds ~ 0.01s, regardless of the exact
# error text (which can change between vLLM/smolagents versions). If we see
# this many consecutive failures that each complete faster than the
# threshold below, treat it as a systemic failure and abort.
FAST_FAIL_DURATION_THRESHOLD_SECONDS = 1.0
MAX_CONSECUTIVE_FAST_FAILURES = 5


def main(args) -> None:
    # Ensure only our own logger.info() messages are visible on stdout.
    # Silence noisy third-party loggers.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    # Robust catch-all: third-party libraries (e.g. the search/Wikipedia
    # HTTP clients that emit "response: <url> <status>") propagate their
    # records up to the root handler.  Rather than chase every individual
    # logger name, drop anything below WARNING that does not originate from
    # our own logger so that chatter never reaches the console.
    class _OwnLoggerOrWarning(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return record.name.startswith(logger.name) or record.levelno >= logging.WARNING

    for _handler in logging.getLogger().handlers:
        _handler.addFilter(_OwnLoggerOrWarning())

    for _name in (
        "LiteLLM",
        "httpx",
        "urllib3",
        "wikipedia",
        "wikipediaapi",
        "datasets",
        "huggingface_hub",
        "requests",
        "vllm",
        "torch",
        "torch._inductor",
        "torch._inductor.triton_bundler",
        "h2",
        "primp",
        "hickory_net",
        "hickory_resolver",
        "cookie_store",
    ):
        logging.getLogger(_name).setLevel(logging.ERROR)
    # smolagents internals log per-step code-execution errors and model-
    # generation failures at ERROR level; these are already captured in
    # the trace record, so silence them entirely.
    for _name in (
        "smolagents",
        "smolagents.local_python_executor",
        "smolagents.models",
        "smolagents.agents",
        "smolagents.memory",
        "smolagents.tools",
        "smolagents.monitoring",
    ):
        logging.getLogger(_name).setLevel(logging.CRITICAL)

    # Load the environment variables from .env file (if present).
    # override=True so that values from .env take precedence.
    load_dotenv(override=True)

    # Record when the user opts out of reproducibility guarantees, so it is
    # visible in the run log even if no checkpoint problem ever triggers the
    # warning in the resume block below.
    if reproducibility_override():
        logger.warning(
            "⚠️  NO_REPRODUCIBILITY_GUARANTEES is set: reproducibility guarantees are "
            "disabled (checkpoint validation and pin checks may be bypassed)."
        )

    # Pin check (opt-in): abort early when installed packages drift from the
    # repository's requirements.lock, so silent backend changes can't slip in.
    if args.require_pinned:
        pin_problems = check_dependency_pins()
        if pin_problems:
            logger.error("❌ Installed dependencies differ from requirements.lock:")
            for problem in pin_problems:
                logger.error("   %s", problem)
            sys.exit(1)
        logger.info("🔒 Installed dependency versions match requirements.lock.")

    # Basic validation
    executor_timeout = args.executor_timeout if args.executor_timeout > 0 else None
    if args.num_tries < 1:
        logger.error("❌ --num-tries must be a positive integer (got %d).", args.num_tries)
        sys.exit(1)

    # Tool environment: live services (default) or the local snapshot server.  Set up
    # before the (possibly slow) model load, so a missing snapshot fails fast.
    environment = setup_tool_environment(args)

    # Load dataset
    logger.info("📂 Loading dataset: %s", args.dataset)
    rows = load_dataset(
        path=args.dataset,
        split=args.split,
    )
    logger.info("   %d example(s) loaded.", len(rows))

    # Optional sample limit. For quick testing/debugging only.
    if args.max_samples is not None:
        if args.max_samples <= 0:
            logger.warning(
                "⚠️  --max-samples=%d is not a positive value; ignoring it "
                "and using all %d example(s).",
                args.max_samples,
                len(rows),
            )
        elif args.max_samples < len(rows):
            logger.warning(
                "⚠️  --max-samples=%d: limiting run to the first %d of %d "
                "example(s). This is for quick testing/debugging ONLY. Do "
                "NOT use it for real evaluations.",
                args.max_samples,
                args.max_samples,
                len(rows),
            )
            rows = rows[: args.max_samples]

    # Remember each sample's position in the full (pre-checkpoint) list so that
    # progress counters stay global ("51/175") when resuming from a checkpoint
    # instead of restarting at "1/125".
    global_total = len(rows)
    original_index_by_id = {str(row["id"]): i + 1 for i, row in enumerate(rows)}

    # Build model
    logger.info(
        "🤖 Building model: %s / %s",
        args.model_type,
        os.getenv("MODEL_ID") if not args.model_id else args.model_id,
    )
    model = build_model(
        model_type=args.model_type,
        model_id=args.model_id,
        api_key=args.api_key,
        api_base=args.api_base,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        dtype=args.dtype,
        apply_chat_template_kwargs={"enable_thinking": args.enable_thinking},
        model_max_len=args.model_max_len,
        revision=args.model_revision,
        tokenizer_revision=args.tokenizer_revision,
        seed=args.seed,
    )

    # Record the model used (id/path) and the model-related arguments so the
    # final results.json can report them.
    resolved_model_id = getattr(model, "model_id", None) or args.model_id or os.getenv("MODEL_ID")
    model_info = {
        "model_type": args.model_type,
        "model_id": resolved_model_id,
        "api_base": args.api_base or os.getenv("API_BASE"),
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "model_max_len": args.model_max_len,
        "enable_thinking": args.enable_thinking,
        "model_revision": args.model_revision,
        "tokenizer_revision": args.tokenizer_revision,
        "seed": args.seed,
    }

    # Resolve the model's context window (`--model-max-len` wins; otherwise the
    # model configuration decides, with the tokenizer as a last resort).  The
    # trimmer itself is installed further down,
    # once the artifact/memory store exists, because evicted context is handed
    # to it (and written to the run's memory file) instead of being deleted.
    context_window = resolve_context_window(
        args.model_type, resolved_model_id, args.model_max_len, model=model
    )
    model_info["context_window"] = context_window
    model_info["context_trimming"] = args.context_trimming

    # Load system prompt
    prompt_templates = load_system_prompt(args.system_prompt_file)

    logger.info("🔁 Attempts per task: %d", args.num_tries)

    # Prepare output directory.  If a checkpoint folder is provided, resume
    # writing into that folder so the run can be continued in-place.
    # Otherwise create a fresh model + date-stamped subfolder inside
    # --output-dir so that separate runs/models do not overwrite each
    # other's traces.
    checkpoint_dir = Path(args.checkpoint_folder) if args.checkpoint_folder else None
    if checkpoint_dir is not None:
        if not checkpoint_dir.is_dir():
            logger.error("❌ Checkpoint folder does not exist: %s", checkpoint_dir.resolve())
            sys.exit(1)
        output_dir = checkpoint_dir
    else:
        model_id_for_dir = args.model_id or os.getenv("MODEL_ID") or "model"
        model_name = model_id_for_dir.rstrip("/").split("/")[-1]
        model_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
        run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = Path(args.output_dir) / f"{model_name}-{run_stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("📂 Output directory: %s", output_dir.resolve())

    # Artifacts: oversized tool outputs are spilled here so the agent can
    # search/read them later (the sandboxed interpreter forbids file access).
    artifact_root = Path(args.artifact_dir) if args.artifact_dir else output_dir / "artifacts"
    artifact_store = ArtifactStore(artifact_root) if args.artifact_spill else None
    if artifact_store is not None:
        logger.info("🗂️  Artifacts directory: %s", artifact_root.resolve())

    # Off-loaded memory: when trimming has to evict a message, it is written to
    # a file in the current attempt's scope and replaced by a digest plus a
    # pointer, so a fact needed later still exists (multi-hop tasks).
    memory_offloader = None
    if args.memory_offload and artifact_store is not None:
        memory_offloader = MemoryOffloader(
            artifact_store,
            enabled=True,
            file_name=args.memory_file_name,
            digest_chars=args.memory_digest_chars,
            index_max_chars=args.memory_index_max_chars,
        )

    # Wrap the model so an oversized conversation is trimmed to fit the window;
    # evicted messages go to the memory file rather than being lost.
    if args.context_trimming:
        budget = install_context_trimmer(
            model, context_window, args.max_new_tokens, offloader=memory_offloader
        )
        if budget:
            logger.info(
                "🧹 Context trimming: input budget ≈ %d tokens (window %d, max_new_tokens %d).",
                budget,
                context_window,
                args.max_new_tokens,
            )
            if memory_offloader is not None:
                logger.info(
                    "🧠 Memory off-loading on: evicted context → %s "
                    "(digest %d chars, index ≤ %d chars).",
                    args.memory_file_name,
                    args.memory_digest_chars,
                    args.memory_index_max_chars,
                )

    # Tool ablations: allow restricting the agent to a subset of tools
    # (e.g. --tools web_search,wikipedia_search) or removing all of them
    # (--no-tools, closed-book).  When neither option is given, the full tool
    # set is used.  An empty --tools value is still accepted as closed-book so
    # that existing scripts keep working.
    allowed_tools = None
    if args.no_tools:
        allowed_tools = []
    elif args.tools is not None:
        if args.tools.strip().lower() in ("", "none"):
            allowed_tools = []
        else:
            allowed_tools = [name.strip() for name in args.tools.split(",") if name.strip()]

    # Build the agent tool set once and persist the run configuration (model
    # + tools) so the final results.json can report both.  The same tool list
    # is passed to every trace, so it always matches what actually ran.
    tools = build_default_tools(
        timeout_seconds=executor_timeout,
        allowed_tools=allowed_tools,
        artifact_store=artifact_store,
        output_cap_chars=args.tool_output_max_chars,
        artifact_spill=args.artifact_spill,
        env=args.env,
        local_url=environment.get("local_url"),
    )

    # Build the immutable run manifest (git, dataset/prompt hashes, deps,
    # hardware, ...) and the comparable run signature used for resume
    # validation.  The manifest is written once for fresh runs and reused
    # verbatim when resuming from a checkpoint.
    cli_flags = {k: v for k, v in vars(args).items() if k != "api_key"}
    prompt_fp = prompt_fingerprint(args.system_prompt_file)
    run_signature = {
        "model_type": args.model_type,
        "model_id": resolved_model_id,
        "api_base": args.api_base or os.getenv("API_BASE"),
        "dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "model_max_len": args.model_max_len,
        "context_window": context_window,
        "context_trimming": args.context_trimming,
        "tool_output_max_chars": args.tool_output_max_chars,
        "artifact_spill": args.artifact_spill,
        "artifact_dir": Path(args.artifact_dir).name if args.artifact_dir else "artifacts",
        "memory_offload": bool(memory_offloader is not None),
        "memory_file_name": args.memory_file_name,
        "memory_digest_chars": args.memory_digest_chars,
        "memory_index_max_chars": args.memory_index_max_chars,
        "enable_thinking": args.enable_thinking,
        "model_revision": args.model_revision,
        "tokenizer_revision": args.tokenizer_revision,
        "seed": args.seed,
        "dataset": args.dataset,
        "split": args.split,
        "dataset_hash": hash_rows(rows),
        "prompt_file": prompt_fp["file"],
        "prompt_hash": prompt_fp["sha256"],
        "num_tries": args.num_tries,
        "max_steps": args.max_steps,
        "executor_timeout": executor_timeout,
        "tools": serialize_tools(tools),
        "enable_planning": args.enable_planning,
        "code_block_opening_tag": args.code_block_opening_tag,
        "code_block_closing_tag": args.code_block_closing_tag,
    }
    if args.env == "local":
        # Only the snapshot identity enters the signature, never the URL: an autostarted
        # server gets a new port on every run, and a resumed run must still match.
        run_signature["env"] = "local"
        run_signature["local_snapshot_sha256"] = environment.get("snapshot_sha256")
        run_signature["local_snapshot_date"] = environment.get("snapshot_date")

    manifest_sha = None
    if checkpoint_dir is not None:
        existing_manifest = load_run_manifest(output_dir)
        if existing_manifest is not None:
            manifest_sha = manifest_sha256(existing_manifest)
        else:
            logger.warning("⚠️  Checkpoint predates run manifests; manifest SHA-256 unavailable.")
    else:
        manifest = build_run_manifest(
            cli_flags=cli_flags,
            model_id=resolved_model_id,
            model_type=args.model_type,
            revision=args.model_revision,
            tokenizer_revision=args.tokenizer_revision,
            dtype=args.dtype,
            rows=rows,
            dataset_source=args.dataset,
            split=args.split,
            prompt_file=prompt_fp["file"],
            prompt_hash=prompt_fp["sha256"],
            max_steps=args.max_steps,
            num_tries=args.num_tries,
            executor_timeout=executor_timeout,
            seed=args.seed,
            run_signature=run_signature,
            environment=environment,
        )
        save_run_manifest(output_dir, manifest)
        manifest_sha = manifest_sha256(manifest)

    save_run_config(
        output_dir,
        tools,
        model_info,
        run=run_signature,
        manifest_sha256=manifest_sha,
        environment=environment,
    )

    # Report the effective tool set.  `final_answer` and the built-in Python
    # executor (<code> blocks) are always available to the CodeAgent, even
    # when the harness tool list is empty (--no-tools).
    ablatable_tool_names = [t.name for t in tools if t.name != "final_answer"]
    logger.info(
        "🧰 Tools: %s",
        ", ".join(ablatable_tool_names) if ablatable_tool_names else "none (closed-book)",
    )
    logger.info("   Always available: final_answer, Python code execution (<code> blocks).")

    # Resume: skip attempts already present in metadata.jsonl.  Only possible
    # when a checkpoint folder was provided; otherwise this is a fresh run.
    if checkpoint_dir is not None:
        problems = validate_checkpoint(output_dir, run_signature)
        if problems:
            if reproducibility_override():
                logger.warning(
                    "⚠️  NO_REPRODUCIBILITY_GUARANTEES set: ignoring checkpoint validation problems."
                )
                for problem in problems:
                    logger.warning("   - %s", problem)
            else:
                logger.error("❌ Checkpoint validation failed. Refusing to resume:")
                for problem in problems:
                    logger.error("   - %s", problem)
                logger.error(
                    "   Set NO_REPRODUCIBILITY_GUARANTEES=true to resume anyway "
                    "(results may not be reproducible)."
                )
                sys.exit(1)

        processed_attempts = load_processed_attempts(output_dir)
        if processed_attempts:
            before = len(rows)
            rows = [
                r
                for r in rows
                if any(
                    attempt not in processed_attempts.get(str(r["id"]), set())
                    for attempt in range(1, args.num_tries + 1)
                )
            ]
            skipped = before - len(rows)
            done_attempts = sum(len(attempts) for attempts in processed_attempts.values())
            logger.info(
                "📋 Checkpoint: %d attempt(s) already recorded across %d task(s). "
                "Skipping %d fully-processed task(s).  %d remaining.",
                done_attempts,
                len(processed_attempts),
                skipped,
                len(rows),
            )
        else:
            logger.info("📋 Checkpoint: no previous traces found. Starting fresh.")
    else:
        processed_attempts = {}
        logger.info("📋 No checkpoint folder provided. Starting a fresh run.")

    if not rows:
        logger.info("🏁 All traces already processed. Nothing to do.")
        # Still (re)compute results so a resumed checkpoint always ends with an
        # up-to-date results.json, even if the previous run was interrupted after
        # the last trace but before results were written.
        results = compute_results(
            output_dir,
            num_tries=args.num_tries,
        )
        if results:
            results_path = save_results_json(results, output_dir)
            logger.info("📊 Results saved to: %s", results_path)
            logger.info(
                "   Answer accuracy: %.2f%% ± %.2f%% (std error)",
                results.get("answer_accuracy", 0) * 100,
                results.get("answer_accuracy_std_error", 0) * 100,
            )
            logger.info(
                "   Pass@%d: %.2f%% ± %.2f%% (std error)",
                results.get("pass_at_k_attempts", 0),
                results.get("pass_at_k", 0) * 100,
                results.get("pass_at_k_std_error", 0) * 100,
            )
            logger.info(
                "   Ran out of steps (no answer within --max-steps): %.2f%% "
                "(%d/%d attempts, counted as failures)",
                results.get("max_steps_rate", 0) * 100,
                results.get("max_steps_attempts", 0),
                results.get("total_examples", 0),
            )
        return

    # Create the consolidated output manager
    output_mgr = OutputManager(output_dir)

    # Log the search backend once before the harness starts.
    log_search_tool(args.env)

    # Execute traces
    success_count = 0
    fail_count = 0
    consecutive_fast_failures = 0
    total = global_total

    logger.info("─" * 72)

    for row in rows:
        trace_id = str(row["id"])
        idx = original_index_by_id[trace_id]
        prompt_snippet = str(row["prompt"])[:100].replace("\n", " ")
        done_attempts = processed_attempts.get(trace_id, set())

        for attempt in range(1, args.num_tries + 1):
            if attempt in done_attempts:
                continue

            # Scope artifacts to this attempt so spilled files never mix tasks.
            if artifact_store is not None:
                artifact_store.set_scope(f"{trace_id}-a{attempt}")
            # Memory off-loading is per attempt too: block ids restart at 1.
            if memory_offloader is not None:
                memory_offloader.reset()

            try:
                trace = execute_single_trace(
                    row=row,
                    model=model,
                    prompt_templates=prompt_templates,
                    max_steps=args.max_steps,
                    executor_timeout=executor_timeout,
                    attempt=attempt,
                    tools=tools,
                    enable_planning=args.enable_planning,
                    code_block_opening_tag=args.code_block_opening_tag,
                    code_block_closing_tag=args.code_block_closing_tag,
                    manifest_sha256=manifest_sha,
                )
            except Exception as e:
                # Create a minimal failure trace
                prompt = str(row["prompt"])
                trace = TraceRecord(
                    id=trace_id,
                    prompt=prompt,
                    attempt=attempt,
                    ground_truth=str(row.get("ground_truth"))
                    if row.get("ground_truth") is not None
                    else None,
                    status=TRACE_STATUS_FAIL,
                    error=f"{type(e).__name__}: {e}",
                )

            # Record how much context was off-loaded for this attempt, and how
            # often the agent actually read content back from an artifact (the
            # store counts successful retrievals; it is reset by set_scope()).
            if memory_offloader is not None:
                trace.metadata["memory"] = {
                    **memory_offloader.snapshot(),
                    "recalls": artifact_store.recalls if artifact_store is not None else 0,
                }

            # Save raw trace (always).
            output_mgr.save_raw_trace(trace)

            # Append to metadata
            append_metadata_entry(trace, output_dir)

            # Snapshot full tool calls/responses for post-run inspection.
            append_tool_calls(trace, output_dir)

            # Single-line status
            if trace.status == TRACE_STATUS_SUCCESS:
                success_count += 1
                consecutive_fast_failures = 0
                logger.info(
                    "[%d/%d][%d/%d] %s | ✅ %d steps %.1fs | %s ...",
                    idx,
                    total,
                    attempt,
                    args.num_tries,
                    trace_id[:12],
                    trace.num_steps,
                    trace.duration_seconds,
                    prompt_snippet,
                )
            else:
                fail_count += 1
                # Collapse multi-line errors into a single line for clean display.
                raw_err = trace.error or ""
                # Take the first meaningful line; collapse whitespace; truncate.
                err_first_line = raw_err.split("\n")[0].strip()
                # Collapse runs of whitespace and limit length
                err_clean = " ".join(err_first_line.split())[:120]
                logger.warning(
                    "[%d/%d][%d/%d] %s | ❌ %d steps %.1fs | %s ... | Error: %s",
                    idx,
                    total,
                    attempt,
                    args.num_tries,
                    trace_id[:12],
                    trace.num_steps,
                    trace.duration_seconds,
                    prompt_snippet,
                    err_clean,
                )

                fatal_marker = (
                    next((m for m in FATAL_ERROR_MARKERS if m in trace.error), None)
                    if trace.error
                    else None
                )
                if fatal_marker:
                    logger.error(
                        "💀 Fatal inference-engine error detected (%s). Aborting run at "
                        "[%d/%d][%d/%d] %s. The engine is dead and every remaining trace "
                        "would fail too; fix/restart the engine and resume this run later.",
                        fatal_marker,
                        idx,
                        total,
                        attempt,
                        args.num_tries,
                        trace_id[:12],
                    )
                    # os._exit() to kill stuck ThreadPoolExecutor worker
                    # threads (leaked by hung search-tool network calls). These would
                    # otherwise be joined forever during normal interpreter exit.
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(1)

                # Duration-agnostic fallback: catches the same systemic breakdown
                # even when the error text doesn't match any known marker (e.g. a
                # new/unseen exception class wrapping the engine crash).
                if trace.duration_seconds < FAST_FAIL_DURATION_THRESHOLD_SECONDS:
                    consecutive_fast_failures += 1
                else:
                    consecutive_fast_failures = 0

                if consecutive_fast_failures >= MAX_CONSECUTIVE_FAST_FAILURES:
                    logger.error(
                        "💀 %d consecutive near-instant failures (<%.1fs each) detected "
                        "ending at [%d/%d][%d/%d] %s. This looks like a dead/unresponsive "
                        "inference engine rather than genuine task failures. Aborting "
                        "run; fix/restart the engine and resume this run later.",
                        consecutive_fast_failures,
                        FAST_FAIL_DURATION_THRESHOLD_SECONDS,
                        idx,
                        total,
                        attempt,
                        args.num_tries,
                        trace_id[:12],
                    )
                    # See note above: os._exit() to skip the at-exit thread-join.
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(1)

    # Compute and save evaluation results.  compute_results() reads
    # metadata.jsonl, which contains every trace processed across all
    # checkpoints/resubmissions of this run, so the summary below always
    # reflects the full run rather than just the traces handled now.
    logger.info("\n📊 Computing evaluation results...")
    results = compute_results(
        output_dir,
        num_tries=args.num_tries,
    )

    # Summary report
    total_processed = results.get("total_examples", len(rows))
    total_success = results.get("total_success", success_count)
    total_fail = results.get("total_fail", fail_count)

    logger.info("\n%s", "=" * 60)
    logger.info("🏁 Done. %d trace(s) processed.", total_processed)
    logger.info("   ✅ Success: %d", total_success)
    logger.info("   ❌ Failed:  %d", total_fail)
    logger.info("   📂 Output:  %s", output_dir.resolve())
    logger.info("      - raw_traces/    : full trace JSON arrays")
    logger.info("      - metadata.jsonl : summary of all traces")

    if results:
        results_path = save_results_json(results, output_dir)
        logger.info("   📊 Results saved to: %s", results_path)
        logger.info(
            "   Answer accuracy (primary metric): %.2f%% ± %.2f%% "
            "(std error, %d task(s) × %d try/task)",
            results.get("answer_accuracy", 0) * 100,
            results.get("answer_accuracy_std_error", 0) * 100,
            results.get("num_tasks", 0),
            results.get("num_tries", args.num_tries),
        )
        logger.info(
            "   Pass@%d (secondary metric; solved in ≥1 attempt): %.2f%% ± %.2f%%",
            results.get("pass_at_k_attempts", 0),
            results.get("pass_at_k", 0) * 100,
            results.get("pass_at_k_std_error", 0) * 100,
        )
        logger.info(
            "   Ran out of steps (no answer within --max-steps): %.2f%% "
            "(%d/%d attempts, counted as failures)",
            results.get("max_steps_rate", 0) * 100,
            results.get("max_steps_attempts", 0),
            results.get("total_examples", 0),
        )
        steps = results.get("steps_stats", {})
        tokens = results.get("tokens_stats", {})
        times = results.get("time_stats", {})
        logger.info(
            "   Steps: avg: %s, min: %s, max: %s",
            steps.get("avg"),
            steps.get("min"),
            steps.get("max"),
        )
        token_in = tokens.get("input", {})
        token_out = tokens.get("output", {})
        token_total = tokens.get("total", {})
        logger.info(
            "   Tokens per trace: input avg %s, output avg %s, total avg %s",
            token_in.get("avg"),
            token_out.get("avg"),
            token_total.get("avg"),
        )
        logger.info(
            "   Tokens per trace (min/max): input [%s..%s], output [%s..%s], total [%s..%s]",
            token_in.get("min"),
            token_in.get("max"),
            token_out.get("min"),
            token_out.get("max"),
            token_total.get("min"),
            token_total.get("max"),
        )
        logger.info(
            "   Time: avg: %ss, min: %ss, max: %ss",
            times.get("avg"),
            times.get("min"),
            times.get("max"),
        )
        if results.get("memory_blocks"):
            logger.info(
                "   🧠 Memory off-loading: %d block(s) across %d attempt(s), %s chars kept on "
                "disk; %d artifact-tool call(s) (recall)",
                results.get("memory_blocks", 0),
                results.get("memory_offload_attempts", 0),
                f"{results.get('memory_chars_spilled', 0):,}".replace(",", "."),
                results.get("memory_recalls", 0),
            )
    logger.info("=" * 60)

    # Explicitly terminate once the evaluation loop has completed, so that
    # lingering engine threads (e.g. vLLM workers, or worker threads leaked
    # by hung search-tool network calls) cannot keep the process alive after
    # all traces have been processed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def setup_tool_environment(args) -> dict:
    """Prepare the tool environment and describe it for run_config / run_manifest."""
    if args.env != "local":
        return {"env": "live"}

    import atexit

    from .local.runtime import (
        BackgroundServer,
        ensure_no_proxy,
        resolve_data_dir,
        wait_for_server,
    )
    from .local.schema import LocalExtraMissingError, require_local_extra

    if args.local_autostart:
        try:
            require_local_extra("fastapi", "uvicorn", "pyarrow")
        except LocalExtraMissingError as exc:
            logger.error("❌ %s", exc)
            sys.exit(1)
        data_dir = resolve_data_dir(args.local_data)
        server = BackgroundServer(data_dir, port=0).start()
        atexit.register(server.stop)
        local_url = server.url
        health = server.app.state.services.health()
        logger.info("🗄️  Local mode: snapshot %s served in-process at %s", data_dir, local_url)
    else:
        local_url = args.local_url.rstrip("/")
        health = wait_for_server(local_url)
        logger.info("🗄️  Local mode: using the snapshot server at %s", local_url)
    ensure_no_proxy(local_url)
    logger.info(
        "   Snapshot date %s, sha256 %s",
        health.get("snapshot_date"),
        str(health.get("snapshot_sha256"))[:16],
    )
    return {
        "env": "local",
        "local_url": local_url,
        "local_autostart": bool(args.local_autostart),
        "snapshot_sha256": health.get("snapshot_sha256"),
        "snapshot_date": health.get("snapshot_date"),
        "snapshot_schema_version": health.get("schema_version"),
        "snapshot_rows_per_service": health.get("rows_per_service"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments for the evaluation harness."""
    parser = argparse.ArgumentParser(
        prog="evidencequest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model arguments
    parser.add_argument(
        "--model-type",
        required=True,
        choices=["litellm", "transformers", "vllm"],
        help="Type of model to use.",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Model identifier (e.g. 'deepseek/deepseek-flash', 'Qwen/Qwen3-32B'). "
        "Falls back to the MODEL_ID environment variable if not set.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for LiteLLM models (overrides API_KEY env var).",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help="API base URL for LiteLLM models (overrides API_BASE env var).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Maximum tokens the model may generate in one model call, i.e. "
        "per agent step (not a per-task budget) for local models. The same "
        "amount is reserved out of the context window for context "
        "trimming, so the agent's input budget is "
        "`model-max-len - max-new-tokens - 512`. Keep it well below "
        "--model-max-len, otherwise the prompt (system prompt + task + "
        "observations) is stripped before every step (default: 4096).",
    )
    parser.add_argument(
        "--model-max-len",
        type=int,
        default=None,
        help="Model context window in tokens (input + output) for vLLM: "
        "forwarded as vLLM's `max_model_len`, and used as the window for "
        "context trimming, whose input budget is "
        "`model-max-len - max-new-tokens - 512`. When unset it is inferred "
        "from the model configuration: the vLLM engine's `max_model_len`, "
        "the model's `max_position_embeddings` (incl. nested `text_config`), "
        "the checkpoint's `config.json`, `transformers.AutoConfig`, then the "
        "tokenizer's `model_max_length`, then LiteLLM. The tokenizer ranks "
        "last on purpose (default: None).",
    )
    parser.add_argument(
        "--no-context-trimming",
        dest="context_trimming",
        action="store_false",
        default=True,
        help="Disable trimming of old observations so the agent's input fits the "
        "model context window. The window is --model-max-len when given, "
        "otherwise inferred from the model's configuration (engine "
        "`max_model_len` > `max_position_embeddings` > `config.json` > "
        "`AutoConfig` > tokenizer).",
    )
    parser.add_argument(
        "--tool-output-max-chars",
        type=int,
        default=20000,
        help="Maximum characters a tool may return before its full output is "
        "spilled to a file (default: 20000). Oversized outputs are saved under "
        "the artifacts directory and can be searched with `search_artifact`.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Directory for spilled tool outputs (default: <output-dir>/artifacts).",
    )
    parser.add_argument(
        "--no-artifact-spill",
        dest="artifact_spill",
        action="store_false",
        default=True,
        help="Disable spilling oversized tool outputs to disk; they are truncated "
        "in place instead and the artifact retrieval tools are not added.",
    )
    parser.add_argument(
        "--no-memory-offload",
        dest="memory_offload",
        action="store_false",
        default=True,
        help="Disable off-loading of the context that trimming evicts. By default "
        "an evicted message is written to the run's memory file and replaced by "
        "a digest plus a pointer, so it can be read back with `search_artifact` "
        "or `read_artifact`; with this flag the text is dropped and lost.",
    )
    parser.add_argument(
        "--memory-file-name",
        default=DEFAULT_MEMORY_FILE_NAME,
        help="Name of the off-loaded memory file inside the artifact scope "
        f"(default: {DEFAULT_MEMORY_FILE_NAME}).",
    )
    parser.add_argument(
        "--memory-digest-chars",
        type=int,
        default=DEFAULT_DIGEST_CHARS,
        help="Characters of an evicted message shown inline in the pointer and "
        "in the memory index so the agent can recognise it; 0 keeps the pointer "
        f"only (default: {DEFAULT_DIGEST_CHARS}).",
    )
    parser.add_argument(
        "--memory-index-max-chars",
        type=int,
        default=DEFAULT_INDEX_MAX_CHARS,
        help="Hard cap on the memory index injected into the task prompt; when "
        "exceeded, digests are dropped and older entries collapsed "
        f"(default: {DEFAULT_INDEX_MAX_CHARS}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for local models (transformers/vllm). "
        "If unset, the model's own generation defaults are used.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus-sampling (top-p) value for local models "
        "(transformers/vllm). If unset, the model's own generation "
        "defaults are used.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling cutoff for local models (transformers/vllm). "
        "If unset, the model's own generation defaults are used.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Model dtype for local models (transformers/vllm), e.g. "
        "'bfloat16' or 'float16'. If unset, auto-detected: 'bfloat16' "
        "by default, or 'float16' on GPUs with compute capability < 8.0 "
        "(e.g. Tesla T4) and AWQ models.",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Revision (branch/tag/commit) to pin for local models "
        "(transformers/vllm). If unset, the model repo's default revision "
        "is used. Recorded in the run manifest.",
    )
    parser.add_argument(
        "--tokenizer-revision",
        default=None,
        help="Tokenizer revision to pin for vLLM models. (smolagents 1.26.0 "
        "does not forward this to TransformersModel; it is still recorded "
        "in the run manifest.)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for local models (transformers/vllm). If unset, "
        "the model's own defaults are used. Recorded in the run manifest.",
    )
    parser.add_argument(
        "--require-pinned",
        action="store_true",
        default=False,
        help="Abort if installed dependency versions differ from requirements.lock.",
    )

    # Dataset arguments
    parser.add_argument(
        "--dataset",
        default="Polygl0t/EvidenceQuest",
        help="HuggingFace Hub ID or path to a local .jsonl file "
        "(default: 'Polygl0t/EvidenceQuest').",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split to load (default: 'test').",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Only run the first N samples from the dataset. "
        "⚠️  For quick testing/debugging only. Do NOT use for real "
        "evaluations.",
    )
    parser.add_argument(
        "--num-tries",
        type=int,
        default=3,
        help="Number of independent attempts to run per task. Each task is "
        "evaluated this many times so accuracy can be reported with a "
        "standard error (default: 3).",
    )
    # Agent arguments
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Maximum number of agent steps per example (default: 20).",
    )
    parser.add_argument(
        "--executor-timeout",
        type=int,
        default=120,
        help="Max seconds per tool execution step (default: 120). Use 0 or negative to disable.",
    )
    tool_group = parser.add_mutually_exclusive_group()
    tool_group.add_argument(
        "--tools",
        default=None,
        help="Comma-separated list of tool names the agent is allowed to use. "
        "If unset, the full harness tool set is used. "
        "Valid names: python_interpreter, final_answer, web_search, "
        "visit_webpage, wikipedia_search, arxiv_search, ibge_municipios, "
        "ibge_dados, crossref_search. "
        "For closed-book, use --no-tools. "
        "Note: final_answer and Python code execution (<code> blocks) are "
        "always available, regardless of this option.",
    )
    tool_group.add_argument(
        "--no-tools",
        action="store_true",
        help="Closed-book mode: give the agent no tools at all. "
        "Note: final_answer and Python code execution (<code> blocks) remain "
        "available, because the CodeAgent always provides them.",
    )

    # Tool environment arguments
    from .local.schema import DEFAULT_LOCAL_URL

    parser.add_argument(
        "--env",
        default="live",
        choices=["live", "local"],
        help="Where the network tools get their data: 'live' (default) calls the real "
        "services; 'local' serves every tool from a frozen snapshot through the local mock "
        "server, so the same model + snapshot + seed gives the same observations.",
    )
    parser.add_argument(
        "--local-url",
        default=DEFAULT_LOCAL_URL,
        help=f"Base URL of a running local server (`evidencequest-local serve`) for "
        f"--env local (default: {DEFAULT_LOCAL_URL}). Ignored with --local-autostart.",
    )
    parser.add_argument(
        "--local-autostart",
        action="store_true",
        help="With --env local: start the local server in a background thread on a free "
        "port of 127.0.0.1 (no separate process to manage, e.g. on a SLURM node). "
        "Needs the 'local' extra.",
    )
    parser.add_argument(
        "--local-data",
        default=None,
        help="Snapshot directory for --local-autostart. Default: ./local_snapshot/, else the "
        "pinned snapshot is downloaded from the Hugging Face Hub.",
    )

    # System prompt arguments
    parser.add_argument(
        "--system-prompt-file",
        default=None,
        help="Path to a YAML file with custom prompt templates "
        "(default: the packaged src/evidencequest/prompts/system_prompt.yaml).",
    )
    parser.add_argument(
        "--code-block-opening-tag",
        default="<code>",
        help="Opening tag for code blocks (default: '<code>').",
    )
    parser.add_argument(
        "--code-block-closing-tag",
        default="</code>",
        help="Closing tag for code blocks (default: '</code>').",
    )

    # Output arguments
    parser.add_argument(
        "--output-dir",
        default="./traces/",
        help="Base directory for saving traces (default: './traces/').",
    )

    # Local-model arguments
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=False,
        help="Enable thinking/reasoning mode for local models "
        "(Transformers / vLLM).  Passes "
        "apply_chat_template_kwargs={'enable_thinking': True} to "
        "the model.  Ignored for LiteLLM.",
    )

    # Planning argument
    parser.add_argument(
        "--enable-planning",
        action="store_true",
        default=False,
        help="Run a single planning step at the beginning of each "
        "trace before the agent starts executing.",
    )

    # Resume / output arguments
    parser.add_argument(
        "--checkpoint-folder",
        default=None,
        help="Path to a folder containing a previous (possibly incomplete) run. "
        "When provided, the harness resumes writing into this folder and skips "
        "traces already listed in its metadata.jsonl.  Without this flag, a "
        "fresh output folder is created.",
    )
    return parser.parse_args(argv)


def cli(argv: list[str] | None = None) -> None:
    """Console-script entry point (`evidencequest`)."""
    args = parse_args(argv)
    if args.env == "live" and args.local_autostart:
        raise SystemExit("--local-autostart needs --env local.")
    main(args)


if __name__ == "__main__":
    cli()
