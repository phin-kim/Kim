import json
import re
import time
from collections.abc import Callable
import os
import requests
from config import OLLAMA_MODEL, OLLAMA_URL
from tools import TOOL_SCHEMAS, execute_tool

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
MAX_TOOL_ROUNDS = 4
THINK_ENABLED = os.getenv("KIM_THINK", "0") == "1"


def _flush_think_buffer(buf: str, force: bool = False) -> str:
    while "\n" in buf:
        line, buf = buf.split("\n", 1)
        if line.strip():
            print(f"[THINK] {line.strip()}", flush=True)
    if force and buf.strip():
        print(f"[THINK] {buf.strip()}", flush=True)
        return ""
    return buf


def stream_reply(
    history: list[dict[str, object]],
    user_text: str,
    on_sentence: Callable[[str], None],
    model: str = OLLAMA_MODEL,
) -> str:
    history.append({"role": "user", "content": user_text})
    print(
        f"[PROMPT] {user_text}", flush=True
    )  # [NEW] feeds Qwen trace panel (drop if kim.py prints "You: ")

    for round_idx in range(MAX_TOOL_ROUNDS):  # [CHANGED] "_" -> "round_idx" for logging
        if round_idx > 0:
            # [NEW] switches HUD back from TOOL EXEC -> REASONING after tool returns
            print(
                f"[STATE] REASONING | Reviewing tool output (round {round_idx + 1})",
                flush=True,
            )

        payload: dict[str, object] = {
            "model": model,
            "messages": history,
            "think": THINK_ENABLED,
            "tools": TOOL_SCHEMAS,
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "num_predict": -1,  # set to 1536 if THINK: ON ever loops endlessly
                "temperature": 0.0,
                "repeat_penalty": 1.1,
            },
        }

        buffer = ""
        think_buffer = ""  # [FIXED] replaced buggy "printed_thinking = True"
        round_chunks: list[str] = []
        tool_calls: list[dict[str, object]] = []
        printed_prefix = False
        done_reason: str | None = None
        eval_count = 0  # [NEW]
        eval_duration_ns = 0  # [NEW]
        t0 = time.time()

        with requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            stream=True,
            timeout=(10, 120),
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                message = chunk.get("message", {})

                thinking_token = message.get("thinking", "")
                if thinking_token:
                    # [CHANGED] buffers and emits uppercase "[THINK] ..." per line
                    think_buffer = _flush_think_buffer(think_buffer + thinking_token)

                token = message.get("content", "")
                if token:
                    if not printed_prefix:
                        think_buffer = _flush_think_buffer(
                            think_buffer, force=True
                        )  # [NEW]
                        print("[STATE] SPEAKING | Streaming reply", flush=True)  # [NEW]
                        print("Kim: ", end="", flush=True)
                        printed_prefix = True

                    print(token, end="", flush=True)
                    buffer += token
                    round_chunks.append(token)
                    parts = SENTENCE_END.split(buffer)
                    if len(parts) > 1:
                        for sentence in parts[:-1]:
                            on_sentence(sentence)
                        buffer = parts[-1]

                if message.get("tool_calls"):
                    tool_calls.extend(message["tool_calls"])
                if chunk.get("done"):
                    done_reason = chunk.get("done_reason")
                    eval_count = int(chunk.get("eval_count") or 0)  # [NEW]
                    eval_duration_ns = int(chunk.get("eval_duration") or 0)  # [NEW]
                    break

        # [NEW] Flush any trailing thinking text (important on tool-only rounds)
        think_buffer = _flush_think_buffer(think_buffer, force=True)

        if printed_prefix:
            print(flush=True)  # [CHANGED] closes the "Kim: ..." line cleanly

        # [CHANGED] replaces "[done_reason: ...]" with "[LLM_STATS] ..." for HUD trace
        elapsed = time.time() - t0
        if eval_duration_ns > 0 and eval_count > 0:
            tps = eval_count / (eval_duration_ns / 1e9)
            stats = (
                f"{eval_count} tok · {tps:.1f} tok/s · {elapsed:.1f}s · "
                f"round {round_idx + 1} · {done_reason}"
            )
        else:
            stats = f"{elapsed:.1f}s · round {round_idx + 1} · {done_reason}"
        print(f"[LLM_STATS] {stats}", flush=True)

        if buffer.strip():
            on_sentence(buffer)

        round_text = "".join(round_chunks)
        if not tool_calls:
            history.append({"role": "assistant", "content": round_text})
            return round_text

        history.append(
            {"role": "assistant", "content": round_text, "tool_calls": tool_calls}
        )
        for tc in tool_calls:
            fn = tc.get("function", {})
            fn_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                args = json.loads(raw_args) if raw_args.strip() else {}
            else:
                args = dict(raw_args)

            # [CHANGED] structured tags + JSON args so kim_gui.py flashes tools/apps
            print(
                f"[TOOL_CALL] {fn_name} | {json.dumps(args, ensure_ascii=False)}",
                flush=True,
            )
            result = execute_tool(fn_name, args)
            print(f"[TOOL_RESULT] {result[:240]}", flush=True)
            history.append({"role": "tool", "tool_name": fn_name, "content": result})

    return ""
