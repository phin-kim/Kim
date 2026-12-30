import json
import sys
import time
from pathlib import Path

import requests
from config import OLLAMA_MODEL, OLLAMA_URL

QUESTIONS: list[tuple[str, str]] = [
    (
        "Q1",
        "You have a 3-liter jug and a 5-liter jug, both empty, and an unlimited tap. "
        "What is the fewest number of moves (fill, empty, or pour) to end up with "
        "exactly 4 liters in the 5-liter jug? List the exact steps.",
    ),
    (
        "Q2",
        "You need to fry 3 sausages in a pan that only holds 2 sausages at a time. "
        "Each side of a sausage needs exactly 2 minutes to cook. What is the shortest "
        "total time in minutes to cook all 3 sausages on both sides, and how do you schedule them?",
    ),
    (
        "Q3",
        "A car drives 60 km from town A to town B at 60 km/h, then drives the exact same "
        "60 km back at 30 km/h. What is the average speed for the entire round trip? Show your work.",
    ),
    (
        "Q4",
        "Four servers (Alpha, Beta, Gamma, Delta) run one task each: Backup, Email, Database, and API. "
        "Clues: (1) Alpha does not run Backup or Database. (2) Email runs on either Alpha or Delta. "
        "(3) The server running Database is alphabetically right before the server running API. "
        "(4) Delta runs Backup. Which server runs each task?",
    ),
    (
        "Q5",
        "A client sends this spec for a file-upload API: 'Users must be able to upload files up to 50 MB "
        "over a slow connection with a hard 5-second total request timeout, and every upload must return "
        "immediately with a full virus-scan verdict before responding. Also, the endpoint must reject "
        "unauthenticated users, yet allow anyone without an account to submit support attachments.' "
        "Identify at least three specific problems or contradictions in this spec.",
    ),
    (
        "Q6",
        "What are the two biggest security vulnerabilities in this Python endpoint snippet, "
        "and how would you fix them?\n\n"
        "def get_user_file(username, filename):\n"
        "    path = f'/var/data/{username}/{filename}'\n"
        "    with open(path) as f:\n"
        "        return f.read()",
    ),
    (
        "Q7",
        "A wallet balance endpoint runs this flow without a database transaction: "
        "(1) read balance from DB (returns 500), (2) check if balance >= amount (amount is 400 -> passes), "
        "(3) call external payment payout API, (4) update DB balance = balance - amount. "
        "Users occasionally withdraw 800 when their balance is 500. "
        "Explain what causes this bug and give two concrete fixes.",
    ),
    (
        "Q8",
        "A developer deploys a web app: frontend on https://app.example.com, API on https://api.example-backend.net. "
        "Login returns 200 OK with Set-Cookie: session=abc; HttpOnly; SameSite=Strict. "
        "Immediately after login, GET https://api.example-backend.net/me from the browser returns 401 Unauthorized, "
        "even though the same endpoint works in Postman with the cookie copied in. "
        "What are the two most likely causes and fixes?",
    ),
    (
        "Q9",
        "Find all bugs in this Python function and write the corrected version. "
        "It should return a new list of unique email addresses normalized to lowercase, "
        "ignoring blank strings and preserving first-seen order:\n\n"
        "def clean_emails(items, seen=[]):\n"
        "    result = []\n"
        "    for item in items:\n"
        "        email = item.strip.lower\n"
        "        if email == '' and email in seen:\n"
        "            continue\n"
        "        seen.append(email)\n"
        "        result.append(email)\n"
        "    return result",
    ),
    (
        "Q10",
        "Write a strictly typed TypeScript function groupTotalByCategory (do not use 'any') "
        "that takes an array of { category: string; amount: number; status: 'paid' | 'pending' | 'refunded' } "
        "records and returns a Record<string, number> summing only 'paid' amounts per category, "
        "trimmed and lowercased. Return {} for an empty array. "
        "Briefly explain how you avoided mutating inputs or risking undefined errors.",
    ),
]


def main() -> None:
    target = sys.argv[1].upper() if len(sys.argv) > 1 else None
    selected = [q for q in QUESTIONS if target is None or q[0] == target]
    if not selected:
        print(f"Unknown question ID: {target}")
        return

    out = Path("q10_results.txt")
    for qid, prompt in selected:
        print(f"\n=== {qid} ===", flush=True)
        payload: dict[str, object] = {
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "think": False,
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "num_predict": 1536,
                "temperature": 0.0,
                "repeat_penalty": 1.1,
            },
        }
        t0 = time.time()
        parts: list[str] = []
        done_reason = "unknown"
        saw_thinking = False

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
                msg = chunk.get("message", {})
                if msg.get("thinking") and not saw_thinking:
                    print("[thinking leaked] ", end="", flush=True)
                    saw_thinking = True
                token = str(msg.get("content", ""))
                if token:
                    print(token, end="", flush=True)
                    parts.append(token)
                if chunk.get("done"):
                    done_reason = str(chunk.get("done_reason", "unknown"))

        elapsed = time.time() - t0
        print(f"\n[{qid} | {elapsed:.1f}s | done_reason: {done_reason}]", flush=True)
        with out.open("a", encoding="utf-8") as f:
            f.write(
                f"=== {qid} ({elapsed:.1f}s | {done_reason}) ===\n{''.join(parts)}\n\n"
            )


if __name__ == "__main__":
    main()
