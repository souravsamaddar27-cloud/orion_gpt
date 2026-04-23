"""
Interactive REPL for Orion GPT.

Run:
    python -m scripts.chat
    python -m scripts.chat --verbose

Commands (typed at the prompt):
    /reset   Clear topic memory and conversation window.
    /quit    Exit.
"""

from __future__ import annotations

import argparse
import sys

from core.orchestrator import Orchestrator, Response
from generation.llm_client import healthcheck


PROMPT = "orion> "


def _print_verbose(resp: Response) -> None:
    print(f"  [intent={resp.intent.value}  topic={resp.topic!r}  "
          f"elapsed={resp.elapsed_ms}ms]")
    if resp.enriched_query and resp.enriched_query != resp.chunks and resp.chunks:
        # Show the enriched query only if it's informative.
        print(f"  [enriched_query={resp.enriched_query!r}]")
    if resp.chunks:
        print("  retrieved:")
        for c in resp.chunks:
            print(f"    rank={c.rank}  score={c.score:.3f}  "
                  f"{c.metadata.get('entity_type','?'):<13}  "
                  f"{c.metadata.get('name','?')}")
    if resp.prompt_stats is not None:
        print(f"  [prompt: {resp.prompt_stats}]")


def _print_answer(resp: Response, verbose: bool) -> None:
    print()
    print(resp.answer)
    print()
    if verbose:
        _print_verbose(resp)
        print()


def _run(orch: Orchestrator, verbose: bool) -> int:
    print("Orion GPT — ask about the Orion platform.")
    print("Commands: /reset, /quit.  Ctrl+C to interrupt.\n")

    while True:
        try:
            line = input(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        if not line:
            continue

        if line == "/quit" or line == "/exit":
            print("Bye.")
            return 0

        if line == "/reset":
            orch.session.reset()
            print("Session cleared.\n")
            continue

        try:
            resp = orch.ask(line)
        except KeyboardInterrupt:
            print("\n[interrupted]\n")
            continue
        except Exception as e:  # noqa: BLE001
            print(f"[error] {type(e).__name__}: {e}\n")
            continue

        _print_answer(resp, verbose=verbose)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Orion GPT REPL.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print retrieval and timing details after each answer.")
    parser.add_argument("--skip-healthcheck", action="store_true",
                        help="Skip the Ollama reachability check at startup.")
    args = parser.parse_args(argv)

    if not args.skip_healthcheck:
        print("Checking Ollama reachability...", end=" ", flush=True)
        ok = healthcheck()
        print("OK" if ok else "FAILED")
        if not ok:
            print("Ollama is not reachable. Ensure `ollama serve` is running "
                  "and `llama3.1:8b` is pulled.", file=sys.stderr)
            return 1

    orch = Orchestrator()
    return _run(orch, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())