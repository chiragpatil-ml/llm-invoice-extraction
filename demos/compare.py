"""compare: every approach on the same files, optionally N runs each.

Prints the decision per document and approach, then one table row per
approach: valid JSON, schema ok, rules ok, correct decision, stable
shape across runs, average latency and tokens.
"""

from dataclasses import dataclass

from openai import OpenAI

from core.config import SETTINGS
from core.pipeline import Decision, Outcome, decide, run_once
from demos.shape import Shape, shape_of


@dataclass
class Attempt:
    """One run of one approach on one file."""

    name: str
    outcome: Outcome
    shape: Shape


def run_compare(client: OpenAI, approaches: list[str],
                texts: dict[str, str], runs: int) -> dict:
    """approach -> list of Attempts (files x runs)."""
    table = {}
    for approach in approaches:
        attempts = []
        for name, text in texts.items():
            for _ in range(runs):
                result = run_once(client, approach, text,
                                  SETTINGS.max_output_tokens)
                attempts.append(Attempt(name, decide(result),
                                        shape_of(result.raw_text)))
        table[approach] = attempts
    return table


def summarize(approach: str, attempts: list[Attempt],
              expected: dict) -> list:
    """Counts and averages for one approach."""
    results = [a.outcome.result for a in attempts]
    n = len(attempts)
    return [
        approach,
        sum(a.shape.parsed for a in attempts),
        sum(r.invoice is not None for r in results),
        sum(a.outcome.decision == Decision.ACCEPT for a in attempts),
        sum(a.outcome.decision.value == expected.get(a.name)
            for a in attempts),
        sum(r.latency_ms for r in results) // n,
        sum(r.input_tokens + r.output_tokens for r in results) // n,
    ]


def stable_files(attempts: list[Attempt]) -> tuple[int, int]:
    """Files where every run had the same keys and types."""
    shapes: dict[str, set] = {}
    for a in attempts:
        key = a.shape.paths if a.shape.parsed else None
        shapes.setdefault(a.name, set()).add(key)
    stable = sum(len(s) == 1 and None not in s for s in shapes.values())
    return stable, len(shapes)


def decision_cell(attempts: list[Attempt], name: str, expected: str) -> str:
    """'ACCEPT' if all runs agree, else 'A/R/A'; '*' = not expected."""
    values = [a.outcome.decision.value for a in attempts if a.name == name]
    if len(set(values)) == 1:
        cell = values[0]
    else:
        cell = "/".join(v[0] for v in values)
    wrong = any(v != expected for v in values)
    return cell + ("*" if wrong else "")


def print_decisions(table: dict, expected: dict) -> None:
    """Decision per document and approach (* = not the expected one)."""
    names = list(dict.fromkeys(a.name for a in next(iter(table.values()))))
    print("\n" + "document".ljust(30) + "expected".ljust(9)
          + "".join(a.ljust(14) for a in table).rstrip())
    for name in names:
        want = expected.get(name, "?")
        cells = "".join(decision_cell(attempts, name, want).ljust(14)
                        for attempts in table.values())
        print((name.ljust(30) + want.ljust(9) + cells).rstrip())


def print_table(table: dict, expected: dict, runs: int) -> None:
    """The comparison table (stable column only when runs > 1)."""
    header = ["approach", "valid JSON", "schema ok", "rules ok",
              "correct", "avg ms", "avg tokens"]
    if runs > 1:
        header.insert(5, "stable")
    print("\n" + header[0].ljust(15)
          + "".join(h.ljust(11) for h in header[1:]).rstrip())
    for approach, attempts in table.items():
        row = summarize(approach, attempts, expected)
        n = len(attempts)
        cells = [f"{v}/{n}" for v in row[1:5]] + row[5:]
        if runs > 1:
            cells.insert(4, "{}/{}".format(*stable_files(attempts)))
        print(row[0].ljust(15)
              + "".join(str(c).ljust(11) for c in cells).rstrip())
