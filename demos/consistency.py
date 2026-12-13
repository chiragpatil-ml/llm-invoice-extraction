"""Run the same invoice N times with one approach and compare the shapes.

Benefit/drawback demo: an approach is only reliable if every run gives
the same keys and the same types, not just "valid JSON once".
"""

import textwrap
from collections import Counter

from openai import OpenAI

from core.pipeline import run_once
from core.result import ExtractionResult
from demos.shape import Shape, shape_of

Run = tuple[ExtractionResult, Shape]


def run_many(client: OpenAI, approach: str, text: str, runs: int,
             max_tokens: int) -> list[Run]:
    """Call the same approach `runs` times on the same text."""
    results = []
    for _ in range(runs):
        result = run_once(client, approach, text, max_tokens)
        results.append((result, shape_of(result.raw_text)))
    return results


def print_runs(runs: list[Run]) -> None:
    """One line per run, then a short summary."""
    print(f"{'run':<5}{'parsed':<8}{'wrapper':<9}{'money':<15}"
          f"{'schema ok':<11}{'tokens in/out':<15}keys vs schema")
    for n, (result, shape) in enumerate(runs, start=1):
        tokens = f"{result.input_tokens}/{result.output_tokens}"
        print(f"{n:<5}{yes_no(shape.parsed):<8}{shape.wrapper:<9}"
              f"{shape.money_types:<15}{yes_no(result.ok):<11}"
              f"{tokens:<15}{key_diff(shape)}")
    print_summary(runs)


def yes_no(flag: bool) -> str:
    """Short yes / no for table cells."""
    return "yes" if flag else "no"


def key_diff(shape: Shape) -> str:
    """'same' or e.g. '-issue_date +invoice_date' (missing / extra)."""
    if not shape.parsed:
        return "-"
    if shape.matches_schema:
        return "same"
    parts = [f"-{k}" for k in shape.missing]
    parts += [f"+{k}" for k in shape.extra]
    return f"{len(parts)} differ"


def print_summary(runs: list[Run]) -> None:
    """Distinct shapes, and which keys outside the schema were used."""
    shapes = Counter(shape.paths for _, shape in runs)
    print(f"\ndistinct shapes : {len(shapes)} in {len(runs)} runs")
    print(f"schema ok       : {sum(r.ok for r, _ in runs)}/{len(runs)}")
    missing = Counter(k for _, s in runs for k in s.missing)
    extra = Counter(k for _, s in runs for k in s.extra)
    print_counts("schema keys missing (runs)", missing)
    print_counts("keys not in schema (runs)", extra)
    errors = {r.error for r, _ in runs if r.error}
    for error in sorted(errors)[:3]:
        print(textwrap.fill(error, 96, initial_indent="error           : ",
                            subsequent_indent=" " * 18))


def print_counts(title: str, counts: Counter) -> None:
    """'title: a 3, b 1' wrapped to fit the screen."""
    if not counts:
        return
    print(f"{title}:")
    items = [f"{key} {n}" for key, n in sorted(counts.items())]
    line = "  "
    for item in items:
        if len(line) + len(item) > 94:
            print(line.rstrip(", "))
            line = "  "
        line += item + ", "
    print(line.rstrip(", "))
