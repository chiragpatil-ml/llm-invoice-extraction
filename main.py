"""Command line for the invoice extractor and its benefit/drawback demos.

    python main.py extract examples/invoice_1.txt --approach structured
    python main.py run examples/invoice_2.txt
    python main.py compare examples/*.txt examples/broken/*.txt --runs 1
    python main.py schema
Demos (each shows one benefit or drawback with a real API run):
    consistency, cutoff, json-word, schema-limit, act, langchain-request
"""

import argparse
import json
import textwrap
from pathlib import Path

from approaches import APPROACHES, COMPARED, langchain_structured
from approaches.function_calling import SAVE_INVOICE_TOOL, execute_if_valid
from approaches.function_choice import handle, request_action
from core.config import OUT_DIR, SETTINGS, make_client, setup_logging
from core.pipeline import extract_reliably, read_invoice, run_once
from core.result import ExtractionResult
from demos import compare, consistency, langchain_view, limits

EXPECTED_FILE = Path("examples/expected.json")
WIDTH = 96


def print_wrapped(label: str, text: str) -> None:
    """'label: text' wrapped at word boundaries to the screen width."""
    print(textwrap.fill(text, WIDTH, initial_indent=label,
                        subsequent_indent=" " * len(label),
                        break_on_hyphens=False))


def cmd_extract(args) -> None:
    """One approach, one file, no retries: show what came back."""
    text = read_invoice(Path(args.file))
    if args.approach == "langchain":
        result = langchain_structured.extract(
            None, text, args.max_tokens, method=args.method)
    else:
        result = run_once(make_client(), args.approach, text,
                          args.max_tokens)
    print_result(result)
    if args.approach == "function_call":
        execute_if_valid(result, OUT_DIR / f"{Path(args.file).stem}.json")


def print_result(result: ExtractionResult) -> None:
    """Readable summary of one extraction (fits a 100-column terminal)."""
    print("-" * WIDTH)
    print(f"approach : {result.approach}   model: {SETTINGS.model}")
    print(f"latency  : {result.latency_ms} ms   tokens: "
          f"{result.input_tokens} in / {result.output_tokens} out")
    print(f"request  : {result.request_id}")
    print("raw output (first 12 lines):")
    for line in result.raw_text.splitlines()[:12]:
        print("  " + line[:WIDTH - 2])
    if result.ok:
        print("status   : schema valid")
        print(json.dumps(result.data, indent=2))
        return
    print(f"status   : {result.failure_kind.value}")
    for part in result.error.split("; "):
        print_wrapped("  - ", part)


def cmd_run(args) -> None:
    """The production path: pipeline with retries, rules and logging."""
    outcome = extract_reliably(make_client(), Path(args.file), args.approach)
    result = outcome.result
    print("-" * WIDTH)
    print(f"decision : {outcome.decision.value}")
    print(f"tokens   : {result.input_tokens} in / {result.output_tokens} "
          "out (last attempt; paid whatever the decision)")
    for part in outcome.reason.split("; "):
        print_wrapped("  - ", part)


def cmd_schema(args) -> None:
    """Print the strict JSON schema the API receives for Invoice."""
    print(json.dumps(SAVE_INVOICE_TOOL["parameters"], indent=2))


def cmd_compare(args) -> None:
    """All four approaches on the same files, `--runs` times each."""
    expected = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    texts = {Path(f).name: read_invoice(Path(f)) for f in args.files}
    table = compare.run_compare(make_client(), COMPARED, texts, args.runs)
    compare.print_decisions(table, expected)
    compare.print_table(table, expected, args.runs)


def cmd_consistency(args) -> None:
    """Same file, same approach, N runs: same keys and types each time?"""
    text = read_invoice(Path(args.file))
    runs = consistency.run_many(make_client(), args.approach, text,
                                args.runs, SETTINGS.max_output_tokens)
    print("-" * WIDTH)
    print(f"{args.approach} x {args.runs} on {Path(args.file).name}")
    consistency.print_runs(runs)


def cmd_cutoff(args) -> None:
    """A small output budget: what does a cut-off answer look like?"""
    text = read_invoice(Path(args.file))
    result = run_once(make_client(), args.approach, text, args.max_tokens)
    print("-" * WIDTH)
    print(f"{args.approach}, max_output_tokens={args.max_tokens}")
    for line in limits.cut_off_report(result):
        print_wrapped("", line)


def cmd_json_word(args) -> None:
    """JSON mode with an input that never says 'JSON'."""
    answer = limits.json_mode_without_word(
        make_client(), read_invoice(Path(args.file)))
    print("-" * WIDTH)
    print_wrapped("json_mode without the word JSON -> ", answer)


def cmd_schema_limit(args) -> None:
    """Structured Outputs with a schema strict mode does not support."""
    schema = limits.InvoiceWithFees.model_json_schema()
    print("fees in the schema:", json.dumps(schema["properties"]["fees"]))
    answer = limits.strict_schema_limit(
        make_client(), read_invoice(Path(args.file)))
    print("-" * WIDTH)
    print_wrapped("structured with fees: dict -> ", answer)


def spaced(arguments: str) -> str:
    """Tool arguments with spaces after ',' and ':' so they wrap nicely."""
    try:
        return json.dumps(json.loads(arguments))
    except json.JSONDecodeError:
        return arguments


def cmd_act(args) -> None:
    """Two tools, tool_choice=auto: requested -> validated -> executed."""
    text = read_invoice(Path(args.file))
    action = request_action(make_client(), text, SETTINGS.max_output_tokens)
    handle(action, OUT_DIR / f"{Path(args.file).stem}.json")
    result = action.result
    print("-" * WIDTH)
    print(f"tokens    : {result.input_tokens} in / {result.output_tokens} out")
    print(f"requested : {action.tool}")
    print_wrapped("arguments : ", textwrap.shorten(spaced(action.arguments),
                                                   300))
    for step in action.steps:
        print_wrapped("then      : ", step)


def cmd_langchain_request(args) -> None:
    """What LangChain sends for each method (no API call)."""
    for method in langchain_structured.METHODS:
        print(f"method={method}")
        for key, value in langchain_view.bound_request(method).items():
            print(f"  {key:<29}{value}")
    extra = langchain_view.extra_packages()
    print("-" * WIDTH)
    print_wrapped(f"langchain-openai adds {len(extra)} packages: ",
                  ", ".join(extra))


def add_file_command(sub, name: str, func, help_text: str,
                     approach: str | None = None):
    """A subcommand that takes one file (and maybe --approach)."""
    p = sub.add_parser(name, help=help_text)
    p.add_argument("file")
    if approach is not None:
        p.add_argument("--approach", choices=list(APPROACHES),
                       default=approach)
    p.set_defaults(func=func)
    return p


def build_parser() -> argparse.ArgumentParser:
    """argparse subcommands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = add_file_command(sub, "extract", cmd_extract,
                         "one approach, one file", "structured")
    p.add_argument("--max-tokens", type=int,
                   default=SETTINGS.max_output_tokens)
    p.add_argument("--method", choices=langchain_structured.METHODS,
                   default="json_schema", help="langchain only")
    add_file_command(sub, "run", cmd_run,
                     "pipeline: retries, rules, decision", "structured")
    p = sub.add_parser("compare", help="all approaches on many files")
    p.add_argument("files", nargs="+")
    p.add_argument("--runs", type=int, default=1)
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("schema", help="print the strict Invoice schema")
    p.set_defaults(func=cmd_schema)
    p = add_file_command(sub, "consistency", cmd_consistency,
                         "same file N times: same shape?", "prompt_json")
    p.add_argument("--runs", type=int, default=5)
    p = add_file_command(sub, "cutoff", cmd_cutoff,
                         "small output budget: cut-off JSON", "prompt_json")
    p.add_argument("--max-tokens", type=int, default=700)
    add_file_command(sub, "json-word", cmd_json_word,
                     "JSON mode without the word JSON")
    add_file_command(sub, "schema-limit", cmd_schema_limit,
                     "a schema strict mode does not support")
    add_file_command(sub, "act", cmd_act,
                     "two tools, the model chooses (tool_choice=auto)")
    p = sub.add_parser("langchain-request",
                       help="what LangChain sends, extra packages")
    p.set_defaults(func=cmd_langchain_request)
    return parser


def main() -> None:
    """Entry point."""
    setup_logging()
    args = build_parser().parse_args()
    try:
        args.func(args)
    except ValueError as exc:  # bad input file: clear message, no trace
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    main()
