# llm-invoice-extraction

Turn messy invoice text (e-mails, PDF-to-text dumps, pasted text) into
validated JSON with the OpenAI Responses API. The same extraction is built
four ways (prompt JSON, JSON mode, Structured Outputs, function calling),
every result is checked by one Pydantic model plus business rules, and the
best approach runs inside a pipeline with error classification, controlled
retries, a failure log and a review queue. `compare` measures all four
approaches on the same documents.

## How it works
1. **Invoice text**: `examples/*.txt` (2 clean), `examples/broken/` (5
   deliberately broken), `examples/hard/` (3 messy but valid: OCR noise,
   JSON in the notes, 40 line items).
2. **Approach**: one of four ways to ask the model for structured data.
3. **Schema validation**: the Pydantic `Invoice` model (same for all).
4. **Business rules**: line sums, subtotal, tax, total, payment fields.
5. **Pipeline**: classify the failure, retry only what can change, log.

```
invoice text -> approach -> Pydantic Invoice -> business rules
             -> ACCEPT (out/<name>.json) | REVIEW | REJECT | FAIL
                (every non-ACCEPT goes to logs/failed_extractions.jsonl)
```

| Approach | Valid JSON | Schema enforced | Best suited for |
|---|---|---|---|
| `prompt_json` | not guaranteed | no | simple experiments |
| `json_mode` | yes, when the response completes | no | JSON syntax only |
| `structured` | yes, constrained to a supported schema | yes | reliable structured responses |
| `function_call` | arguments follow the tool schema | yes | application actions / tools |
| Pydantic (all) | validates parsed data | your model | runtime + business validation |

## Requirements
- Python 3.11 or newer
- An OpenAI API key (only for real runs; tests need no key)

## Setup
```bash
git clone https://github.com/chiragpatil-ml/llm-invoice-extraction.git
cd llm-invoice-extraction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in OPENAI_API_KEY
```

## Environment variables
| Name | Required | What it is for | Where to get it |
|---|---|---|---|
| OPENAI_API_KEY | real runs only | authenticates API calls | https://platform.openai.com/api-keys |
| OPENAI_MODEL | no | model for every approach (default `gpt-6-luna`) | OpenAI models page |
| OPENAI_TIMEOUT_S | no | seconds per request (default 60; SDK default is 10 min) | - |
| OPENAI_MAX_RETRIES | no | SDK retries for timeouts, 429, 5xx (default 2) | - |
| OPENAI_MAX_OUTPUT_TOKENS | no | output budget incl. reasoning (default 4000) | - |

## Run
```bash
# one approach, one file, no retries (prompt_json | prompt_minimal |
# json_mode | structured | function_call | langchain)
python main.py extract examples/invoice_2.txt --approach structured
python main.py extract examples/invoice_2.txt --approach langchain \
    --method json_mode     # json_schema | function_calling | json_mode

# the strict JSON schema the API receives for Invoice (no key needed)
python main.py schema

# production path: retries, business rules, decision, failure log
python main.py run examples/invoice_2.txt
```

## Test (no API keys needed)
```bash
pytest -q
```
Tests use a fake client with the same `responses.create` /
`responses.parse` interface and fixture responses in `tests/fixtures/`.

## Demo
```bash
python main.py compare examples/invoice_*.txt examples/broken/*.txt \
    examples/hard/*.txt
python main.py compare examples/hard/*.txt --runs 3
```
Prints the decision per document and approach (`*` = not the expected
decision from `examples/expected.json`; `A/R/A` = the runs disagreed) and
a table per approach: valid JSON, schema ok, rules ok, correct decision,
stable shape across runs (with `--runs` > 1), average latency and tokens.

## Benefits and drawbacks, each shown by a real run
| Approach | Benefit | Drawback | Command |
|---|---|---|---|
| prompt JSON | any model, no API feature, fewest tokens | keys change between runs when the prompt does not list them; nulls where numbers are needed; cut-off output is invalid JSON | `python main.py consistency examples/hard/invoice_ocr_scan.txt --approach prompt_minimal`; `python main.py cutoff examples/hard/invoice_long_lines.txt` |
| JSON mode | output parses as JSON when it completes | shape not enforced (Pydantic errors); the input must contain the word "JSON" (400); cut-off is still invalid | `python main.py consistency examples/hard/invoice_email_json_notes.txt --approach json_mode`; `python main.py json-word examples/invoice_1.txt`; `python main.py cutoff examples/hard/invoice_long_lines.txt --approach json_mode` |
| Structured Outputs | same keys and types every run | only a subset of JSON Schema (400 for a `dict` field); more input tokens; values can still be wrong | `python main.py consistency examples/hard/invoice_email_json_notes.txt --approach structured`; `python main.py schema-limit examples/invoice_1.txt`; `python main.py run examples/broken/invoice_bad_totals.txt` |
| function calling | the model chooses an action (save or flag for review) | a call is only a request: your code must validate and may refuse it; more moving parts | `python main.py act examples/broken/not_an_invoice.txt`; `python main.py extract examples/broken/invoice_bad_totals.txt --approach function_call` |
| Pydantic + rules | catches wrong totals and missing fields | can only reject or flag, after the call is paid | `python main.py run examples/broken/invoice_bad_totals.txt` |
| LangChain | switch method with one argument | hides the request; 24 extra packages | `python main.py extract examples/invoice_2.txt --approach langchain --method function_calling`; `python main.py langchain-request` |

Forced API error (shows SDK retries and the failure log):
```bash
OPENAI_TIMEOUT_S=0.01 OPENAI_MAX_RETRIES=1 python main.py run examples/invoice_1.txt
tail -n 3 logs/failed_extractions.jsonl
```

## Project structure
```
main.py                  CLI: extract | run | compare | schema + demos
approaches/              the four methods (+ LangChain), same signature
  prompt_json.py         JSON described in the prompt (+ minimal prompt)
  json_mode.py           text.format = json_object; Pydantic checks shape
  structured_outputs.py  responses.parse(text_format=Invoice)
  function_calling.py    strict save_invoice tool; validate, then execute
  function_choice.py     two tools, tool_choice=auto: save or flag
  langchain_structured.py  ChatOpenAI.with_structured_output(Invoice)
demos/                   benefit/drawback demos (real runs)
  shape.py               keys and JSON types of one raw output
  consistency.py         same file N times: same shape?
  limits.py              cut-off JSON, "JSON" word, strict schema limit
  compare.py             all approaches x files x runs, the table
  langchain_view.py      what LangChain sends; extra packages
models/invoice.py        Pydantic Invoice, Vendor, LineItem, TaxLine
validation/business_rules.py  checks a schema cannot express
core/config.py           settings from .env, one OpenAI client, logging
core/prompts.py          prompt text shared by all approaches
core/result.py           ExtractionResult + FailureKind
core/pipeline.py         extract_reliably: retry policy, decision, log
examples/                clean, broken/ and hard/ inputs, expected.json
tests/                   offline tests, fake client, fixtures
```

## How the pipeline treats failures
| Failure | Retry? | Decision |
|---|---|---|
| timeout, connection, 429, 5xx | SDK retries (`OPENAI_MAX_RETRIES`, backoff) | FAIL + log |
| 400 / 401 (config bug) | no | FAIL + log |
| incomplete: max_output_tokens | once, with 2x tokens | REVIEW |
| incomplete: content_filter, refusal | no | REJECT |
| invalid JSON / schema error | once | REVIEW |
| document_type = not_invoice | no | REJECT |
| business rule failed | no (same text, same numbers) | REVIEW |

Money is `Decimal` in Python (exact) and a plain JSON number in the schema;
validated JSON in `out/` writes money as strings with 2 decimals
(`"1156.00"`) so no precision is lost.

## Limitations and next steps
- Input is text; PDF/OCR parsing is out of scope.
- One provider (OpenAI); no async batching, UI or database.
- The review queue is the failure log file; connect it to a real queue.
- Prompt-injection defence is the system prompt plus business rules; a
  dedicated check for instructions inside documents is a next step.

## License
MIT
