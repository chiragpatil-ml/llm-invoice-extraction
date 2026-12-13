# Test fixtures

Model outputs used by the offline tests. They follow the documented
Responses API shapes (message text, refusal, incomplete, function_call).
They are hand-written examples of typical failures, labelled "fixture" in
the tests, not live API output.

| File | Used as | Shows |
|---|---|---|
| invoice_1.json, invoice_2.json | good model output | a valid Invoice |
| bad_totals.json | good shape, wrong numbers | business rule failure |
| not_invoice.json | meeting notes | document_type = not_invoice |
| json_mode_wrong_shape.json | JSON mode output | valid JSON, wrong fields/types |
| prompt_fenced.txt | prompt-only output | Markdown fences and prose around JSON |
| prompt_invalid_json.txt | prompt-only output | comment + trailing comma = invalid JSON |
