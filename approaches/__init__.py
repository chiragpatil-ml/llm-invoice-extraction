"""Registry: approach name -> extract(client, text, max_tokens)."""

from approaches import (
    function_calling,
    json_mode,
    langchain_structured,
    prompt_json,
    structured_outputs,
)

APPROACHES = {
    prompt_json.NAME: prompt_json.extract,
    prompt_json.MINIMAL_NAME: prompt_json.extract_minimal,
    json_mode.NAME: json_mode.extract,
    structured_outputs.NAME: structured_outputs.extract,
    function_calling.NAME: function_calling.extract,
    langchain_structured.NAME: langchain_structured.extract,
}

# The four OpenAI methods compared side by side in `main.py compare`.
COMPARED = ["prompt_json", "json_mode", "structured", "function_call"]
