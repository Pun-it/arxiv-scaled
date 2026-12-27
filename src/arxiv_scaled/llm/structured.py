import json
import re
from collections.abc import Callable

from pydantic import ValidationError

from arxiv_scaled.core.errors import LLMOutputError
from arxiv_scaled.core.models import LLMRequest, Message
from arxiv_scaled.core.ports import SchemaT

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_json(text: str, schema: type[SchemaT]) -> SchemaT:
    body = _FENCE.sub("", text.strip())
    # Small models often put prose around the object.
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The reply holds no JSON object.")
    return schema.model_validate(json.loads(body[start : end + 1]))


def complete_structured(
    complete: Callable[[LLMRequest, Callable[[str], bool]], str],
    request: LLMRequest,
    schema: type[SchemaT],
) -> SchemaT:
    def fits(text: str) -> bool:
        try:
            parse_json(text, schema)
        except (ValueError, ValidationError):
            return False
        return True

    instruction = (
        "Reply with one JSON object only. It must fit this JSON schema:\n"
        f"{json.dumps(schema.model_json_schema())}"
    )
    first = request.model_copy(
        update={"messages": (Message(role="system", content=instruction), *request.messages)}
    )
    text = complete(first, fits)
    try:
        return parse_json(text, schema)
    except (ValueError, ValidationError) as error:
        repair = first.model_copy(
            update={
                "messages": (
                    *first.messages,
                    Message(role="assistant", content=text[:4000]),
                    Message(
                        role="user",
                        content=f"That reply is not valid: {str(error)[:500]}\n"
                        "Send the corrected JSON object only.",
                    ),
                )
            }
        )
    try:
        return parse_json(complete(repair, fits), schema)
    except (ValueError, ValidationError) as error:
        raise LLMOutputError(
            f"The model did not return valid {schema.__name__} JSON after one repair attempt.",
            "Use a stronger model, or set ARXIV_SCALED_LLM__PROVIDER=none.",
        ) from error
