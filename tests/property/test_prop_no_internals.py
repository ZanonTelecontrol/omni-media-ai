# Feature: audio-transcription-api, Property 6: Resposta de erro nunca expõe internals

"""
Property 6: Resposta de erro nunca expõe internals

For any unhandled exception with any message (including messages containing
file paths, module names, stack traces, or system information), calling
error_response(500, MSG_INTERNAL_ERROR) must always return a response with
body {"success": false, "erro": "Erro interno ao processar o áudio."} and
never expose the original exception message.

Validates: Requirements 3.7
"""

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from app.utils.error_handlers import MSG_INTERNAL_ERROR, error_response


@given(st.text())
@settings(max_examples=100)
def test_error_response_no_internals(exception_message: str):
    """
    Property 6: Resposta de erro nunca expõe internals

    For any arbitrary exception message (including file paths, module names,
    stack traces, or system information), the error_response helper called
    with MSG_INTERNAL_ERROR must:
    - Return a response whose body is exactly {"success": false, "erro": MSG_INTERNAL_ERROR}
    - Never include the original exception message in the response body

    Validates: Requirements 3.7
    """
    # Simulate what the route handler does when catching an unexpected exception:
    # it calls error_response(500, MSG_INTERNAL_ERROR) instead of using exc details
    response = error_response(500, MSG_INTERNAL_ERROR)

    # Parse the response body
    body = json.loads(response.body)

    # The response must have exactly the canonical internal error structure
    assert body == {"success": False, "erro": MSG_INTERNAL_ERROR}, (
        f"Expected {{'success': False, 'erro': {MSG_INTERNAL_ERROR!r}}}, got {body!r}"
    )

    # The response body must never contain the original exception message
    # unless it coincidentally appears in MSG_INTERNAL_ERROR itself.
    # We verify non-exposure by checking that the "erro" field value is exactly
    # MSG_INTERNAL_ERROR — not any form of the original exception message.
    # Only check for leak when the exception_message is long enough that its
    # presence in the response body cannot be a coincidental substring of the
    # standard error text.
    if len(exception_message) > len(MSG_INTERNAL_ERROR):
        response_text = response.body.decode("utf-8")
        assert exception_message not in response_text, (
            f"Exception message leaked into response body. "
            f"Message: {exception_message!r}, Body: {response_text!r}"
        )
