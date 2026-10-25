import contextvars
from typing import Optional

current_call_sink: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "current_call_sink", default=None
)
