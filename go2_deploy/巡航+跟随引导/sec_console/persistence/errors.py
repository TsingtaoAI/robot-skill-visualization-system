"""Storage errors and archive identifiers shared by the compatibility facade."""

import re


class ApiError(Exception):
    """Preserve the status/code/message contract used by existing HTTP handlers."""

    def __init__(self, status, code, message):
        self.status = status
        self.code = code
        super().__init__(message)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
        raise ApiError(400, "invalid_id", "无效的记录编号")
    return value
