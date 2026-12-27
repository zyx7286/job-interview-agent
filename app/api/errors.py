"""统一把框架默认的英文错误提示转成中文，并注册到 FastAPI 应用。"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

# 框架内置的英文 detail -> 中文
_DEFAULT_HTTP_DETAILS = {
    "Not Found": "接口不存在",
    "Method Not Allowed": "不支持该请求方法",
    "Internal Server Error": "服务器内部错误",
}

# Pydantic 校验错误类型 -> 中文模板
_VALIDATION_MESSAGES: dict[str, str] = {
    "missing": "缺少必填字段",
    "string_too_short": "长度不能少于 {min_length} 个字符",
    "string_too_long": "长度不能超过 {max_length} 个字符",
    "string_type": "必须是字符串",
    "int_parsing": "必须是整数",
    "int_type": "必须是整数",
    "float_parsing": "必须是数字",
    "bool_parsing": "必须是布尔值",
    "list_type": "必须是数组",
    "dict_type": "必须是对象",
    "json_invalid": "请求体不是合法的 JSON",
    "extra_forbidden": "包含不支持的字段",
}


def _field_name(loc: tuple[Any, ...]) -> str:
    parts = [str(x) for x in loc if x not in ("body", "query", "path", "header")]
    return ".".join(parts) if parts else "请求体"


def _translate_validation_error(err: dict[str, Any]) -> dict[str, str]:
    err_type = err.get("type", "")
    ctx = err.get("ctx") or {}
    if err_type == "json_invalid":
        # JSON 解析失败时 loc 里是字符位置数字，不是字段名
        return {"field": "请求体", "message": "请求体不是合法的 JSON"}
    template = _VALIDATION_MESSAGES.get(err_type)
    if template:
        try:
            message = template.format(**ctx)
        except (KeyError, IndexError):
            message = template
    else:
        # 未收录的校验类型，保留原始英文信息，避免丢失细节
        message = err.get("msg", "参数不合法")
    return {"field": _field_name(tuple(err.get("loc", ()))), "message": message}


async def _validation_exception_handler(_request: Request, exc: RequestValidationError):
    errors = [_translate_validation_error(e) for e in exc.errors()]
    detail = "；".join(f"{e['field']}：{e['message']}" for e in errors) or "请求参数不合法"
    return JSONResponse(status_code=422, content={"detail": detail, "errors": errors})


async def _http_exception_handler(_request: Request, exc: StarletteHTTPException):
    detail = exc.detail
    if isinstance(detail, str):
        detail = _DEFAULT_HTTP_DETAILS.get(detail, detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": detail},
        headers=getattr(exc, "headers", None),
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
