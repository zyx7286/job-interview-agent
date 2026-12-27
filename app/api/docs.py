"""纯中文接口文档页（替代默认的英文 Swagger UI）。"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(include_in_schema=False)

_DOCS_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>求职助手 Agent · 接口文档</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --line:#e4e7ec; --text:#1f2937; --muted:#6b7280; --primary:#2563eb; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: "Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif; background:var(--bg); color:var(--text); }
  header { background:#fff; border-bottom:1px solid var(--line); padding:20px 28px; }
  header h1 { margin:0 0 6px; font-size:22px; }
  header p { margin:0; color:var(--muted); font-size:14px; line-height:1.7; white-space:pre-line; }
  main { max-width: 980px; margin: 20px auto 60px; padding: 0 16px; }
  .tag-title { margin: 26px 0 10px; font-size: 17px; }
  .endpoint { background:var(--card); border:1px solid var(--line); border-radius:10px; margin-bottom:12px; overflow:hidden; }
  .ep-head { display:flex; align-items:center; gap:10px; padding:12px 16px; cursor:pointer; user-select:none; }
  .method { font-size:12px; font-weight:700; color:#fff; padding:3px 8px; border-radius:6px; letter-spacing:.5px; }
  .m-get { background:#0ea5e9; } .m-post { background:#16a34a; } .m-put { background:#d97706; }
  .m-patch { background:#d97706; } .m-delete { background:#dc2626; }
  .ep-summary { font-weight:600; }
  .ep-path { color:var(--muted); font-family: Consolas, monospace; font-size:13px; margin-left:auto; }
  .ep-body { display:none; border-top:1px solid var(--line); padding:14px 16px 18px; }
  .endpoint.open .ep-body { display:block; }
  .desc { color:var(--muted); font-size:14px; line-height:1.7; margin:0 0 12px; white-space:pre-line; }
  .field-row { margin:8px 0; }
  .field-row label { display:block; font-size:13px; margin-bottom:4px; font-weight:600; }
  .field-row label code { font-weight:400; color:var(--muted); margin-left:6px; }
  .field-desc { font-size:12px; color:var(--muted); font-weight:400; margin-left:6px; }
  input[type=text], input[type=file], textarea { width:100%; border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; font-family: Consolas, monospace; }
  textarea { min-height: 150px; resize: vertical; line-height:1.6; }
  .btn { background:var(--primary); color:#fff; border:none; border-radius:8px; padding:9px 18px; font-size:14px; cursor:pointer; }
  .btn:hover { opacity:.9; }
  .btn-light { background:#fff; color:var(--text); border:1px solid var(--line); }
  .actions { margin-top:12px; display:flex; gap:8px; align-items:center; }
  .result { margin-top:12px; border-radius:8px; padding:10px 12px; font-size:13px; display:none; }
  .result.ok { display:block; background:#ecfdf5; border:1px solid #a7f3d0; }
  .result.err { display:block; background:#fef2f2; border:1px solid #fecaca; }
  .result-title { font-weight:700; margin-bottom:6px; }
  .result pre { margin:0; white-space:pre-wrap; word-break:break-all; font-family: Consolas, monospace; font-size:12px; line-height:1.6; }
  .empty { color:var(--muted); font-size:14px; padding:10px 0; }
</style>
</head>
<body>
<header>
  <h1>求职助手 Agent · 接口文档</h1>
  <p id="api-desc">正在加载……</p>
</header>
<main id="app"></main>
<script>
(function () {
  const METHOD_NAMES = { get: "GET", post: "POST", put: "PUT", patch: "PATCH", delete: "DELETE", head: "HEAD", options: "OPTIONS" };
  const STATUS_NAMES = { 200: "成功", 201: "创建成功", 204: "操作成功", 400: "请求有误", 404: "资源不存在", 405: "不支持该请求方法", 422: "参数校验失败", 429: "请求过于频繁", 500: "服务器内部错误" };

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    if (attrs) for (const k in attrs) { if (k === "class") node.className = attrs[k]; else node.setAttribute(k, attrs[k]); }
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function resolveRef(spec, schema, depth) {
    depth = depth || 0;
    if (!schema || depth > 8) return {};
    if (schema.$ref) {
      const name = schema.$ref.split("/").pop();
      const target = (spec.components && spec.components.schemas || {})[name];
      return resolveRef(spec, target || {}, depth + 1);
    }
    if (schema.anyOf) {
      const first = schema.anyOf.find(function (s) { return !(s.type === "null"); }) || schema.anyOf[0];
      return resolveRef(spec, first, depth + 1);
    }
    if (schema.oneOf) return resolveRef(spec, schema.oneOf[0], depth + 1);
    if (schema.allOf) {
      const merged = { type: "object", properties: {}, required: [] };
      schema.allOf.forEach(function (s) {
        const r = resolveRef(spec, s, depth + 1);
        Object.assign(merged.properties, r.properties || {});
        (r.required || []).forEach(function (k) { merged.required.push(k); });
      });
      return merged;
    }
    return schema;
  }

  function exampleOf(spec, schema, depth) {
    depth = depth || 0;
    const s = resolveRef(spec, schema, depth);
    if (s.default !== undefined) return s.default;
    if (s.examples && s.examples.length) return s.examples[0];
    if (s.type === "array") return [];
    if (s.type === "object" || s.properties) {
      const obj = {};
      const props = s.properties || {};
      for (const key in props) obj[key] = exampleOf(spec, props[key], depth + 1);
      return obj;
    }
    if (s.type === "integer" || s.type === "number") return 0;
    if (s.type === "boolean") return false;
    return "";
  }

  function renderSchemaFields(spec, schema, container) {
    const s = resolveRef(spec, schema);
    const props = s.properties || {};
    const keys = Object.keys(props);
    if (!keys.length) return;
    keys.forEach(function (key) {
      const p = resolveRef(spec, props[key]);
      const row = el("div", { class: "field-row" });
      const label = el("label");
      label.appendChild(document.createTextNode(p.title || key));
      label.appendChild(el("code", null, key));
      if (p.description) label.appendChild(el("span", { class: "field-desc" }, p.description));
      row.appendChild(label);
      container.appendChild(row);
    });
  }

  function buildExampleFromBody(spec, body) {
    const content = body.content || {};
    const jsonPart = content["application/json"];
    if (jsonPart && jsonPart.schema) return JSON.stringify(exampleOf(spec, jsonPart.schema), null, 2);
    return "";
  }

  function renderEndpoint(spec, path, method, op, parent) {
    const card = el("div", { class: "endpoint" });
    const head = el("div", { class: "ep-head" });
    head.appendChild(el("span", { class: "method m-" + method }, METHOD_NAMES[method.toUpperCase()] || method.toUpperCase()));
    head.appendChild(el("span", { class: "ep-summary" }, op.summary || "（无标题）"));
    head.appendChild(el("span", { class: "ep-path" }, path));
    card.appendChild(head);

    const body = el("div", { class: "ep-body" });
    if (op.description) body.appendChild(el("p", { class: "desc" }, op.description));

    const inputs = { path: {}, query: {}, header: {} };

    (op.parameters || []).forEach(function (param) {
      const p = resolveRef(spec, param.schema || {});
      const row = el("div", { class: "field-row" });
      const label = el("label");
      label.appendChild(document.createTextNode(p.title || param.name));
      label.appendChild(el("code", null, param.name));
      if (p.description || param.description) label.appendChild(el("span", { class: "field-desc" }, p.description || param.description));
      row.appendChild(label);
      const input = el("input", { type: "text", placeholder: param.required ? "必填" : "选填" });
      row.appendChild(input);
      inputs[param.in] = inputs[param.in] || {};
      inputs[param.in][param.name] = input;
      body.appendChild(row);
    });

    let bodyTextarea = null;
    let bodyContentType = null;
    let fileInput = null;
    const reqBody = op.requestBody;
    if (reqBody) {
      const content = reqBody.content || {};
      if (content["application/json"]) {
        const row = el("div", { class: "field-row" });
        const label = el("label");
        label.appendChild(document.createTextNode("请求体"));
        label.appendChild(el("code", null, "JSON"));
        label.appendChild(el("span", { class: "field-desc" }, "请保持 JSON 格式，把内容填在引号内，换行写成 \\n"));
        row.appendChild(label);
        bodyTextarea = el("textarea");
        bodyTextarea.value = buildExampleFromBody(spec, reqBody);
        row.appendChild(bodyTextarea);
        body.appendChild(row);
        bodyContentType = "application/json";
        const schemaBox = el("div");
        renderSchemaFields(spec, content["application/json"].schema, schemaBox);
        body.appendChild(schemaBox);
      } else if (content["text/plain"]) {
        const row = el("div", { class: "field-row" });
        const label = el("label");
        label.appendChild(document.createTextNode("请求体"));
        label.appendChild(el("code", null, "纯文本"));
        label.appendChild(el("span", { class: "field-desc" }, "直接粘贴原文即可"));
        row.appendChild(label);
        bodyTextarea = el("textarea");
        row.appendChild(bodyTextarea);
        body.appendChild(row);
        bodyContentType = "text/plain; charset=utf-8";
      } else if (content["multipart/form-data"]) {
        const row = el("div", { class: "field-row" });
        const label = el("label");
        label.appendChild(document.createTextNode("上传文件"));
        label.appendChild(el("code", null, "file"));
        row.appendChild(label);
        fileInput = el("input", { type: "file" });
        row.appendChild(fileInput);
        body.appendChild(row);
        const schemaBox = el("div");
        renderSchemaFields(spec, content["multipart/form-data"].schema, schemaBox);
        body.appendChild(schemaBox);
      }
    }

    const actions = el("div", { class: "actions" });
    const sendBtn = el("button", { class: "btn" }, "发送请求");
    actions.appendChild(sendBtn);
    body.appendChild(actions);

    const result = el("div", { class: "result" });
    body.appendChild(result);
    card.appendChild(body);

    head.addEventListener("click", function () { card.classList.toggle("open"); });

    sendBtn.addEventListener("click", async function () {
      let url = path;
      for (const name in inputs.path) {
        url = url.replace("{" + name + "}", encodeURIComponent(inputs.path[name].value));
      }
      const query = [];
      for (const name in inputs.query) {
        if (inputs.query[name].value !== "") query.push(encodeURIComponent(name) + "=" + encodeURIComponent(inputs.query[name].value));
      }
      if (query.length) url += "?" + query.join("&");

      const init = { method: method.toUpperCase(), headers: {} };
      for (const name in inputs.header) {
        if (inputs.header[name].value !== "") init.headers[name] = inputs.header[name].value;
      }
      if (fileInput) {
        const fd = new FormData();
        if (fileInput.files.length) fd.append("file", fileInput.files[0]);
        init.body = fd;
      } else if (bodyTextarea) {
        init.headers["Content-Type"] = bodyContentType || "application/json";
        init.body = bodyTextarea.value;
      }

      result.className = "result";
      result.textContent = "请求中……";
      result.style.display = "block";
      try {
        const resp = await fetch(url, init);
        const text = await resp.text();
        let pretty = text;
        try { pretty = JSON.stringify(JSON.parse(text), null, 2); } catch (e) { /* 保持原文 */ }
        const statusName = STATUS_NAMES[resp.status] || (resp.ok ? "成功" : "请求失败");
        result.className = "result " + (resp.ok ? "ok" : "err");
        result.textContent = "";
        result.appendChild(el("div", { class: "result-title" }, "状态：" + resp.status + " " + statusName));
        result.appendChild(el("pre", null, pretty));
      } catch (e) {
        result.className = "result err";
        result.textContent = "";
        result.appendChild(el("div", { class: "result-title" }, "请求失败：无法连接后端服务"));
        result.appendChild(el("pre", null, String(e)));
      }
    });

    parent.appendChild(card);
  }

  function render(spec) {
    const appBox = document.getElementById("app");
    document.getElementById("api-desc").textContent = (spec.info && spec.info.description) || "";
    appBox.textContent = "";

    const groups = {};
    const order = [];
    Object.keys(spec.paths || {}).forEach(function (path) {
      const methods = spec.paths[path];
      Object.keys(methods).forEach(function (method) {
        if (!METHOD_NAMES[method.toLowerCase()]) return;
        const op = methods[method];
        const tag = (op.tags && op.tags[0]) || "默认";
        if (!groups[tag]) { groups[tag] = []; order.push(tag); }
        groups[tag].push({ path: path, method: method.toLowerCase(), op: op });
      });
    });

    if (!order.length) { appBox.appendChild(el("div", { class: "empty" }, "暂无接口")); return; }

    order.forEach(function (tag) {
      appBox.appendChild(el("h2", { class: "tag-title" }, tag));
      groups[tag].forEach(function (item) {
        renderEndpoint(spec, item.path, item.method, item.op, appBox);
      });
    });
  }

  fetch("/openapi.json")
    .then(function (r) { return r.json(); })
    .then(render)
    .catch(function (e) {
      document.getElementById("app").textContent = "接口文档加载失败：" + e;
    });
})();
</script>
</body>
</html>
"""


@router.get("/docs", response_class=HTMLResponse)
async def docs_page() -> HTMLResponse:
    """中文接口文档页：可展开接口说明并在线发送请求。"""
    return HTMLResponse(_DOCS_HTML)
