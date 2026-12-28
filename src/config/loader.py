"""Configuration loading with PyYAML support and a safe stdlib YAML subset fallback."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
    _HAS_YAML = True
except ImportError:
    yaml = None
    _HAS_YAML = False


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val == "" or val.lower() in {"null", "~", "none"}:
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return ast.literal_eval(val)
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return _split_inline_list(inner)
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in _split_top_level(inner, ","):
            k, v = part.split(":", 1)
            out[str(_parse_scalar(k))] = _parse_scalar(v)
        return out
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    for ch in text:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == sep and depth == 0:
                parts.append("".join(buf))
                buf = []
                continue
        buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _split_inline_list(inner: str) -> list[Any]:
    return [_parse_scalar(part) for part in _split_top_level(inner, ",")]


def _fallback_parse_yaml(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML parser for project configs when PyYAML is absent."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    def parse_block(index: int, expected_indent: int) -> tuple[Any, int]:
        if index >= len(tokens):
            return {}, index
        if tokens[index][1].startswith("- "):
            items: list[Any] = []
            while index < len(tokens):
                indent, content = tokens[index]
                if indent < expected_indent:
                    break
                if indent > expected_indent or not content.startswith("- "):
                    break
                item_str = content[2:].strip()
                if ":" in item_str and not (
                    item_str.startswith('"') or item_str.startswith("'") or item_str.startswith("[")
                ):
                    key, val = item_str.split(":", 1)
                    d: dict[str, Any] = {key.strip(): _parse_scalar(val)}
                    index += 1
                    if index < len(tokens) and tokens[index][0] > indent:
                        nested, index = parse_block(index, tokens[index][0])
                        if isinstance(nested, dict):
                            d.update(nested)
                    items.append(d)
                else:
                    items.append(_parse_scalar(item_str))
                    index += 1
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(tokens):
            indent, content = tokens[index]
            if indent < expected_indent:
                break
            if indent > expected_indent:
                break
            if ":" not in content:
                raise ValueError(f"Invalid YAML line: {content}")
            key, val = content.split(":", 1)
            key = key.strip().strip('"').strip("'")
            val = val.strip()
            index += 1
            if val == "":
                if index < len(tokens) and tokens[index][0] > indent:
                    nested, index = parse_block(index, tokens[index][0])
                    mapping[key] = nested
                else:
                    mapping[key] = None
            else:
                mapping[key] = _parse_scalar(val)
        return mapping, index

    parsed, _ = parse_block(0, tokens[0][0] if tokens else 0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML config must be a mapping.")
    return parsed


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if _HAS_YAML:
        data = yaml.safe_load(text)
        return dict(data or {})
    return _fallback_parse_yaml(text)


def load_all_configs(configs_dir: str | Path = "configs") -> dict[str, dict[str, Any]]:
    base = Path(configs_dir)
    return {
        name: load_yaml_file(base / f"{name}.yaml")
        for name in ("system", "models", "datasets", "thresholds")
        if (base / f"{name}.yaml").exists()
    }
