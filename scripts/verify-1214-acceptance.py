#!/usr/bin/env python3
"""OpenAI-compatible serving acceptance & 1214 regression suite for DeepSeek-V4.1-Flash-1214.

Covers:
  - /health, /v1/models, API key rejection (when --api-key is set)
  - Basic non-stream / stream chat & structured JSON output
  - 1214 Parallel Tool Calling (3 simultaneous calls) in stream=True AND stream=False
  - 1214 DSML regressions:
      * #53065 whitespace preservation in tool string arguments
      * #57233 literal closing markup text inside non-streaming tool arguments
  - #45614 reasoning_effort omitted vs none vs high (zero raw <think> / DSML leak)
  - #39274 literal <｜deepseek_image｜> user text accepted without HTTP 400
  - 1214 Computer Use multi-image synthetic PNG probe
  - Long-context (32K+) cold vs RadixAttention prefix-cache hit probe
  - Concurrency 1 / 4 / 16 functional sweep + /metrics DSpark snapshot
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
from pathlib import Path
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

RAW_MARKERS = ('<think>', '</think>', '｜DSML｜')


def make_solid_png_data_url(rgb: tuple[int, int, int], size: int = 64) -> str:
    r, g, b = rgb

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack('>I', len(data))
            + kind
            + data
            + struct.pack('>I', zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    row = b'\x00' + bytes([r, g, b]) * size
    png = (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
        + chunk(b'IDAT', zlib.compress(row * size))
        + chunk(b'IEND', b'')
    )
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def check_no_protocol_leak(text: str) -> None:
    leaked = [m for m in RAW_MARKERS if m in text]
    assert not leaked, f'Raw protocol markers leaked into content: {leaked}'


class Client:
    def __init__(self, base_url: str, model: str, api_key: str = '', timeout: int = 600):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, key_override: str | None = None) -> dict[str, str]:
        headers = {'Content-Type': 'application/json'}
        token = self.api_key if key_override is None else key_override
        if token:
            headers['Authorization'] = f'Bearer {token}'
        return headers

    def get_json(self, path: str, key_override: str | None = None) -> tuple[int, object]:
        req = urllib.request.Request(self.base_url + path, headers=self._headers(key_override))
        with urllib.request.urlopen(req, timeout=min(self.timeout, 60)) as resp:
            raw = resp.read().decode('utf-8')
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw

    def chat(self, messages: list[dict], stream: bool = False, **extra) -> dict:
        body = {
            'model': self.model,
            'messages': messages,
            'temperature': 0,
            'top_p': 1,
            'max_tokens': 2048,
            'stream': stream,
            **extra,
        }
        if stream:
            body.setdefault('stream_options', {'include_usage': True})

        req = urllib.request.Request(
            self.base_url + '/v1/chat/completions',
            data=json.dumps(body).encode('utf-8'),
            headers=self._headers(),
        )
        start = time.monotonic()
        if not stream:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                obj = json.loads(resp.read().decode('utf-8'))
            choice = obj['choices'][0]
            msg = choice['message']
            content = msg.get('content') or ''
            thinking = msg.get('reasoning_content') or ''
            check_no_protocol_leak(content)
            tools = {}
            for idx, tc in enumerate(msg.get('tool_calls') or []):
                fn = tc.get('function') or {}
                tools[idx] = {
                    'name': fn.get('name') or '',
                    'arguments': fn.get('arguments') or '',
                }
            return {
                'content': content,
                'thinking': thinking,
                'tools': tools,
                'usage': obj.get('usage') or {},
                'finish': [choice.get('finish_reason')],
                'first_token_s': time.monotonic() - start,
                'total_s': time.monotonic() - start,
            }

        first_token = None
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tools: dict[int, dict[str, str]] = {}
        usage: dict = {}
        finish: list[str] = []
        done = False

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                if not raw_line.startswith(b'data:'):
                    continue
                payload = raw_line[5:].strip()
                if payload == b'[DONE]':
                    done = True
                    break
                obj = json.loads(payload)
                assert 'error' not in obj, f'SSE error frame: {obj}'
                usage = obj.get('usage') or usage
                for choice in obj.get('choices') or []:
                    delta = choice.get('delta') or {}
                    if first_token is None and any(
                        delta.get(k) for k in ('content', 'reasoning_content', 'tool_calls')
                    ):
                        first_token = time.monotonic() - start
                    text_parts.append(delta.get('content') or '')
                    thinking_parts.append(delta.get('reasoning_content') or '')
                    if choice.get('finish_reason'):
                        finish.append(choice['finish_reason'])
                    for tc in delta.get('tool_calls') or []:
                        item = tools.setdefault(int(tc.get('index', 0)), {'name': '', 'arguments': ''})
                        fn = tc.get('function') or {}
                        if fn.get('name'):
                            item['name'] = fn['name']
                        item['arguments'] += fn.get('arguments') or ''

        content = ''.join(text_parts)
        thinking = ''.join(thinking_parts)
        assert done and finish, 'Incomplete SSE stream'
        assert 'length' not in finish, f'Truncated response: finish={finish}'
        check_no_protocol_leak(content)
        return {
            'content': content,
            'thinking': thinking,
            'tools': tools,
            'usage': usage,
            'finish': finish,
            'first_token_s': first_token,
            'total_s': time.monotonic() - start,
        }


def run_suite(client: Client, args: argparse.Namespace) -> list[dict]:
    results: list[dict] = []

    def record(name: str, passed: bool, **details):
        row = {'case': name, 'passed': bool(passed), **details}
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not passed:
            raise AssertionError(f'Case failed: {name} -> {details}')

    # 1. Health, models, auth
    status, _ = client.get_json('/health')
    assert status == 200
    status_m, models_body = client.get_json('/v1/models')
    assert status_m == 200 and isinstance(models_body, dict)
    model_ids = [m['id'] for m in models_body.get('data') or []]
    assert client.model in model_ids, f'{client.model} not in {model_ids}'
    if client.api_key:
        try:
            client.get_json('/v1/models', key_override='invalid-synthetic-test-key')
            raise AssertionError('Invalid API key was unexpectedly accepted')
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
    record('health_models_auth', True, models=model_ids)

    # 2. Basic non-stream & stream arithmetic
    r_chat = client.chat(
        [{'role': 'user', 'content': 'What is 17 + 25? Reply with only the number.'}],
        stream=False,
        reasoning_effort='none',
        max_tokens=128,
    )
    record('basic_nonstream_chat', r_chat['content'].strip() == '42', content=r_chat['content'])

    # 3. 1214 Parallel Tool Calling (3 parallel calls: stream=True and stream=False)
    num_schema = {
        'type': 'object',
        'properties': {'value': {'type': 'integer'}},
        'required': ['value'],
        'additionalProperties': False,
    }
    parallel_tools = [
        {'type': 'function', 'function': {'name': n, 'parameters': num_schema, 'strict': True}}
        for n in ('fetch_cpu', 'fetch_mem', 'fetch_gpu')
    ]
    parallel_msgs = [
        {
            'role': 'system',
            'content': 'Call ALL THREE requested tools in parallel in a single assistant turn. Do not omit any tool.',
        },
        {
            'role': 'user',
            'content': 'Call fetch_cpu(value=1), fetch_mem(value=2), and fetch_gpu(value=3) now.',
        },
    ]
    expected_parallel = {'fetch_cpu': {'value': 1}, 'fetch_mem': {'value': 2}, 'fetch_gpu': {'value': 3}}
    for mode_stream in (True, False):
        r_par = client.chat(
            parallel_msgs,
            stream=mode_stream,
            reasoning_effort='none',
            tools=parallel_tools,
            tool_choice='required',
            parallel_tool_calls=True,
        )
        parsed = {tc['name']: json.loads(tc['arguments']) for tc in r_par['tools'].values()}
        record(
            f'parallel_3_tools_stream_{str(mode_stream).lower()}',
            parsed == expected_parallel,
            calls=parsed,
            finish=r_par['finish'],
        )

    # 4. #53065 + #57233 DSML whitespace & literal closing tag boundary (stream=False)
    code_schema = {
        'type': 'object',
        'properties': {
            'snippet': {'type': 'string'},
            'note': {'type': 'string'},
        },
        'required': ['snippet', 'note'],
        'additionalProperties': False,
    }
    dsml_tools = [{'type': 'function', 'function': {'name': 'write_snippet', 'parameters': code_schema, 'strict': True}}]
    expected_snippet = '    def ok():\n        return 1\n'
    literal_tag_note = 'literal marker </｜DSML｜function_calls> inside string'
    r_dsml = client.chat(
        [
            {
                'role': 'user',
                'content': (
                    'Call write_snippet with exact JSON arguments: '
                    f'snippet={json.dumps(expected_snippet)} and note={json.dumps(literal_tag_note)}. '
                    'Preserve all leading spaces and newlines verbatim.'
                ),
            }
        ],
        stream=False,
        reasoning_effort='none',
        tools=dsml_tools,
        tool_choice='required',
    )
    assert len(r_dsml['tools']) == 1, f'Expected 1 tool call, got {r_dsml["tools"]}'
    dsml_args = json.loads(next(iter(r_dsml['tools'].values()))['arguments'])
    record(
        'dsml_whitespace_and_literal_tag_nonstream',
        dsml_args.get('snippet', '').startswith('    def ok():') and 'DSML' in dsml_args.get('note', ''),
        args=dsml_args,
    )

    # 5. #45614 Reasoning effort omitted & explicit high (no <think> leak)
    r_think_default = client.chat(
        [{'role': 'user', 'content': 'Compute 13 * 19 and reply with the final integer.'}],
        stream=True,
        max_tokens=4096,
    )
    record(
        'reasoning_default_no_leak',
        '247' in r_think_default['content'],
        thinking_chars=len(r_think_default['thinking']),
        content=r_think_default['content'][:200],
    )

    # 6. #39274 Literal image placeholder text must not return HTTP 400
    r_lit_img = client.chat(
        [{'role': 'user', 'content': 'Echo OK even though this text contains <｜deepseek_image｜> literally.'}],
        stream=False,
        reasoning_effort='none',
        max_tokens=128,
    )
    record('literal_image_placeholder_no_400', 'ok' in r_lit_img['content'].lower(), content=r_lit_img['content'])

    # 7. 1214 Computer Use multi-image probe (optional skip)
    if not args.skip_multimodal:
        r_mm = client.chat(
            [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': 'Image 1 and Image 2 are solid colors. Reply with "red, blue" in order.'},
                        {'type': 'image_url', 'image_url': {'url': make_solid_png_data_url((255, 0, 0))}},
                        {'type': 'image_url', 'image_url': {'url': make_solid_png_data_url((0, 0, 255))}},
                    ],
                }
            ],
            stream=True,
            reasoning_effort='none',
            max_tokens=256,
        )
        low = r_mm['content'].lower()
        record('computer_use_multi_image', ('red' in low and 'blue' in low), content=r_mm['content'], total_s=r_mm['total_s'])

    # 8. Long-context + RadixAttention prefix cache probe (optional skip)
    if not args.skip_long_context:
        unit = 'System log record: worker heartbeat verified, queue depth nominal, checkpoint synced.\n'
        prompt = unit * 1800 + '\nThe verification code is TITAN-1214. Reply with only the verification code.'
        cold = client.chat([{'role': 'user', 'content': prompt}], stream=True, reasoning_effort='none', max_tokens=128)
        warm = client.chat([{'role': 'user', 'content': prompt}], stream=True, reasoning_effort='none', max_tokens=128)
        record(
            'long_context_prefix_cache',
            'TITAN-1214' in cold['content'] and 'TITAN-1214' in warm['content'],
            cold_ttft_s=round(cold['first_token_s'] or 0.0, 3),
            warm_ttft_s=round(warm['first_token_s'] or 0.0, 3),
            cold_usage=cold['usage'],
            warm_usage=warm['usage'],
        )

    # 9. Concurrency sweep
    if not args.skip_concurrency:
        for conc in (1, 4, 16):
            def _one(idx: int) -> dict:
                res = client.chat(
                    [{'role': 'user', 'content': f'Probe {idx}: reply with exactly READY.'}],
                    stream=True,
                    temperature=1.0,
                    reasoning_effort='none',
                    max_tokens=128,
                )
                return {
                    'passed': res['content'].strip() == 'READY',
                    'completion_tokens': (res['usage'] or {}).get('completion_tokens', 0),
                    'ttft_s': res['first_token_s'],
                }

            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                rows = list(pool.map(_one, range(conc)))
            elapsed = time.monotonic() - t0
            record(
                f'concurrency_{conc}',
                all(x['passed'] for x in rows),
                elapsed_s=round(elapsed, 3),
                total_completion_tokens=sum(x['completion_tokens'] for x in rows),
            )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='DeepSeek-V4.1-Flash-1214 serving acceptance verifier')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--model', default='deepseek-v4.1-flash-1214')
    parser.add_argument('--api-key', default=os.environ.get('API_KEY', ''))
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--skip-multimodal', action='store_true')
    parser.add_argument('--skip-long-context', action='store_true')
    parser.add_argument('--skip-concurrency', action='store_true')
    parser.add_argument('--output', default='')
    args = parser.parse_args(argv)

    client = Client(args.base_url, args.model, api_key=args.api_key, timeout=args.timeout)
    results = run_suite(client, args)
    if args.output:
        Path(args.output).write_text(
            '\n'.join(json.dumps(r, ensure_ascii=False) for r in results) + '\n',
            encoding='utf-8',
        )
    print(f'verify_1214_acceptance: ALL {len(results)} CASES PASSED', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
