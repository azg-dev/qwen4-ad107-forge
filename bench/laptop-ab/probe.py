"""Generate benign cases and measure one request to an already-running loopback server."""
import argparse
import hashlib
import http.client
import json
import math
import re
import time
from pathlib import Path

LIMIT = 2 * 1024 * 1024
WORDS = 'birch copper cedar frost ember orbit spruce kettle violet reed amber slate tide linen basalt marble meadow hazel'.split()


def case(kind, rows, depth, trial):
    if kind not in {'recall', 'speed'} or not (1 <= rows <= 20000 and 0 <= depth <= 100 and 1 <= trial <= 1000):
        raise ValueError('case out of bounds')
    lines = []
    token = hashlib.sha256(f'{rows}:{depth}:{trial}'.encode()).hexdigest()[:12].upper()
    for i in range(rows):
        b = hashlib.sha256(f'{trial}:{i}'.encode()).digest()
        a, c, d = [WORDS[x % len(WORDS)] for x in b[:3]]
        lines.append(f'Record {i:06}: crate {a} contains {b[3]+1} {c} tags; inspection station {d}; batch {b[4:8].hex()}.')
    idx = round(rows * depth / 100)
    lines.insert(0, f'Synthetic inventory case {trial}/{rows}/{depth}. Records follow.')
    if kind == 'recall':
        lines.insert(1 + idx, f'Special audit entry: label QC-RETENTION has code {token}.')
        lines.append('What is the code for QC-RETENTION? Reply with only the code, no label or punctuation.')
    else:
        lines.append('Write a detailed 450-word inventory narrative using several records, then suggest routine checks. Plain prose only.')
    return '\n'.join(lines), token if kind == 'recall' else None


def count(obj, key):
    value = obj.get(key)
    return value if type(value) is int and value >= 0 else None


def capture(stream, clock, start, expected):
    chunks, timings, usage = [], {}, {}
    size = 0
    first = last = None
    reason = None
    done = False
    while True:
        if clock() - start > 900:
            raise TimeoutError('stream exceeded 900-second limit')
        line = stream.readline(65537)
        if not line:
            break
        size += len(line)
        if len(line) > 65536 or size > LIMIT:
            raise ValueError('stream exceeded size limit')
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            done = True
            break
        obj = json.loads(data)
        if not isinstance(obj, dict) or 'error' in obj:
            raise ValueError('engine reported a streaming error')
        if isinstance(obj.get('usage'), dict):
            usage = obj['usage']
        if isinstance(obj.get('timings'), dict):
            timings = {k: v for k, v in obj['timings'].items()
                       if type(v) in (int, float) and math.isfinite(v)}
        for item in obj.get('choices', []):
            reason = item.get('finish_reason') or reason
            delta = item.get('delta', {})
            text = delta.get('content')
            if isinstance(text, str) and text:
                chunks.append(text)
                last = clock() - start
                if first is None:
                    first = last
    if not done or not reason:
        raise ValueError('incomplete SSE response: missing finish reason or DONE')
    output = ''.join(chunks)
    return {'finish_reason': reason, 'actual_prompt_tokens': count(usage, 'prompt_tokens'),
            'actual_completion_tokens': count(usage, 'completion_tokens'),
            'first_visible_text_s': first, 'last_visible_text_s': last,
            'elapsed_s': clock() - start, 'server_timings': timings,
            'recall_exact': output.strip() == expected if expected is not None else None,
            'visible_output': output}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=['recall', 'speed'])
    p.add_argument('--rows', type=int, required=True)
    p.add_argument('--depth', type=int, default=50)
    p.add_argument('--trial', type=int, default=1)
    p.add_argument('--engine', choices=['polystrata', 'basalt-ada'], required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not (1 <= args.port <= 65535 and re.fullmatch(r'[a-zA-Z0-9_.:/ -]{1,120}', args.model)):
        p.error('bad port or model identifier')
    prompt, expected = case(args.kind, args.rows, args.depth, args.trial)
    body = json.dumps({'model': args.model, 'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0, 'reasoning_effort': 'off', 'stream': True,
        'stream_options': {'include_usage': True}, 'max_tokens': 24 if expected else 256}).encode()
    # No proxies, redirects, arbitrary hosts, auth, tool schemas or execution of model text.
    with args.out.open('x', encoding='utf-8') as f:
        conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=120)
        start = time.monotonic()
        result = {'engine': args.engine, 'kind': args.kind, 'rows': args.rows, 'depth': args.depth,
                  'trial': args.trial, 'user_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                  'expected': expected, 'status': 'failed'}
        try:
            conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
            with conn.getresponse() as resp:
                if resp.status != 200 or 'text/event-stream' not in resp.getheader('Content-Type', ''):
                    raise ValueError(f'expected SSE HTTP 200, got HTTP {resp.status}')
                result.update(capture(resp, time.monotonic, start, expected))
                result['status'] = 'complete'
        except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException) as exc:
            result['error'] = str(exc)
        finally:
            conn.close()
            json.dump(result, f, indent=2, ensure_ascii=True, allow_nan=False)
            f.write('\n')
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
