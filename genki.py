#!/usr/bin/env python3
"""GEN-KI Open: reproducible local model evaluation (Python standard library)."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request, HTTPRedirectHandler
from urllib.error import URLError


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Direct loopback requests only; no proxy, external network or paid API.
OPENER = build_opener(ProxyHandler({}), NoRedirect())
MAX_RESPONSE = 1_000_000


def load_cases(path):
    cases = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('Cases must be a non-empty JSON array')
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) != {'id', 'prompt', 'expected'}:
            raise ValueError('Each case requires exactly id, prompt, expected')
        if any(not isinstance(case[k], str) or not case[k].strip() for k in case):
            raise ValueError('All case fields must be non-empty strings')
        if case['id'] in ids:
            raise ValueError('Duplicate case id: ' + case['id'])
        ids.add(case['id'])
    return cases


def generate(model, prompt, *, port=11434, timeout=60):
    if not 1 <= port <= 65535:
        raise ValueError('Invalid port')
    payload = {'model': model, 'prompt': prompt, 'stream': False,
               'options': {'temperature': 0, 'seed': 42}}
    req = Request(f'http://127.0.0.1:{port}/api/generate',
                  data=json.dumps(payload).encode('utf-8'),
                  headers={'Content-Type': 'application/json'}, method='POST')
    with OPENER.open(req, timeout=timeout) as response:
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError('Response exceeds limit')
    body = json.loads(raw)
    if not isinstance(body, dict) or body.get('done') is not True:
        raise ValueError('Incomplete model response')
    value = body.get('response')
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Missing model response text')
    return value


def evaluate(cases, models, runner):
    """Independently grade each returned answer; agreement is not correctness."""
    if not models or any(not isinstance(m, str) or not m.strip() for m in models) or len(set(models)) != len(models):
        raise ValueError('Supply distinct non-empty model tags')
    rows = []
    for case in cases:
        for model in models:
            row = {'case_id': case['id'], 'model': model}
            try:
                value = runner(model, case['prompt'])
                if not isinstance(value, str) or not value.strip():
                    raise ValueError('Missing response text')
                row.update(status='pass' if value.strip() == case['expected'].strip() else 'fail')
            except (OSError, URLError, ValueError, TimeoutError, TypeError) as exc:
                row.update(status='error', error_type=type(exc).__name__)
            rows.append(row)
    counts = {status: sum(r['status'] == status for r in rows) for status in ('pass', 'fail', 'error')}
    return {'format_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'cases': len(cases), 'models': models, 'expected_runs': len(cases)*len(models),
            'results': rows, 'counts': counts,
            'all_passed': counts['pass'] == len(cases)*len(models)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True, help='JSON test cases')
    parser.add_argument('--model', action='append', required=True, help='Local Ollama tag; repeat for comparison')
    parser.add_argument('--port', type=int, default=11434)
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--report', type=Path, help='Optional local JSON report; existing files are not overwritten')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 < args.timeout <= 3600:
        parser.error('Invalid port or timeout')
    try:
        cases = load_cases(args.cases)
        report = evaluate(cases, args.model, lambda m, p: generate(m, p, port=args.port, timeout=args.timeout))
        rendered = json.dumps(report, indent=2)
        if args.report:
            with args.report.open('x', encoding='utf-8') as file:
                file.write(rendered + '\n')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(rendered)
    return 0 if report['all_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
