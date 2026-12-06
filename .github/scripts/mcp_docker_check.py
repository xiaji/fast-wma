"""Check `wma mcp` over Streamable HTTP in a real Docker container (no GPU, no atlas).

Usage: python .github/scripts/mcp_docker_check.py IMAGE
Needs the docker CLI and the MCP client SDK (pip install 'mcp>=1.27.1,<2').
The token goes to the container through a mode-600 --env-file, never on a command line.

A. The documented setup (doc/mcp.md, Container): -p 127.0.0.1:8765:8765, server on
   0.0.0.0 inside the container, --allowed-host '127.0.0.1:*' 'localhost:*'.
   401 without and with a wrong token; initialize and the tools; wma_doctor (with
   the image's job store);
   wma_list_tractograms inside the root; a path outside the roots refused; a wrong
   Host header (421) and a browser Origin (403) refused; `docker stop` (SIGTERM to
   PID 1) ends with exit code 0 and a clean uvicorn shutdown.
B. -p 0.0.0.0:8766:8765 with only --allowed-host <host-ip>:8766: a client that
   connects to <host-ip>:8766 works; Host 127.0.0.1:8766 is refused (421).
C. --host 0.0.0.0 without a token refuses to start (exit code 2).
"""
import asyncio
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

TOOLS = {'wma_doctor', 'wma_detect_atlas', 'wma_list_tractograms', 'wma_inspect_tractogram',
         'wma_parcellate_subject', 'wma_job_status', 'wma_list_jobs', 'wma_read_qc',
         'wma_cancel_job', 'wma_clear_pipeline_cache', 'wma_list_atlas_tracts',
         'wma_inspect_transform', 'wma_compare_qc', 'wma_parcellate_batch',
         'wma_harden_transform', 'wma_wait_job'}
INIT = {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {
    'protocolVersion': '2025-06-18', 'capabilities': {},
    'clientInfo': {'name': 'mcp-docker-check', 'version': '0'}}}
HEADERS = {'Accept': 'application/json, text/event-stream', 'Content-Type': 'application/json'}
FAILURES = []


def expect(ok, what):
    print(('PASS  ' if ok else 'FAIL  ') + what, flush=True)
    if not ok:
        FAILURES.append(what)


def docker(*args, check=True):
    return subprocess.run(['docker', *args], check=check, text=True, capture_output=True)


def logs(name):
    out = docker('logs', name, check=False)
    return out.stdout + out.stderr


def host_ip():
    """The host's primary IPv4 address (a UDP connect sends no packet)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(('192.0.2.1', 9))
        return s.getsockname()[0]


def start(name, image, publish, env_file, data_dir, *server_args):
    docker('rm', '-f', name, check=False)
    docker('run', '-d', '--name', name, '-p', publish, '--env-file', env_file,
           '-v', f'{data_dir}:/data:ro', image,
           'mcp', '--transport', 'streamable-http', '--host', '0.0.0.0', '--port', '8765',
           '--allowed-root', '/data', *server_args)


def post(url, token=None, **headers):
    """Status code of a raw initialize request."""
    h = dict(HEADERS, **headers)
    if token:
        h['Authorization'] = f'Bearer {token}'
    return httpx.post(url, json=INIT, headers=h, timeout=10).status_code


def wait_ready(name, url, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return post(url)
        except httpx.TransportError:
            time.sleep(1)
    print(logs(name))
    raise SystemExit(f'{name}: server did not answer at {url} within {timeout} s')


def tool_json(result):
    text = result.content[0].text if result.content else ''
    return {'__error__': text} if result.isError else json.loads(text)


async def session(url, token, full=True):
    report = {}
    async with streamablehttp_client(url, headers={'Authorization': f'Bearer {token}'}) as (r, w, _):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            report['server'] = f'{init.serverInfo.name} {init.serverInfo.version}'
            report['tools'] = {t.name for t in (await s.list_tools()).tools}
            if full:
                report['doctor'] = tool_json(await s.call_tool('wma_doctor', {}))
                report['listing'] = tool_json(await s.call_tool(
                    'wma_list_tractograms', {'directory': '/data'}))
                report['outside'] = tool_json(await s.call_tool(
                    'wma_inspect_tractogram', {'path': '/etc/hostname'}))
    return report


def part_a(image, token, env_file, data_dir):
    name, url = 'wma-mcp-a', 'http://127.0.0.1:8765/mcp'
    start(name, image, '127.0.0.1:8765:8765', env_file, data_dir,
          '--allowed-host', '127.0.0.1:*', '--allowed-host', 'localhost:*')
    expect(wait_ready(name, url) == 401, 'A: no token -> 401')
    expect(post(url, 'wrong-token') == 401, 'A: wrong token -> 401')
    rep = asyncio.run(session(url, token))
    print('     server:', rep['server'])
    expect(rep['tools'] == TOOLS, f"A: {len(TOOLS)} tools listed ({len(rep['tools'])})")
    srv = rep['doctor'].get('mcp_server') or {}
    expect(srv.get('transport') == 'streamable-http' and srv.get('allowed_roots') == 1,
           f'A: wma_doctor mcp_server block {srv}')
    store = srv.get('job_store') or {}
    expect(store.get('path') == '/tmp/wma-cache/mcp-jobs.json' and store.get('persistent') is True,
           f'A: job store from the image ENV is persistent: {store}')
    names = [f.get('filename') for f in rep['listing'].get('files', [])]
    expect(names == ['sub-01.vtk'], f'A: wma_list_tractograms /data -> {names}')
    err = rep['outside'].get('__error__', 'NOT REFUSED')
    expect('outside the allowed roots' in err, f'A: /etc/hostname refused: {err[:100]}')
    expect(post(url, token, Host='evil.example:8765') == 421, 'A: wrong Host header -> 421')
    expect(post(url, token, Origin='http://evil.example') == 403, 'A: browser Origin -> 403')
    t0 = time.monotonic()
    docker('stop', '-t', '30', name)
    took = time.monotonic() - t0
    code = docker('inspect', '-f', '{{.State.ExitCode}}', name).stdout.strip()
    text = logs(name)
    expect(code == '0' and took < 20, f'A: docker stop -> exit code {code} after {took:.1f} s')
    expect('Application shutdown complete' in text, 'A: clean uvicorn shutdown in the log')
    docker('rm', '-f', name, check=False)


def part_b(image, token, env_file, data_dir):
    ip = host_ip()
    name, url = 'wma-mcp-b', f'http://{ip}:8766/mcp'
    start(name, image, '0.0.0.0:8766:8765', env_file, data_dir, '--allowed-host', f'{ip}:8766')
    expect(wait_ready(name, url) == 401, f'B: {ip}:8766 reachable, no token -> 401')
    rep = asyncio.run(session(url, token, full=False))
    expect(rep['tools'] == TOOLS, f'B: client on {ip}:8766 lists the {len(TOOLS)} tools')
    expect(post('http://127.0.0.1:8766/mcp', token) == 421,
           'B: Host 127.0.0.1:8766 not in --allowed-host -> 421')
    docker('rm', '-f', name, check=False)


def part_c(image):
    out = docker('run', '--rm', image, 'mcp', '--transport', 'streamable-http',
                 '--host', '0.0.0.0', '--allowed-root', '/tmp', check=False)
    expect(out.returncode == 2 and 'Refusing to listen' in out.stderr,
           f'C: 0.0.0.0 without a token -> exit code {out.returncode}')


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    image = sys.argv[1]
    tmp = tempfile.mkdtemp(prefix='wma-mcp-check-')
    try:
        token = secrets.token_urlsafe(32)
        env_file = os.path.join(tmp, 'token.env')
        fd = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as f:
            f.write(f'WMA_MCP_AUTH_TOKEN={token}\n')
        data_dir = os.path.join(tmp, 'data')
        os.mkdir(data_dir)
        open(os.path.join(data_dir, 'sub-01.vtk'), 'w').close()
        os.chmod(tmp, 0o755)
        for label, name, run in (('A', 'wma-mcp-a', lambda: part_a(image, token, env_file, data_dir)),
                                 ('B', 'wma-mcp-b', lambda: part_b(image, token, env_file, data_dir)),
                                 ('C', None, lambda: part_c(image))):
            try:
                run()
            except Exception as exc:  # report, show the server log, go on with the next part
                expect(False, f'{label}: {type(exc).__name__}: {exc}')
                if name:
                    print(logs(name)[-4000:])
    finally:
        for name in ('wma-mcp-a', 'wma-mcp-b'):
            docker('rm', '-f', name, check=False)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f'{len(FAILURES)} failed' if FAILURES else 'all checks passed')
    return 1 if FAILURES else 0


if __name__ == '__main__':
    sys.exit(main())
