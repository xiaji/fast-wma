#!/usr/bin/env python3
"""Resumable download of a public ghcr.io image into an OCI image layout directory.

Use it where a one-shot pull (``docker pull``, ``apptainer build docker://...``)
keeps failing on a slow or unstable link: those restart a multi-GB layer from
zero after each dropped connection. This script resumes instead:

* Each attempt gets a fresh anonymous token and a fresh signed blob URL, then
  continues the partial file with ``curl -C -``.
* Each blob is checked against its sha256 before it is kept.
* A rerun skips the blobs that are already complete.

Then build from the layout, for example with Apptainer (see doc/mcp.md,
"Apptainer (no root)")::

    python3 scripts/oci_fetch.py ghcr.io/xiaji/fast-wma:cu124 /scratch/oci-cu124
    apptainer build --sandbox wma-sb oci:/scratch/oci-cu124

Needs Python 3 (standard library only) and the ``curl`` executable. Only public
images on ghcr.io are supported (anonymous pull token).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

REGISTRY = 'ghcr.io'
INDEX_TYPES = ('application/vnd.oci.image.index.v1+json',
               'application/vnd.docker.distribution.manifest.list.v2+json')
MANIFEST_TYPES = ('application/vnd.oci.image.manifest.v1+json',
                  'application/vnd.docker.distribution.manifest.v2+json')
# curl exit codes worth a retry: host/connect/partial/timeout/TLS/empty/send/recv/HTTP2
TRANSIENT_CURL = (6, 7, 18, 28, 35, 52, 55, 56, 92)
_DIGEST_RE = re.compile(r'^sha256:[0-9a-f]{64}$')


def validate_digest(digest):
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise ValueError(f'invalid sha256 digest: {digest!r}')
    return digest


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def parse_ref(ref):
    """'ghcr.io/owner/name:tag' -> ('owner/name', 'tag')."""
    if not ref.startswith(REGISTRY + '/'):
        sys.exit(f'only {REGISTRY} images are supported: {ref}')
    path = ref[len(REGISTRY) + 1:]
    if '@' in path:
        sys.exit('pass a tag, not a digest')
    repo, _, tag = path.rpartition(':')
    if not repo or '/' in tag:
        repo, tag = path, 'latest'
    return repo, tag


def curl(*args):
    return subprocess.run(['curl', '--http1.1', '-sS', '--connect-timeout', '20', *args],
                          capture_output=True)


class Registry:
    def __init__(self, repo):
        self.repo = repo

    def token(self, tries=10):
        # ghcr sometimes answers 403 for a while after a dropped transfer: back off and retry.
        for attempt in range(1, tries + 1):
            r = curl('-f', '-m', '30',
                     f'https://{REGISTRY}/token?scope=repository:{self.repo}:pull')
            if r.returncode == 0:
                try:
                    return json.loads(r.stdout)['token']
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise RuntimeError(f'invalid JSON in registry token response: {exc}') from exc
            err = r.stderr.decode(errors='replace').strip()
            log(f'token attempt {attempt}: curl exit {r.returncode}', err[:120])
            if attempt < tries:
                time.sleep(min(15 * attempt, 120))
        sys.exit(f'token request failed {tries} times (curl exit {r.returncode}): {err}')

    def manifest(self, ref):
        accept = ', '.join(INDEX_TYPES + MANIFEST_TYPES)
        for attempt in range(1, 6):
            r = curl('-f', '-m', '60', '-H', f'Authorization: Bearer {self.token()}',
                     '-H', f'Accept: {accept}',
                     f'https://{REGISTRY}/v2/{self.repo}/manifests/{ref}')
            if r.returncode == 0:
                return r.stdout
            log(f'manifest {ref} attempt {attempt}: curl exit {r.returncode}')
            time.sleep(5)
        sys.exit(f'manifest {ref} failed')

    def blob_url(self, digest):
        return f'https://{REGISTRY}/v2/{self.repo}/blobs/{digest}'

    def fetch_blob(self, blob_dir, digest, size, max_attempts, attempt_timeout):
        validate_digest(digest)
        dest = os.path.join(blob_dir, digest.split(':', 1)[1])
        if os.path.exists(dest) and os.path.getsize(dest) == size and sha256(dest) == digest:
            log('have', digest[:19], size)
            return
        part = dest + '.part'
        stall_count = 0
        for attempt in range(1, max_attempts + 1):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have > size:
                os.remove(part)
                have = 0
            if have == size:
                break
            auth = ['-H', f'Authorization: Bearer {self.token()}', self.blob_url(digest)]
            # HEAD without following redirects: the 307 gives a fresh signed URL.
            loc_r = curl('-I', '-m', '60', '-o', '/dev/null', '-w', '%{http_code}\n%{redirect_url}', *auth)
            if loc_r.returncode != 0:
                log(f'{digest[:19]} probe attempt {attempt}: curl exit {loc_r.returncode}',
                    loc_r.stderr.decode(errors='replace').strip()[:120])
                if attempt < max_attempts:
                    time.sleep(min(30, 2 ** min(stall_count, 5)))
                    stall_count += 1
                continue
            lines = loc_r.stdout.decode('utf-8', errors='replace').splitlines()
            if len(lines) >= 2:
                probe_code, loc = lines[0].strip(), lines[1].strip()
            elif len(lines) == 1:
                tok = lines[0].strip()
                if tok.isdigit():
                    probe_code, loc = tok, ''
                else:
                    probe_code, loc = '307', tok
            else:
                probe_code, loc = '200', ''
            if loc:
                target_args = [loc]
            elif probe_code.startswith('2'):
                target_args = auth
            else:
                log(f'{digest[:19]} probe attempt {attempt}: unexpected HTTP {probe_code!r}')
                if attempt < max_attempts:
                    time.sleep(min(30, 2 ** min(stall_count, 5)))
                    stall_count += 1
                continue
            # The signed URL must not get the registry token; without a redirect, use the token.
            r = curl('-f', '-C', '-', '-m', str(attempt_timeout), '-o', part, *target_args)
            now = os.path.getsize(part) if os.path.exists(part) else 0
            log(f'{digest[:19]} attempt {attempt}: {now}/{size} bytes, curl exit {r.returncode}',
                r.stderr.decode(errors='replace').strip()[:120])
            if now > have:
                stall_count = 0
            elif attempt < max_attempts:
                if r.returncode in TRANSIENT_CURL:
                    time.sleep(min(30, 2 ** min(stall_count, 5)))
                elif r.returncode != 0:
                    time.sleep(10)
                stall_count += 1
        got = os.path.getsize(part) if os.path.exists(part) else 0
        if got != size:
            sys.exit(f'blob {digest}: {got}/{size} bytes after {max_attempts} attempts; '
                     'rerun to resume')
        if sha256(part) != digest:
            os.remove(part)
            sys.exit(f'blob {digest}: sha256 mismatch; partial file removed, rerun to fetch again')
        os.replace(part, dest)
        log('ok', digest[:19], size)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return 'sha256:' + h.hexdigest()


def write_atomic(path, data):
    parent = os.path.dirname(path) or '.'
    fd, tmp = tempfile.mkstemp(dir=parent, prefix='.tmp-')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('image', help='public image, e.g. ghcr.io/xiaji/fast-wma:cu124')
    p.add_argument('out_dir', help='OCI layout directory to create or resume')
    p.add_argument('--platform', default='linux/amd64', help='os/arch (default: linux/amd64)')
    p.add_argument('--max-attempts', type=int, default=60, help='attempts per blob (default: 60)')
    p.add_argument('--attempt-timeout', type=int, default=900,
                   help='seconds per attempt, about one signed URL lifetime (default: 900)')
    args = p.parse_args()

    repo, tag = parse_ref(args.image)
    want_os, _, want_arch = args.platform.partition('/')
    reg = Registry(repo)
    blob_dir = os.path.join(args.out_dir, 'blobs', 'sha256')
    os.makedirs(blob_dir, exist_ok=True)

    raw = reg.manifest(tag)
    top = json.loads(raw)
    if top.get('mediaType') in INDEX_TYPES or 'manifests' in top:
        entry = next((m for m in top['manifests']
                      if (m.get('platform') or {}).get('os') == want_os
                      and (m.get('platform') or {}).get('architecture') == want_arch), None)
        if entry is None:
            sys.exit(f'no {args.platform} manifest in {args.image}')
        digest = validate_digest(entry['digest'])
        raw = reg.manifest(digest)
    else:  # single-platform image
        digest = 'sha256:' + hashlib.sha256(raw).hexdigest()
    validate_digest(digest)
    if 'sha256:' + hashlib.sha256(raw).hexdigest() != digest:
        sys.exit('manifest digest mismatch')
    man = json.loads(raw)
    media_type = man.get('mediaType', MANIFEST_TYPES[0])
    write_atomic(os.path.join(blob_dir, digest.split(':', 1)[1]), raw)

    blobs = {}
    for b in [man['config'], *man['layers']]:
        blobs.setdefault(b['digest'], b['size'])  # an image may repeat a layer (e.g. empty ones)
    log('manifest', digest[:19], 'layers', len(man['layers']),
        'total MB', round(sum(blobs.values()) / 2**20))
    for d, size in blobs.items():
        reg.fetch_blob(blob_dir, d, size, args.max_attempts, args.attempt_timeout)

    write_atomic(os.path.join(args.out_dir, 'oci-layout'),
                 json.dumps({'imageLayoutVersion': '1.0.0'}).encode())
    write_atomic(os.path.join(args.out_dir, 'index.json'), json.dumps({
        'schemaVersion': 2,
        'manifests': [{'mediaType': media_type, 'digest': digest, 'size': len(raw),
                       'annotations': {'org.opencontainers.image.ref.name': tag}}],
    }).encode())
    log('DONE', args.out_dir)


if __name__ == '__main__':
    main()
