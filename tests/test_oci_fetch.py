"""Offline tests for scripts/oci_fetch.py: curl is replaced by a fake registry."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('oci_fetch', ROOT / 'scripts' / 'oci_fetch.py')
oci_fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oci_fetch)

OCI_INDEX, OCI_MANIFEST = oci_fetch.INDEX_TYPES[0], oci_fetch.MANIFEST_TYPES[0]


def digest_of(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def done(stdout=b'', returncode=0, stderr=b''):
    return subprocess.CompletedProcess(['curl'], returncode, stdout, stderr)


class FakeRegistry:
    """Answers the curl calls of oci_fetch: token, manifests and blobs (no redirect)."""

    def __init__(self, manifests, blobs, corrupt=()):
        self.manifests = manifests          # ref (tag or digest) -> bytes
        self.blobs = blobs                  # digest -> bytes
        self.corrupt = set(corrupt)         # digests served with wrong bytes, same size
        self.blob_downloads = []

    def __call__(self, *args):
        url = args[-1]
        if '/token?' in url:
            return done(json.dumps({'token': 't'}).encode())
        if '/manifests/' in url:
            return done(self.manifests[url.rsplit('/', 1)[1]])
        out = args[args.index('-o') + 1]
        if out == '/dev/null':              # redirect probe: no signed URL, so the token is used
            return done(b'')
        d = url.rsplit('/', 1)[1]
        self.blob_downloads.append(d)
        data = self.blobs[d]
        if d in self.corrupt:
            data = b'x' * len(data)
        with open(out, 'wb') as f:
            f.write(data)
        return done()


class Quiet(unittest.TestCase):
    def setUp(self):
        p = patch.object(oci_fetch, 'log', lambda *a, **k: None)
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(oci_fetch.time, 'sleep')
        self.sleep = p.start()
        self.addCleanup(p.stop)


class ParseRefTests(unittest.TestCase):
    def test_tag_and_default_tag(self):
        self.assertEqual(oci_fetch.parse_ref('ghcr.io/xiaji/fast-wma:cu124'),
                         ('xiaji/fast-wma', 'cu124'))
        self.assertEqual(oci_fetch.parse_ref('ghcr.io/xiaji/fast-wma'),
                         ('xiaji/fast-wma', 'latest'))

    def test_rejects_other_registry_and_digest(self):
        for ref in ('docker.io/library/busybox', 'busybox:1.36',
                    'ghcr.io/xiaji/fast-wma@sha256:' + '0' * 64):
            with self.subTest(ref=ref), self.assertRaises(SystemExit):
                oci_fetch.parse_ref(ref)


class MainTests(Quiet):
    def make_image(self):
        config, layer, empty = b'{"config": 1}', b'layer-bytes' * 100, b'\x1f\x8b-empty'
        blobs = {digest_of(b): b for b in (config, layer, empty)}

        def manifest(cfg, layers):
            return json.dumps({'schemaVersion': 2, 'mediaType': OCI_MANIFEST,
                               'config': {'digest': digest_of(cfg), 'size': len(cfg)},
                               'layers': [{'digest': digest_of(x), 'size': len(x)}
                                          for x in layers]}).encode()

        amd64 = manifest(config, [layer, empty, empty])  # the empty layer appears twice
        arm_cfg = b'{"arm": 1}'
        blobs[digest_of(arm_cfg)] = arm_cfg
        arm64 = manifest(arm_cfg, [layer])
        index = json.dumps({'schemaVersion': 2, 'mediaType': OCI_INDEX, 'manifests': [
            {'digest': digest_of(arm64), 'size': len(arm64),
             'platform': {'os': 'linux', 'architecture': 'arm64'}},
            {'digest': digest_of(amd64), 'size': len(amd64),
             'platform': {'os': 'linux', 'architecture': 'amd64'}},
        ]}).encode()
        manifests = {'cu124': index, digest_of(amd64): amd64, digest_of(arm64): arm64}
        return FakeRegistry(manifests, blobs), amd64, (config, layer, empty)

    def run_main(self, fake, out, *extra):
        argv = ['oci_fetch.py', 'ghcr.io/xiaji/fast-wma:cu124', out, *extra]
        with patch.object(oci_fetch, 'curl', fake), patch.object(oci_fetch.sys, 'argv', argv):
            oci_fetch.main()

    def test_selects_platform_and_downloads_repeated_layer_once(self):
        fake, amd64, (config, layer, empty) = self.make_image()
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'oci')
            self.run_main(fake, out)

            index = json.loads(Path(out, 'index.json').read_text())
            entry = index['manifests'][0]
            self.assertEqual(entry['digest'], digest_of(amd64))
            self.assertEqual(entry['size'], len(amd64))
            self.assertEqual(entry['annotations']['org.opencontainers.image.ref.name'], 'cu124')
            self.assertTrue(Path(out, 'oci-layout').is_file())
            self.assertEqual(sorted(fake.blob_downloads),
                             sorted(digest_of(b) for b in (config, layer, empty)))
            blob_dir = Path(out, 'blobs', 'sha256')
            for data in (amd64, config, layer, empty):
                self.assertEqual((blob_dir / digest_of(data)[7:]).read_bytes(), data)
            self.assertEqual(list(blob_dir.glob('*.part')), [])

            # A rerun keeps the complete blobs and downloads nothing.
            fake.blob_downloads.clear()
            self.run_main(fake, out)
            self.assertEqual(fake.blob_downloads, [])

    def test_other_platform_and_missing_platform(self):
        fake, _, _ = self.make_image()
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'oci')
            self.run_main(fake, out, '--platform', 'linux/arm64')
            index = json.loads(Path(out, 'index.json').read_text())
            self.assertEqual(index['manifests'][0]['digest'],
                             json.loads(fake.manifests['cu124'])['manifests'][0]['digest'])
            with self.assertRaises(SystemExit):
                self.run_main(fake, os.path.join(tmp, 'none'), '--platform', 'linux/s390x')


class TokenRetryTests(Quiet):
    def test_retries_after_403(self):
        replies = [done(returncode=22, stderr=b'403'), done(returncode=22, stderr=b'403'),
                   done(json.dumps({'token': 'ok'}).encode())]
        with patch.object(oci_fetch, 'curl', side_effect=replies) as curl:
            self.assertEqual(oci_fetch.Registry('xiaji/fast-wma').token(), 'ok')
        self.assertEqual(curl.call_count, 3)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [15, 30])

    def test_gives_up_after_tries(self):
        with patch.object(oci_fetch, 'curl', return_value=done(returncode=22, stderr=b'403')):
            with self.assertRaises(SystemExit):
                oci_fetch.Registry('xiaji/fast-wma').token(tries=3)
        self.assertEqual(self.sleep.call_count, 2)


class BlobChecksumTests(Quiet):
    def test_sha256_mismatch_removes_part(self):
        data = b'real layer bytes'
        d = digest_of(data)
        fake = FakeRegistry({}, {d: data}, corrupt=[d])
        with tempfile.TemporaryDirectory() as tmp, patch.object(oci_fetch, 'curl', fake):
            with self.assertRaises(SystemExit) as cm:
                oci_fetch.Registry('xiaji/fast-wma').fetch_blob(tmp, d, len(data), 3, 60)
            self.assertIn('sha256 mismatch', str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(tmp, d[7:] + '.part')))
            self.assertFalse(os.path.exists(os.path.join(tmp, d[7:])))


class ResilienceTests(Quiet):
    def test_oversized_part_is_discarded_and_redownloaded(self):
        data = b'clean layer payload'
        d = digest_of(data)
        fake = FakeRegistry({}, {d: data})
        with tempfile.TemporaryDirectory() as tmp, patch.object(oci_fetch, 'curl', fake):
            part = Path(tmp) / (d[7:] + '.part')
            part.write_bytes(b'X' * (len(data) + 10))
            oci_fetch.Registry('xiaji/fast-wma').fetch_blob(tmp, d, len(data), 3, 60)
            self.assertEqual((Path(tmp) / d[7:]).read_bytes(), data)
            self.assertFalse(part.exists())

    def test_failed_redirect_probe_retries_without_unredirected_fallback(self):
        data = b'payload after probe fix'
        d = digest_of(data)
        calls = []

        def flaky_curl(*args):
            url = args[-1]
            calls.append(args)
            if '/token?' in url:
                return done(json.dumps({'token': 't'}).encode())
            out = args[args.index('-o') + 1]
            if out == '/dev/null':
                if len([a for a in calls if '/dev/null' in a]) == 1:
                    return done(b'', returncode=28, stderr=b'timed out')
                return done(b'307\nhttps://cdn.example.com/signed-blob\n')
            self.assertEqual(url, 'https://cdn.example.com/signed-blob')
            Path(out).write_bytes(data)
            return done()

        with tempfile.TemporaryDirectory() as tmp, patch.object(oci_fetch, 'curl', flaky_curl):
            oci_fetch.Registry('xiaji/fast-wma').fetch_blob(tmp, d, len(data), 4, 60)
            self.assertEqual((Path(tmp) / d[7:]).read_bytes(), data)
        # First probe failed -> no download call happened on attempt 1
        download_calls = [c for c in calls if '/dev/null' not in c and '/token?' not in c[-1]]
        self.assertEqual(len(download_calls), 1)
        self.assertGreaterEqual(self.sleep.call_count, 1)

    def test_platform_null_and_invalid_digest_handled(self):
        cfg = b'{"config": 1}'
        man = json.dumps({'schemaVersion': 2, 'mediaType': OCI_MANIFEST,
                          'config': {'digest': digest_of(cfg), 'size': len(cfg)},
                          'layers': []}).encode()
        index = json.dumps({'schemaVersion': 2, 'mediaType': OCI_INDEX, 'manifests': [
            {'digest': digest_of(b'att'), 'size': 3, 'platform': None},
            {'digest': digest_of(man), 'size': len(man),
             'platform': {'os': 'linux', 'architecture': 'amd64'}},
        ]}).encode()
        fake = FakeRegistry({'cu124': index, digest_of(man): man}, {digest_of(cfg): cfg})
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(oci_fetch, 'curl', fake), \
                patch.object(oci_fetch.sys, 'argv', ['oci_fetch.py', 'ghcr.io/xiaji/fast-wma:cu124', tmp]):
            oci_fetch.main()
            self.assertTrue((Path(tmp) / 'index.json').is_file())

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                oci_fetch.Registry('xiaji/fast-wma').fetch_blob(tmp, 'sha256:../evil', 10, 1, 60)


if __name__ == '__main__':
    unittest.main()
