"""MCP server CLI checks and protocol tests.

CLI and startup checks run everywhere. Protocol tests need the ``mcp``
package (Python >= 3.10, ``pip install -e ".[mcp]"``) and skip without it.
"""

import contextlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from whitematteranalysis import cli
from whitematteranalysis.mcp import core, jobs, server

from test_mcp_server import _polydata, _write_vtp
from test_org_pipeline_cli import _build_synthetic_org_atlas

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_MCP = sys.version_info >= (3, 10) and importlib.util.find_spec('mcp') is not None
requires_mcp = unittest.skipUnless(HAS_MCP, 'needs the mcp package (pip install -e ".[mcp]")')
READ_ONLY_TOOLS = ('wma_doctor', 'wma_detect_atlas', 'wma_list_tractograms',
                   'wma_inspect_tractogram', 'wma_job_status', 'wma_list_jobs', 'wma_read_qc',
                   'wma_list_atlas_tracts', 'wma_inspect_transform', 'wma_compare_qc',
                   'wma_wait_job')


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith('WMA_MCP_')}
    env['WMA_MCP_JOB_STORE'] = 'off'
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _subprocess_env():
    extra = os.environ.get('PYTHONPATH')
    env = {k: v for k, v in os.environ.items() if not k.startswith('WMA_MCP_')}
    env['PYTHONPATH'] = os.pathsep.join([str(REPO_ROOT)] + ([extra] if extra else []))
    env['WMA_MCP_JOB_STORE'] = 'off'  # a test server never writes to the real home
    return env


class StartupCheckTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = str(Path(self._tmp.name).resolve())

    def tearDown(self):
        self._tmp.cleanup()

    def _main(self, argv, **env):
        with _clean_env(**env), _quiet():
            return server.main(argv)

    def _check(self, argv, **env):
        with _clean_env(**env):
            return server.check_startup(server.parse_config(argv))

    def test_non_loopback_http_needs_token_and_roots(self):
        http = ['--transport', 'streamable-http', '--host', '0.0.0.0']
        self.assertEqual(self._main(http + ['--allowed-root', self.root]), 2)
        self.assertEqual(self._main(http, WMA_MCP_AUTH_TOKEN='t0k'), 2)
        warnings = self._check(http + ['--allow-any-path'], WMA_MCP_AUTH_TOKEN='t0k')
        self.assertTrue(any('--allowed-host' in w for w in warnings))
        self.assertEqual(self._check(http + ['--allowed-root', self.root, '--allowed-host', 'gpu:8765'],
                                     WMA_MCP_AUTH_TOKEN='t0k'), [])

    def test_loopback_http_and_stdio_only_warn(self):
        warnings = self._check(['--transport', 'streamable-http'])
        self.assertEqual(len(warnings), 2)
        self.assertEqual(self._check([]), [])

    def test_invalid_settings_exit_2(self):
        self.assertEqual(self._main(['--allowed-root', str(Path(self.root) / 'missing')]), 2)
        self.assertEqual(self._main([], WMA_MCP_PORT='http'), 2)
        self.assertEqual(self._main(['--max-jobs', '0']), 2)
        self.assertEqual(self._main(['--transport', 'sse']), 2)
        # An env typo must not fall through to an unchecked HTTP server.
        self.assertEqual(self._main(['--host', '0.0.0.0'], WMA_MCP_TRANSPORT='http'), 2)

    def test_environment_defaults(self):
        roots = os.pathsep.join([self.root, self.root])
        with _clean_env(WMA_MCP_ALLOWED_ROOTS=roots, WMA_MCP_PORT='9000',
                        WMA_MCP_ALLOWED_HOSTS='a:1, b:2', WMA_MCP_AUTH_TOKEN=' tok '):
            cfg = server.parse_config([])
        self.assertEqual((cfg.allowed_root, cfg.port), ([self.root, self.root], 9000))
        self.assertEqual((cfg.allowed_host, cfg.auth_token), (['a:1', 'b:2'], 'tok'))

    def test_job_store_path(self):
        def store(argv=(), **env):
            with _clean_env(**env):
                return server.parse_config(list(argv)).job_store
        state = str(Path(self.root) / 'state')
        self.assertEqual(store(WMA_MCP_JOB_STORE='', XDG_STATE_HOME=state),
                         str(Path(state) / 'wma' / 'mcp-jobs.json'))
        self.assertEqual(store(WMA_MCP_JOB_STORE=' /srv/jobs.json '), '/srv/jobs.json')
        self.assertEqual(store(['--job-store', '/a.json'], WMA_MCP_JOB_STORE='/b.json'), '/a.json')
        self.assertIsNone(store(WMA_MCP_JOB_STORE='off'))
        self.assertIsNone(store(['--no-job-store'], WMA_MCP_JOB_STORE='/b.json'))

    def test_help_has_no_token_flag(self):
        out = server.build_parser().format_help()
        self.assertIn('--allowed-root', out)
        self.assertNotIn('--auth-token', out)
        with _quiet():
            self.assertEqual(cli.main(['mcp', '--help']), 0)


@contextlib.contextmanager
def _quiet():
    with open(os.devnull, 'w') as null, contextlib.redirect_stderr(null), \
            contextlib.redirect_stdout(null):
        yield


class CliIntegrationTests(unittest.TestCase):
    def test_missing_mcp_exits_1_with_install_hint(self):
        code = ("import sys\nsys.modules['mcp'] = None\n"
                "from whitematteranalysis.cli import main\nsys.exit(main(['mcp']))\n")
        proc = subprocess.run([sys.executable, '-c', code], env=_subprocess_env(),
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn('whitematteranalysis[mcp]', proc.stderr)
        self.assertNotIn('Traceback', proc.stderr)
        self.assertEqual(proc.stdout, '')

    def test_list_and_doctor_mention_mcp(self):
        builtins = [b['command'] for b in cli.collect_list_info()['builtins']]
        self.assertIn('mcp', builtins)
        info = cli.collect_doctor_info()
        self.assertIn('mcp', info['optional'])
        self.assertEqual(info['optional']['mcp'] is not None, HAS_MCP)
        self.assertIn('mcp (wma mcp server)', cli.format_doctor_report(info))

    def test_package_exports_mcp(self):
        import whitematteranalysis as wma
        self.assertIn('mcp', wma.__all__)
        self.assertIs(wma.mcp.core, core)


class _Fake(object):
    """Pipeline stand-in; ``actions[case_id]`` runs inside ``run``."""
    actions = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def run(self, input_file, output_dir, case_id=None, transform=None, progress=None,
            **settings):
        action = self.actions.get(case_id)
        if action is not None:
            action()
        for stage in ('load_input', 'registration', 'clustering', 'outlier_removal', 'output'):
            if progress is not None:
                progress(stage)
        out = Path(output_dir) / case_id
        return types.SimpleNamespace(
            output_dir=out, tracts_dir=out / 'AnatomicalTracts',
            qc_summary={'case_id': case_id, 'tracts': {'T_AF_left': {'fibers': 1, 'points': 9}}})

    def run_batch(self, inputs, output_dir, transform=None, continue_on_error=False,
                  skip_existing=False, progress=None, **settings):
        inputs = list(inputs)
        for cid, path in inputs:
            self.run(path, output_dir, case_id=cid, transform=transform,
                     progress=lambda stage, cid=cid: progress(cid, stage), **settings)
        summary = {'total_subjects': len(inputs), 'succeeded_subjects': len(inputs),
                   'failed_subjects': 0, 'skipped_subjects': 0, 'total_wall_seconds': 0.1,
                   'subjects': [{'case_id': cid, 'status': 'ok'} for cid, _ in inputs]}
        return types.SimpleNamespace(output_root=Path(output_dir), summary=summary,
                                     summary_path=Path(output_dir) / 'batch_qc_summary.json',
                                     errors={})

    def close(self):
        pass


@requires_mcp
class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name).resolve()
        cls.atlas = cls.root / 'atlas'
        _build_synthetic_org_atlas(cls.atlas)
        cls.data = cls.root / 'data'
        cls.data.mkdir()
        _write_vtp(_polydata(), cls.data / 'sub-01.vtp')
        for cid in ('sub-02', 'sub-03'):
            (cls.data / f'{cid}.vtp').write_bytes(b'x')
        qc_dir = cls.root / 'qc' / 'sub-00'
        qc_dir.mkdir(parents=True)
        (qc_dir / 'qc_summary.json').write_text(json.dumps(
            {'case_id': 'sub-00', 'tracts': {'T_AF_left': {'fibers': 3, 'points': 30},
                                             'T_CC1': {'fibers': 0, 'points': 0}}}))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        _Fake.actions = {}
        self.manager = jobs.JobManager(pipeline_factory=_Fake)

    def tearDown(self):
        self.manager.shutdown(timeout=10)

    def _server(self, argv=(), **env):
        with _clean_env(**env):
            cfg = server.parse_config(['--allowed-root', str(self.root)] + list(argv))
        return server.create_server(cfg, self.manager, core.PathPolicy(cfg.allowed_root))

    def _session(self, fn):
        import anyio
        from mcp.shared.memory import create_connected_server_and_client_session

        async def go():
            async with create_connected_server_and_client_session(self._server()) as session:
                return await fn(session)
        return anyio.run(go)

    @staticmethod
    async def _call(session, name, **arguments):
        res = await session.call_tool(name, arguments)
        if res.isError:
            raise AssertionError(f'{name} failed: {res.content[0].text}')
        return json.loads(res.content[0].text)

    def test_tools_are_registered(self):
        import anyio
        import inspect
        srv = self._server()
        tools = {t.name: t for t in anyio.run(srv.list_tools)}
        self.assertEqual(sorted(tools), sorted(READ_ONLY_TOOLS + (
            'wma_parcellate_subject', 'wma_parcellate_batch', 'wma_harden_transform',
            'wma_cancel_job', 'wma_clear_pipeline_cache')))
        for name, tool in tools.items():
            with self.subTest(name):
                self.assertTrue(inspect.iscoroutinefunction(srv._tool_manager.get_tool(name).fn))
                self.assertEqual(tool.inputSchema['type'], 'object')
                self.assertTrue(tool.description)
                self.assertFalse(tool.annotations.openWorldHint)
                self.assertEqual(tool.annotations.readOnlyHint, name in READ_ONLY_TOOLS)
        submit = tools['wma_parcellate_subject']
        self.assertFalse(submit.annotations.destructiveHint)
        self.assertEqual(sorted(submit.inputSchema['required']),
                         ['atlas_dir', 'input_file', 'output_dir'])
        self.assertNotIn('atomic_publish', submit.inputSchema['properties'])
        self.assertNotIn('slicer', submit.inputSchema['properties'])
        self.assertNotIn('ctx', submit.inputSchema['properties'])
        batch, harden = tools['wma_parcellate_batch'], tools['wma_harden_transform']
        self.assertEqual(sorted(batch.inputSchema['required']), ['atlas_dir', 'output_dir'])
        self.assertEqual(sorted(harden.inputSchema['required']),
                         ['input_dir', 'output_dir', 'transform'])
        self.assertNotIn('ctx', harden.inputSchema['properties'])
        self.assertEqual(harden.inputSchema['properties']['engine']['enum'],
                         ['auto', 'pure_python', 'slicer'])
        self.assertIn('split_output_dir', harden.inputSchema['properties'])
        self.assertNotIn('ctx', batch.inputSchema['properties'])
        self.assertIn('async_mode', batch.inputSchema['properties'])
        wait = tools['wma_wait_job']
        self.assertEqual(wait.inputSchema['required'], ['job_id'])
        self.assertNotIn('ctx', wait.inputSchema['properties'])
        self.assertFalse(batch.annotations.destructiveHint or harden.annotations.destructiveHint)
        cancel, clear = tools['wma_cancel_job'], tools['wma_clear_pipeline_cache']
        self.assertEqual(cancel.inputSchema['required'], ['job_id'])
        self.assertTrue(cancel.annotations.destructiveHint)
        self.assertFalse(clear.annotations.destructiveHint)
        self.assertTrue(cancel.annotations.idempotentHint and clear.annotations.idempotentHint)
        self.assertIn('cancelled', tools['wma_list_jobs'].inputSchema['properties']['status']['enum'])

    def test_all_tools_end_to_end(self):
        out = self.root / 'out-e2e'

        async def scenario(session):
            r = {}
            r['doctor'] = await self._call(session, 'wma_doctor')
            r['atlas'] = await self._call(session, 'wma_detect_atlas', atlas_dir=str(self.atlas))
            r['list'] = await self._call(session, 'wma_list_tractograms', directory=str(self.data))
            r['inspect'] = await self._call(session, 'wma_inspect_tractogram',
                                            path=str(self.data / 'sub-01.vtp'))
            r['submit'] = await self._call(session, 'wma_parcellate_subject',
                                           input_file=str(self.data / 'sub-02.vtp'),
                                           output_dir=str(out), atlas_dir=str(self.atlas),
                                           async_mode=False, wait_timeout_s=20)
            r['jobs'] = await self._call(session, 'wma_list_jobs')
            r['status'] = await self._call(session, 'wma_job_status',
                                           job_id=r['submit']['job_id'], include_tracts=True)
            r['qc'] = await self._call(session, 'wma_read_qc', path=str(self.root / 'qc' / 'sub-00'),
                                       nonempty_only=True)
            r['cancel'] = await self._call(session, 'wma_cancel_job', job_id=r['submit']['job_id'])
            r['clear'] = await self._call(session, 'wma_clear_pipeline_cache')
            r['tracts'] = await self._call(session, 'wma_list_atlas_tracts',
                                           atlas_dir=str(self.atlas))
            tfm = self.root / 'affine.tfm'
            tfm.write_text('#Insight Transform File V1.0\n# Transform 0\n'
                           'Transform: AffineTransform_double_3_3\n'
                           'Parameters: 1 0 0 0 1 0 0 0 1 0 0 0\nFixedParameters: 0 0 0\n')
            r['tfm'] = await self._call(session, 'wma_inspect_transform', path=str(tfm))
            r['compare'] = await self._call(session, 'wma_compare_qc',
                                            paths=[str(self.root / 'qc' / 'sub-00')],
                                            tract_filter='af')
            outside = await session.call_tool('wma_list_tractograms', {'directory': '/'})
            r['outside_error'] = outside.isError
            return r

        r = self._session(scenario)
        self.assertEqual(r['doctor']['mcp_server']['allowed_roots'], 1)
        self.assertEqual(r['doctor']['mcp_server']['job_store']['persistent'], False)
        self.assertEqual((r['atlas']['atlas_family'], r['atlas']['expected_tract_files']), ('org', 3))
        self.assertEqual(r['list']['total_matched'], 3)
        self.assertEqual((r['inspect']['inspection_mode'], r['inspect']['num_fibers']), ('header', 3))
        self.assertEqual(r['submit']['status'], 'succeeded')
        self.assertNotIn('tracts', r['submit']['result']['qc_summary'])
        self.assertEqual(r['jobs']['jobs'][0]['job_id'], r['submit']['job_id'])
        self.assertIn('T_AF_left', r['status']['result']['qc_summary']['tracts'])
        self.assertEqual(list(r['qc']['tracts']), ['T_AF_left'])
        self.assertEqual((r['cancel']['cancelled'], r['cancel']['status']), (False, 'succeeded'))
        self.assertEqual(r['clear']['closed_pipelines'], 1)
        # Tract files match the outputs a real run writes for the synthetic atlas
        # (test_org_pipeline_cli) and are the keys of qc_summary.json.
        self.assertEqual(sorted(t['file'] for t in r['tracts']['tracts']),
                         ['T_AF_left.vtp', 'T_AF_right.vtp', 'T_CC1.vtp'])
        self.assertEqual((r['tfm']['pure_python_supported'], r['tfm']['overall_kind']),
                         (True, 'linear'))
        self.assertEqual((r['compare']['subjects'], r['compare']['tract_fibers']),
                         (1, {'T_AF_left': [3]}))
        self.assertTrue(r['outside_error'])

    def test_batch_and_harden_end_to_end(self):
        out = self.root / 'out-batch'
        hardened = self.root / 'out-harden'
        tfm = self.root / 'shift.tfm'
        tfm.write_text('#Insight Transform File V1.0\n# Transform 0\n'
                       'Transform: AffineTransform_double_3_3\n'
                       'Parameters: 1 0 0 0 1 0 0 0 1 4 0 0\nFixedParameters: 0 0 0\n')
        harden_in = self.root / 'harden-in'
        harden_in.mkdir()
        _write_vtp(_polydata(), harden_in / 'sub-01.vtp')

        async def scenario(session):
            r = {}
            r['batch'] = await self._call(session, 'wma_parcellate_batch', output_dir=str(out),
                                          atlas_dir=str(self.atlas),
                                          input_files=[str(self.data / 'sub-02.vtp'),
                                                       str(self.data / 'sub-03.vtp')])
            r['harden'] = await self._call(session, 'wma_harden_transform',
                                           input_dir=str(harden_in), output_dir=str(hardened),
                                           transform=str(tfm), async_mode=False,
                                           wait_timeout_s=120)
            r['batch_status'] = await self._call(session, 'wma_job_status',
                                                 job_id=r['batch']['job_id'])
            outside = await session.call_tool('wma_harden_transform', {
                'input_dir': str(harden_in), 'output_dir': '/', 'transform': str(tfm)})
            r['outside_error'] = outside.isError
            return r

        r = self._session(scenario)
        self.assertEqual((r['batch']['kind'], r['batch']['case_ids']),
                         ('batch', ['sub-02', 'sub-03']))
        # The harden job ran after the batch in the one queue, so the batch is done.
        self.assertEqual(r['batch_status']['status'], 'succeeded')
        self.assertEqual(r['batch_status']['result']['succeeded_subjects'], 2)
        self.assertEqual((r['harden']['status'], r['harden']['result']['files']),
                         ('succeeded', ['sub-01.vtp']))
        self.assertTrue((hardened / 'sub-01.vtp').is_file())
        self.assertTrue(r['outside_error'])

    def test_sync_submit_sends_one_progress_notification_per_stage(self):
        out = self.root / 'out-progress'
        seen = []

        async def on_progress(progress, total, message):
            seen.append((progress, total, message))

        async def scenario(session):
            res = await session.call_tool('wma_parcellate_subject', {
                'input_file': str(self.data / 'sub-02.vtp'), 'output_dir': str(out),
                'atlas_dir': str(self.atlas), 'async_mode': False, 'wait_timeout_s': 20},
                progress_callback=on_progress)
            return json.loads(res.content[0].text)

        status = self._session(scenario)
        self.assertEqual((status['status'], status['stage'], status['stage_index']),
                         ('succeeded', 'output', 6))
        # The fake finishes before the first poll: all stages are replayed, in order.
        self.assertEqual(seen, [(i, 6, name) for i, name in enumerate(
            ('prepare', 'load_input', 'registration', 'clustering', 'outlier_removal',
             'output'), start=1)])

    def _blocked_batch(self, out):
        """Submit an async batch of sub-02 and sub-03 that blocks before sub-03's stages."""
        started, release = threading.Event(), threading.Event()

        def block():
            started.set()
            release.wait(30)
        _Fake.actions['sub-03'] = block
        return started, release

    def test_wait_job_sends_progress_for_an_async_batch(self):
        import anyio
        out = self.root / 'out-wait-batch'
        started, release = self._blocked_batch(out)
        seen = []

        async def on_progress(progress, total, message):
            seen.append((progress, total, message))
            release.set()  # the first notification lets sub-03 go on

        async def scenario(session):
            sub = await self._call(session, 'wma_parcellate_batch', output_dir=str(out),
                                   atlas_dir=str(self.atlas),
                                   input_files=[str(self.data / 'sub-02.vtp'),
                                                str(self.data / 'sub-03.vtp')])
            await anyio.to_thread.run_sync(started.wait, 10)
            res = await session.call_tool('wma_wait_job', {'job_id': sub['job_id'],
                                                           'wait_timeout_s': 30},
                                          progress_callback=on_progress)
            return json.loads(res.content[0].text)

        try:
            status = self._session(scenario)
        finally:
            release.set()
        self.assertEqual(status['status'], 'succeeded')
        # The current stage first (sub-02 done), then every stage of sub-03.
        self.assertEqual(seen, [(6, 11, 'sub-02 (1/2): output')] + [
            (6 + i, 11, f'sub-03 (2/2): {stage}') for i, stage in enumerate(
                ('load_input', 'registration', 'clustering', 'outlier_removal', 'output'),
                start=1)])

    def test_wait_job_timeout_leaves_the_job_running(self):
        import anyio
        out = self.root / 'out-wait-timeout'
        started, release = self._blocked_batch(out)
        seen = []

        async def on_progress(progress, total, message):
            seen.append((progress, total, message))

        async def scenario(session):
            r = {}
            sub = await self._call(session, 'wma_parcellate_batch', output_dir=str(out),
                                   atlas_dir=str(self.atlas),
                                   input_files=[str(self.data / 'sub-03.vtp')])
            await anyio.to_thread.run_sync(started.wait, 10)
            res = await session.call_tool('wma_wait_job', {'job_id': sub['job_id'],
                                                           'wait_timeout_s': 0.3},
                                          progress_callback=on_progress)
            r['first'] = json.loads(res.content[0].text)
            release.set()
            r['second'] = await self._call(session, 'wma_wait_job', job_id=sub['job_id'],
                                           wait_timeout_s=30)
            seen.clear()
            res = await session.call_tool('wma_wait_job', {'job_id': sub['job_id']},
                                          progress_callback=on_progress)
            r['ended'] = json.loads(res.content[0].text)
            r['unknown'] = (await session.call_tool('wma_wait_job', {'job_id': 'nope'})).isError
            r['bad_wait'] = (await session.call_tool(
                'wma_wait_job', {'job_id': sub['job_id'], 'wait_timeout_s': 601})).isError
            return r

        try:
            r = self._session(scenario)
        finally:
            release.set()
        self.assertEqual((r['first']['status'], r['first']['stage']), ('running', 'prepare'))
        self.assertEqual(r['second']['status'], 'succeeded')
        self.assertEqual(r['ended']['status'], 'succeeded')
        self.assertEqual(seen, [])  # an ended job returns at once, without progress
        self.assertTrue(r['unknown'] and r['bad_wait'])

    def test_sync_batch_sends_progress_for_each_subject_stage(self):
        out = self.root / 'out-sync-batch'
        seen = []

        async def on_progress(progress, total, message):
            seen.append((progress, total, message))

        async def scenario(session):
            res = await session.call_tool('wma_parcellate_batch', {
                'output_dir': str(out), 'atlas_dir': str(self.atlas),
                'input_files': [str(self.data / 'sub-02.vtp'), str(self.data / 'sub-03.vtp')],
                'async_mode': False, 'wait_timeout_s': 20}, progress_callback=on_progress)
            return json.loads(res.content[0].text)

        status = self._session(scenario)
        self.assertEqual(status['status'], 'succeeded')
        stages = ('load_input', 'registration', 'clustering', 'outlier_removal', 'output')
        expected = [(1, 11, 'prepare')]
        for i, cid in enumerate(('sub-02', 'sub-03')):
            expected += [(2 + 5 * i + k, 11, f'{cid} ({i + 1}/2): {stage}')
                         for k, stage in enumerate(stages)]
        self.assertEqual(seen, expected)

    def test_event_loop_stays_responsive_while_waiting(self):
        import anyio
        release = threading.Event()
        _Fake.actions['sub-03'] = lambda: release.wait(30)
        out = self.root / 'out-wait'

        async def scenario(session):
            timings = {}
            async with anyio.create_task_group() as tg:
                async def submit():
                    timings['submit'] = await self._call(
                        session, 'wma_parcellate_subject', input_file=str(self.data / 'sub-03.vtp'),
                        output_dir=str(out), atlas_dir=str(self.atlas), async_mode=False,
                        wait_timeout_s=30)
                tg.start_soon(submit)
                job_id = None
                for _ in range(100):
                    listed = await self._call(session, 'wma_list_jobs', status='running')
                    if listed['jobs']:
                        job_id = listed['jobs'][0]['job_id']
                        break
                    await anyio.sleep(0.05)
                t0 = time.monotonic()
                status = await self._call(session, 'wma_job_status', job_id=job_id)
                timings['status_s'] = time.monotonic() - t0
                timings['status'] = status['status']
                release.set()
            return timings

        try:
            res = self._session(scenario)
        finally:
            release.set()
        self.assertEqual(res['status'], 'running')
        self.assertLess(res['status_s'], 1.0)
        self.assertEqual(res['submit']['status'], 'succeeded')

    def test_http_bearer_token(self):
        from starlette.testclient import TestClient
        init = {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {
            'protocolVersion': '2025-06-18', 'capabilities': {},
            'clientInfo': {'name': 'test', 'version': '0'}}}
        accept = {'Accept': 'application/json, text/event-stream'}
        app = server.build_http_app(self._server(['--transport', 'streamable-http']), 'secret')
        with TestClient(app, base_url='http://127.0.0.1:8765') as client:
            self.assertEqual(client.post('/mcp', json=init, headers=accept).status_code, 401)
            bad = client.post('/mcp', json=init, headers=dict(accept, Authorization='Bearer nope'))
            self.assertEqual(bad.status_code, 401)
            self.assertEqual(bad.headers['www-authenticate'], 'Bearer')
            ok = client.post('/mcp', json=init, headers=dict(accept, Authorization='Bearer secret'))
            self.assertEqual(ok.status_code, 200, ok.text)
            self.assertIn('serverInfo', ok.text)

    def test_non_loopback_host_header_check(self):
        from starlette.testclient import TestClient
        init = {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {
            'protocolVersion': '2025-06-18', 'capabilities': {},
            'clientInfo': {'name': 'test', 'version': '0'}}}
        headers = {'Accept': 'application/json, text/event-stream', 'Authorization': 'Bearer s'}
        argv = ['--transport', 'streamable-http', '--host', '0.0.0.0', '--allowed-host', 'gpu-box:8765']
        for base, allowed in (('http://gpu-box:8765', True), ('http://evil.example:8765', False)):
            with self.subTest(base):
                app = server.build_http_app(self._server(argv), 's')
                with TestClient(app, base_url=base) as client:
                    res = client.post('/mcp', json=init, headers=headers)
                self.assertEqual(res.status_code == 200, allowed, res.text)

    def test_stdio_frames_stay_clean(self):
        out = self.root / 'out-stdio'
        script = (
            "import os, subprocess, sys, types\n"
            "from pathlib import Path\n"
            "from whitematteranalysis.mcp import jobs, server\n"
            "class Noisy(object):\n"
            "    def __init__(self, **kw): pass\n"
            "    def close(self): pass\n"
            "    def run(self, input_file, output_dir, case_id=None, transform=None,\n"
            "            progress=None, **settings):\n"
            "        print('PY_PRINT_MARK')\n"
            "        os.write(1, b'FD1_MARK\\n')\n"
            "        subprocess.run(['echo', 'CHILD_MARK'])\n"
            "        # A child that reads stdin must get EOF, not the client's JSON-RPC input.\n"
            "        subprocess.run([sys.executable, '-c', 'import sys; d = sys.stdin.buffer.read();'\n"
            "                        ' print(\"STDIN_EOF_MARK\" if d == b\"\" else \"STDIN_GOT_DATA\")'],\n"
            "                       timeout=10, check=True)\n"
            "        o = Path(output_dir) / case_id\n"
            "        return types.SimpleNamespace(output_dir=o, tracts_dir=o, qc_summary={})\n"
            "jobs._default_pipeline_factory = Noisy\n"
            "sys.exit(server.main(sys.argv[1:]))\n")
        proc = subprocess.Popen(
            [sys.executable, '-c', script, '--allowed-root', str(self.root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=_subprocess_env())
        watchdog = threading.Timer(120, proc.kill)
        watchdog.start()
        err_chunks = []
        drain = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True)
        drain.start()
        try:
            def send(msg):
                proc.stdin.write((json.dumps(msg) + '\n').encode())
                proc.stdin.flush()

            def read_until(msg_id):
                lines = []
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise AssertionError('server closed stdout before replying')
                    lines.append(line)
                    if json.loads(line).get('id') == msg_id:
                        return lines

            send({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {
                'protocolVersion': '2025-06-18', 'capabilities': {},
                'clientInfo': {'name': 'test', 'version': '0'}}})
            frames = read_until(1)
            send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
            send({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call', 'params': {
                'name': 'wma_parcellate_subject', 'arguments': {
                    'input_file': str(self.data / 'sub-02.vtp'), 'output_dir': str(out),
                    'atlas_dir': str(self.atlas), 'async_mode': False, 'wait_timeout_s': 30}}})
            frames += read_until(2)
            proc.stdin.close()
            rest = proc.stdout.read()
            proc.wait(timeout=60)
            drain.join(30)
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
        frames += rest.splitlines(keepends=True)
        messages = [json.loads(line) for line in frames]  # every stdout line is JSON-RPC
        self.assertTrue(all(m['jsonrpc'] == '2.0' for m in messages))
        reply = [m for m in messages if m.get('id') == 2][0]
        result = json.loads(reply['result']['content'][0]['text'])
        self.assertEqual(result['status'], 'succeeded', result)
        self.assertIn('PY_PRINT_MARK', result['log_tail'])
        stderr = b''.join(err_chunks).decode()
        for mark in ('PY_PRINT_MARK', 'FD1_MARK', 'CHILD_MARK', 'STDIN_EOF_MARK'):
            self.assertIn(mark, stderr)
        self.assertEqual(proc.returncode, 0, stderr)


if __name__ == '__main__':
    unittest.main()
