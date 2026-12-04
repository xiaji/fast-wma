"""Repository contracts checked as tests.

Covers packaging and dependency isolation, no-torch/no-mcp lazy imports, CLI
schema and exit codes, GPU flag-vs-env precedence in the bin/ scripts, typed
SDK annotations that match the QC files the pipeline writes, atlas registry
invariants, tracked env vars, and Markdown link hygiene.
"""

import ast
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import get_args, get_type_hints
import unittest
from unittest.mock import patch

import whitematteranalysis as wma
from whitematteranalysis import atlases, cli
from whitematteranalysis.pipelines import (
    BatchQCSummary,
    BatchResult,
    BatchSubjectRecord,
    ORGConfig,
    ORGParcellationPipeline,
    QCSummary,
    SubjectResult,
)
from whitematteranalysis.pipelines import org as org_module

gpu_config = importlib.import_module('whitematteranalysis.gpu.config')

ROOT = Path(__file__).resolve().parents[1]

_GPU_CLI_MODULES = (
    'whitematteranalysis/pipelines/org.py',
    'bin/wm_cluster_atlas.py',
    'bin/wm_cluster_from_atlas.py',
    'bin/wm_cluster_remove_outliers.py',
    'bin/wm_register_to_atlas_new.py',
    'bin/wm_register_multisubject_faster.py',
)


def _load_pyproject():
    raw = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    try:
        import tomllib
        return tomllib.loads(raw)
    except ImportError:
        pass
    # Minimal Python 3.10 fallback for the sections checked by these contracts.
    def _extract_list(key):
        m = re.search(rf'(?m)^{re.escape(key)}\s*=\s*\[(.*?)\]', raw, re.DOTALL)
        return re.findall(r'"([^"]+)"', m.group(1)) if m else []

    req_py = re.search(r'(?m)^requires-python\s*=\s*"([^"]+)"', raw)
    return {
        'project': {
            'requires-python': req_py.group(1) if req_py else '',
            'dependencies': _extract_list('dependencies'),
            'optional-dependencies': {
                'mcp': _extract_list('mcp'),
                'h5': _extract_list('h5'),
                'gpu': _extract_list('gpu'),
            },
        },
    }


def _subproc_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith('WMA_')}
    prev_py = env.get('PYTHONPATH')
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT)] + ([prev_py] if prev_py else []))
    env['MPLBACKEND'] = 'Agg'
    env.update(extra)
    return env


class PackagingIsolationContractTests(unittest.TestCase):
    def test_requires_python_310_and_excludes_torch_triton_from_default_and_mcp_deps(self):
        data = _load_pyproject()
        proj = data['project']
        self.assertEqual(proj['requires-python'], '>=3.10')

        default_deps = [d.lower() for d in proj['dependencies']]
        for forbidden in ('torch', 'triton'):
            self.assertFalse(
                any(re.match(rf'^{forbidden}\b', d) for d in default_deps),
                f'{forbidden} must not be in default dependencies (never overwrite CUDA PyTorch)',
            )

        mcp_deps = [d.lower() for d in proj['optional-dependencies']['mcp']]
        for forbidden in ('torch', 'triton'):
            self.assertFalse(
                any(re.match(rf'^{forbidden}\b', d) for d in mcp_deps),
                f'{forbidden} must not be in [mcp] optional dependencies',
            )


class LazyImportContractTests(unittest.TestCase):
    def test_all_package_modules_import_without_torch_or_mcp(self):
        # Every public submodule in wma.__all__ plus mcp.{core,jobs,server} must
        # import cleanly when torch and mcp are absent.
        code = (
            "import importlib, sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['triton'] = None\n"
            "sys.modules['mcp'] = None\n"
            "import whitematteranalysis as wma\n"
            "for name in wma.__all__:\n"
            "    if name == '__version__':\n"
            "        continue\n"
            "    getattr(wma, name)\n"
            "for sub in ('core', 'jobs', 'server'):\n"
            "    importlib.import_module(f'whitematteranalysis.mcp.{sub}')\n"
            "print('ALL_MODULES_NO_TORCH_NO_MCP_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn('ALL_MODULES_NO_TORCH_NO_MCP_OK', proc.stdout)


class CLIIntrospectionAndExitCodeContractTests(unittest.TestCase):
    def test_doctor_json_schema_and_error_backend_still_exits_zero(self):
        # When WMA_GPU=on has no usable GPU, `wma doctor --json` exits 0 and
        # reports `effective_backend` starting with "error (".
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "from whitematteranalysis.cli import main\n"
            "raise SystemExit(main(['doctor', '--json']))\n"
        )
        proc = subprocess.run(
            [sys.executable, '-c', code],
            env=_subproc_env(WMA_GPU='on'),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)

        self.assertEqual(
            set(payload.keys()),
            {'package', 'python', 'dependencies', 'threadpoolctl_blas_cap', 'optional', 'runtime'},
        )
        self.assertTrue(
            payload['runtime']['effective_backend'].startswith('error ('),
            f"Expected error backend string, got: {payload['runtime']['effective_backend']!r}",
        )
        self.assertEqual(
            set(payload['runtime']['atlas_cache'].keys()),
            {'enabled', 'path', 'exists', 'writable'},
        )
        self.assertEqual(
            set(payload['optional'].keys()),
            {'h5py', 'triton', 'torch', 'slicer', 'mcp'},
        )

    def test_invalid_cli_args_exit_2_across_primary_commands(self):
        for argv in (
            ['doctor', '--unknown-flag'],
            ['list', '--unknown-flag'],
            ['nonexistent-subcommand'],
        ):
            with self.subTest(argv=argv):
                proc = subprocess.run(
                    [sys.executable, '-m', 'whitematteranalysis', *argv],
                    env=_subproc_env(),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 2, msg=proc.stderr)
                self.assertEqual(proc.stdout, '', msg=f'Expected empty stdout on exit 2: {proc.stdout!r}')
                self.assertTrue(proc.stderr.strip(), 'Expected diagnostic message on stderr')
                self.assertNotIn('Traceback', proc.stderr)

    def test_gpu_cli_scripts_all_use_explicit_flag_tracking_precedence(self):
        # All 6 GPU-accelerated CLI entrypoints must use add_gpu_arguments so
        # omitting -gpu / -gpu_float32 preserves WMA_GPU / WMA_GPU_FLOAT32 while
        # explicit CLI flags override env vars.
        for rel in _GPU_CLI_MODULES:
            path = ROOT / rel
            self.assertTrue(path.is_file(), f'Missing CLI module: {rel}')
            src = path.read_text(encoding='utf-8')
            self.assertIn('add_gpu_arguments', src, f'{rel} must call add_gpu_arguments')
            self.assertIn('apply_gpu_arguments', src, f'{rel} must call apply_gpu_arguments')

        # Verify actual parser precedence behavior.
        import argparse
        parser = argparse.ArgumentParser()
        gpu_config.add_gpu_arguments(parser)
        # _from_env() re-reads every GPU setting, so restore the whole config object.
        saved = dict(vars(gpu_config.config))
        try:
            with patch.dict(os.environ, {'WMA_GPU': 'off', 'WMA_GPU_FLOAT32': '1'}, clear=False):
                gpu_config._from_env()
                # Unspecified flags keep env values.
                gpu_config.apply_gpu_arguments(parser.parse_args([]))
                self.assertIs(gpu_config.config.requested, False)
                self.assertIs(gpu_config.config.float32, True)
                # Explicit -gpu auto overrides WMA_GPU=off.
                gpu_config.apply_gpu_arguments(parser.parse_args(['-gpu', 'auto']))
                self.assertIsNone(gpu_config.config.requested)
        finally:
            vars(gpu_config.config).clear()
            vars(gpu_config.config).update(saved)

    def test_cli_help_text_matches_runtime_defaults(self):
        harden_src = (ROOT / 'bin/wm_harden_transform.py').read_text(encoding='utf-8')
        self.assertIn('BSpline', harden_src)
        self.assertIn('.h5', harden_src)

        cluster_src = (ROOT / 'bin/wm_cluster_from_atlas.py').read_text(encoding='utf-8')
        self.assertIn('default=40', cluster_src)
        self.assertIn('40mm is default', cluster_src)
        self.assertNotIn('60mm is default', cluster_src)


class TypedSDKAndRegistryContractTests(unittest.TestCase):
    def test_org_config_uses_strict_literal_annotations(self):
        hints = get_type_hints(ORGConfig)
        self.assertEqual(get_args(hints['atlas_family']), ('auto', 'org', 'east-west', 'naba'))
        self.assertEqual(get_args(hints['reg_mode']), ('rig', 'nonrig'))
        self.assertEqual(get_args(hints['keep_intermediates']), (0, 1, 2))
        self.assertNotIn(object, hints.values())

        subj_hints = get_type_hints(SubjectResult)
        batch_hints = get_type_hints(BatchResult)
        self.assertIn('qc_summary', subj_hints)
        self.assertIn('tract_paths', subj_hints)
        self.assertIn('summary', batch_hints)
        self.assertTrue(hasattr(ORGParcellationPipeline, 'run_batch'))

    def test_atlas_specs_contract(self):
        self.assertEqual(set(atlases.ATLAS_SPECS.keys()), {'org', 'east-west', 'naba'})
        expected = {
            'org': (33, 8, True),
            'east-west': (34, 8, False),
            'naba': (35, 8, False),
        }
        for fam, (n_hemi, n_comm, cpc_override) in expected.items():
            spec = atlases.ATLAS_SPECS[fam]
            self.assertEqual(len(spec.hemispheric_tracts), n_hemi, fam)
            self.assertEqual(len(spec.commissural_tracts), n_comm, fam)
            self.assertIs(spec.apply_org_cpc_overrides, cpc_override, fam)

    def test_gpu_config_env_vars_are_tracked_by_doctor(self):
        # Every WMA_* env var read in gpu/config.py must be surfaced by cli._TRACKED_ENV_VARS.
        tree = ast.parse((ROOT / 'whitematteranalysis/gpu/config.py').read_text(encoding='utf-8'))
        gpu_envs = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.startswith('WMA_')
            ):
                gpu_envs.add(node.value)
        tracked = set(cli._TRACKED_ENV_VARS)
        self.assertTrue(
            gpu_envs.issubset(tracked),
            f'Untracked gpu/config.py env vars in cli._TRACKED_ENV_VARS: {sorted(gpu_envs - tracked)}',
        )

    def test_public_cli_helpers_carry_return_annotations(self):
        for name in dir(cli):
            if name.startswith(('collect_', 'format_')):
                fn = getattr(cli, name)
                if callable(fn):
                    hints = getattr(fn, '__annotations__', {})
                    self.assertIn(
                        'return',
                        hints,
                        f'whitematteranalysis.cli.{name} must declare a return type annotation',
                    )


    def test_qc_typeddicts_match_the_keys_the_pipeline_writes(self):
        # The TypedDicts document qc_summary.json and batch_qc_summary.json:
        # compare them with the dict literals that build those files.
        tree = ast.parse(inspect.getsource(org_module))
        literal_keys = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict) and node.keys and all(
                    isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys):
                literal_keys.append({k.value for k in node.keys})

        def written(marker):
            found = [keys for keys in literal_keys if marker <= keys]
            self.assertTrue(found, f'no dict literal with keys {sorted(marker)} in pipelines/org.py')
            return found

        for keys in written({'case_id', 'hardening_backend', 'tracts'}):
            self.assertEqual(keys, set(QCSummary.__annotations__))
        for keys in written({'index', 'case_id', 'status'}):
            self.assertLessEqual(keys, set(BatchSubjectRecord.__annotations__))
        for keys in written({'total_subjects', 'subjects'}):
            self.assertEqual(keys, set(BatchQCSummary.__annotations__))


class ArchitectureAndOptionalDepLintTests(unittest.TestCase):
    def test_optional_deps_stay_lazy_and_tests_import_without_h5py(self):
        # Optional extras (torch, triton, h5py, mcp) must never be imported
        # unconditionally at module top level in core/mcp packages, and MCP
        # tests must import cleanly when h5py is absent.
        optional_mods = {'torch', 'triton', 'h5py', 'mcp'}
        for py_path in sorted((ROOT / 'whitematteranalysis').rglob('*.py')):
            if 'gpu' in py_path.parts:
                continue
            tree = ast.parse(py_path.read_text(encoding='utf-8'))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split('.')[0]
                        self.assertNotIn(
                            top,
                            optional_mods,
                            f'Top-level optional import {top!r} in {py_path.relative_to(ROOT)}',
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split('.')[0]
                    self.assertNotIn(
                        top,
                        optional_mods,
                        f'Top-level optional import {top!r} in {py_path.relative_to(ROOT)}',
                    )

        code = (
            "import sys\n"
            "for mod in ('torch', 'triton', 'h5py', 'mcp'):\n"
            "    sys.modules[mod] = None\n"
            "import whitematteranalysis.mcp.core\n"
            "import whitematteranalysis.mcp.jobs\n"
            "import test_mcp_server\n"
            "print('NO_OPTIONAL_DEPS_OK')\n"
        )
        env = _subproc_env()
        env['PYTHONPATH'] = f"{ROOT}{os.pathsep}{ROOT / 'tests'}"
        proc = subprocess.run(
            [sys.executable, '-c', code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn('NO_OPTIONAL_DEPS_OK', proc.stdout)

    def test_mcp_does_not_import_private_helpers_from_sibling_packages(self):
        legacy_allowlist = {
            ('..pipelines.org', '_collect_tract_tasks'),
            ('..pipelines.org', '_validate_case_id'),
        }
        for py_path in sorted((ROOT / 'whitematteranalysis/mcp').glob('*.py')):
            tree = ast.parse(py_path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level >= 2 and node.module:
                    mod_key = ('.' * node.level) + node.module
                    for alias in node.names:
                        if alias.name.startswith('_') and (mod_key, alias.name) not in legacy_allowlist:
                            self.fail(
                                f'{py_path.relative_to(ROOT)} imports private helper '
                                f'{alias.name!r} from {mod_key!r}; expose a shared helper instead'
                            )


def _tracked_markdown():
    """Markdown files under version control (top-level and doc/ without git)."""
    try:
        out = subprocess.run(['git', 'ls-files', '-z', '*.md'], cwd=ROOT, capture_output=True,
                             check=True, timeout=30).stdout.decode()
        files = [ROOT / p for p in out.split('\0') if p]
    except (OSError, subprocess.SubprocessError):
        files = []
    return files or sorted(ROOT.glob('*.md')) + sorted((ROOT / 'doc').rglob('*.md'))


class DocHygieneContractTests(unittest.TestCase):
    def test_no_local_file_uris_or_broken_relative_links_in_markdown(self):
        md_files = [p for p in _tracked_markdown() if p.is_file()]
        self.assertTrue(md_files)
        link_re = re.compile(r'\[[^\]]+\]\(([^)]+)\)')
        for md in md_files:
            text = md.read_text(encoding='utf-8')
            self.assertNotIn('file:///', text, f'Local file:/// URI found in {md.relative_to(ROOT)}')
            for target in link_re.findall(text):
                if target.startswith(('http://', 'https://', 'mailto:', '#')):
                    continue
                rel_path = target.split('#', 1)[0]
                if not rel_path:
                    continue
                resolved = (md.parent / rel_path).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f'Broken relative link {target!r} in {md.relative_to(ROOT)}',
                )

    def test_manifest_includes_existing_files(self):
        manifest_text = (ROOT / 'MANIFEST.in').read_text(encoding='utf-8')
        for line in manifest_text.splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[0] == 'include' and '*' not in parts[1]:
                self.assertTrue(
                    (ROOT / parts[1]).exists(),
                    f'MANIFEST.in includes missing file: {parts[1]}',
                )


if __name__ == '__main__':
    unittest.main()
