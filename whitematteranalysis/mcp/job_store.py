"""A JSON file that keeps the MCP job table across server restarts.

One server owns a store at a time: it takes an exclusive lock on
``<store>.lock`` before it reads the file, and keeps the lock until it exits. A
server that cannot take the lock (another server holds it, or the file system
has no locks) runs without persistence and does not read or write the file.

Writes are atomic (a temporary file in the same directory, then
``os.replace``) and never raise: a failed write is printed and the job goes on.
"""

import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid

STORE_VERSION = 1
DISABLED_VALUES = ('off', 'none', '0', 'false')


def default_store_path():
    """``$XDG_STATE_HOME/wma/mcp-jobs.json`` (``%LOCALAPPDATA%`` on Windows),
    else ``~/.local/state/wma/mcp-jobs.json``."""
    base = os.environ.get('LOCALAPPDATA') if os.name == 'nt' else os.environ.get('XDG_STATE_HOME')
    if not base:
        base = Path.home() / '.local' / 'state'
    return Path(base) / 'wma' / 'mcp-jobs.json'


def _warn(message):
    print(f'wma mcp: warning: {message}', file=sys.stderr)


class JobStore(object):
    """Owner of one job-table file. ``info`` says whether persistence is on."""

    def __init__(self, path):
        self.path = Path(path).expanduser()
        self._lock_fd = None
        self._last_written_data = None
        self._last_written_path = None
        self.info = {'path': str(self.path), 'persistent': False, 'reason': None,
                     'restored_jobs': 0, 'marked_failed': 0}

    def open(self):
        """Take the lock and return the stored job records (oldest first).

        Returns ``None`` when the store cannot be used; ``info['reason']`` says why.
        """
        try:
            import fcntl
        except ImportError:
            return self._disable('file locks are not available on this platform')
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(str(self.path) + '.lock', os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            return self._disable(f'cannot create the store directory or lock file: {exc}')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:  # held by another server, or no flock (some NFS mounts)
            os.close(fd)
            return self._disable(f'another wma mcp server uses this store, or the file '
                                 f'system has no locks ({exc})')
        self._lock_fd = fd
        records = self._read()
        if records is None:
            self.close()
            return None
        self.info['persistent'] = True
        return records

    def save(self, records, fsync=True):
        """Write ``records`` atomically; return True on success. Never raises."""
        if self._lock_fd is None:
            return False
        try:
            data = json.dumps({'version': STORE_VERSION, 'jobs': records},
                              default=str, indent=1)
        except Exception as exc:
            _warn(f'could not save the job table to {self.path}: {exc}')
            return False
        return self.save_serialized(data, fsync=fsync)

    def save_serialized(self, data, fsync=True):
        """Atomically persist pre-serialized JSON ``data``, skipping identical consecutive payloads."""
        if self._lock_fd is None:
            return False
        target_str = str(self.path)
        if (self._last_written_data == data
                and self._last_written_path == target_str
                and self.path.is_file()):
            return True
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(prefix='.mcp-jobs-', suffix='.tmp',
                                       dir=str(self.path.parent))
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:  # mkstemp: mode 0600
                handle.write(data)
                handle.flush()
                if fsync:
                    os.fsync(handle.fileno())
            os.replace(tmp, target_str)
            self._last_written_data = data
            self._last_written_path = target_str
            return True
        except Exception as exc:  # the job must not fail because the table was not saved
            self._last_written_data = None
            _warn(f'could not save the job table to {self.path}: {exc}')
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            return False

    def close(self):
        """Release the lock (the process exit also releases it)."""
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    # ----- internals --------------------------------------------------
    def _disable(self, reason):
        self.info['reason'] = reason
        _warn(f'job table is not kept across restarts: {reason}')
        return None

    def _read(self):
        """Stored records, [] for no file, None if the file must not be touched."""
        try:
            raw = self.path.read_text(encoding='utf-8')
        except FileNotFoundError:
            return []
        except OSError as exc:
            return self._disable(f'cannot read {self.path}: {exc}')
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError('store root is not a JSON object')
            version = data.get('version')
        except (ValueError, AttributeError, TypeError) as exc:
            return self._set_aside(f'unreadable ({exc})')
        if version != STORE_VERSION:
            # A newer server may have written it: keep it as it is.
            return self._disable(f'{self.path} has store version {version!r}; this server '
                                 f'reads version {STORE_VERSION}')
        try:
            records = data['jobs']
            if not isinstance(records, list):
                raise ValueError('"jobs" is not a list')
        except (ValueError, KeyError, TypeError) as exc:
            return self._set_aside(f'unreadable ({exc})')
        return [r for r in records if isinstance(r, dict) and r.get('job_id')]

    def _set_aside(self, why):
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        aside = self.path.with_name(f'{self.path.name}.corrupt-{stamp}-{uuid.uuid4().hex[:6]}')
        try:
            os.replace(str(self.path), str(aside))
        except OSError as exc:
            return self._disable(f'{self.path} is {why} and cannot be moved aside: {exc}')
        _warn(f'{self.path} is {why}; moved it to {aside} and started an empty job table')
        return []
