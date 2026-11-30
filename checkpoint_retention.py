"""Opt-in retention for NEW experiments; never discovers/deletes historical checkpoints.

Writers receive an empty inference/ directory and (recovery only) resume/ directory.
Verification must reload those artifacts and return literal True before publication.
Metadata commit is atomic; superseded objects are removed only after hash validation.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import time
import uuid

GiB = 2**30
SCHEMA = 'dimasr-checkpoint-retention-v1'


def _json(path, data):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _safe_tree(path):
    """Reject links/special files, including broken links; never traverse them."""
    if stat.S_ISLNK(path.lstat().st_mode):
        raise ValueError(f'Symlink forbidden: {path}')
    if not path.is_dir():
        raise ValueError(f'Expected directory: {path}')
    files = []
    for base, dirs, names in os.walk(path, followlinks=False):
        for name in dirs + names:
            item = Path(base) / name
            mode = item.lstat().st_mode
            if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ValueError(f'Link/special file forbidden: {item}')
            if stat.S_ISREG(mode):
                files.append(item)
    return sorted(files)


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _inventory(path):
    return {str(p.relative_to(path)): {'bytes': p.stat().st_size,
                                     'sha256': _digest(p)}
            for p in _safe_tree(path)}


class CheckpointStore:
    """Single-writer, explicit ownership, finite default free-space reserve.

    ``create=True`` requires a nonexistent directory. Opening an existing store
    requires this module's ownership marker; legacy checkpoints are never adopted.
    ``estimated_bytes`` covers the new checkpoint's peak staging footprint; callers
    must include temporary serialization overhead. Existing objects stay intact
    if writing, verification, or disk checks fail.
    """

    def __init__(self, root, *, create=False, reserve_bytes=12 * GiB):
        raw = Path(root).absolute()
        for p in [raw, *raw.parents]:
            if p.is_symlink():
                raise ValueError(f'Symlink ancestor forbidden: {p}')
        if reserve_bytes < 0:
            raise ValueError('Negative reserve')
        if create:
            raw.mkdir(parents=False, exist_ok=False)
            (raw / 'objects').mkdir()
            (raw / 'staging').mkdir()
            _json(raw / 'store.json', {'schema': SCHEMA, 'id': uuid.uuid4().hex,
                                      'recovery': None, 'best': None,
                                      'production': {}, 'retired': []})
        self.root = raw
        self.reserve_bytes = int(reserve_bytes)
        self._state()  # Fail closed for an unowned/historical directory.

    def _state(self):
        for p in [self.root, *self.root.parents, self.root / 'store.json', self.root / 'objects',
                  self.root / 'staging', self.root / 'writer.lock', self.root / 'audit.jsonl']:
            if p.is_symlink():
                raise ValueError(f'Symlink forbidden: {p}')
        value = json.loads((self.root / 'store.json').read_text())
        if value.get('schema') != SCHEMA:
            raise ValueError('Unrecognized store; historical checkpoints cannot be adopted')
        return value

    @contextlib.contextmanager
    def _lock(self):
        self._state()
        with (self.root / 'writer.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def _event(self, value):
        with (self.root / 'audit.jsonl').open('a') as stream:
            stream.write(json.dumps({'time_unix': time.time(), **value}) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def _object(self, token):
        if not isinstance(token, str) or len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
            raise ValueError('Invalid owned object ID')
        return self.root / 'objects' / token

    def _verified_object(self, token):
        folder = self._object(token)
        _safe_tree(folder)
        meta = json.loads((folder / 'manifest.json').read_text())
        if meta.get('owner') != self._state()['id'] or meta.get('object') != token:
            raise ValueError('Object ownership mismatch')
        actual = _inventory(folder)
        actual.pop('manifest.json')
        if actual != meta['files']:
            raise ValueError(f'Artifact changed since verification: {folder}')
        return folder, meta

    def require_space(self, estimated_bytes):
        if estimated_bytes < 0:
            raise ValueError('Negative footprint estimate')
        free = shutil.disk_usage(self.root).free
        needed = self.reserve_bytes + int(estimated_bytes)
        if free < needed:
            raise OSError(f'Insufficient storage: {free} bytes free, {needed} required')
        return free

    def publish(self, kind, *, write_inference, verify, estimated_bytes,
                write_resume=None, metric=None, name=None, metadata=None):
        """Save recovery, lower-is-better best, or immutable named production model.

        ``verify(inference_path, resume_path_or_None)`` must return True after a
        real reload and equivalence/state check. The store additionally hashes
        every output and validates ownership before deleting older objects.
        ``best`` and ``production`` cannot contain resume artifacts through this
        API. Never put optimizer/RNG states in the inference writer.
        """
        if kind not in ('recovery', 'best', 'production'):
            raise ValueError('Invalid checkpoint kind')
        if kind == 'recovery' and write_resume is None:
            raise ValueError('Recovery requires separate resume writer')
        if kind != 'recovery' and write_resume is not None:
            raise ValueError('Resume states belong only to rolling recovery')
        if kind == 'best' and (metric is None or not math.isfinite(float(metric))):
            raise ValueError('Best requires finite validation metric')
        if kind == 'production' and (not isinstance(name, str) or not name):
            raise ValueError('Production requires immutable name')
        with self._lock():
            state = self._state()
            if state.get('completed'):
                raise RuntimeError('Completed store is sealed; create a new run')
            if kind == 'production' and name in state['production']:
                raise FileExistsError('Protected production name already exists')
            if kind == 'best' and state['best'] and metric >= state['best']['metric']:
                return None
            self.require_space(estimated_bytes)
            token = uuid.uuid4().hex
            stage = self.root / 'staging' / token
            stage.mkdir()
            inference = stage / 'inference'
            inference.mkdir()
            resume = stage / 'resume' if kind == 'recovery' else None
            try:
                write_inference(inference)
                if resume:
                    resume.mkdir()
                    write_resume(resume)
                if not _safe_tree(inference) or (resume and not _safe_tree(resume)):
                    raise ValueError('Empty inference or recovery state')
                if verify(inference, resume) is not True:
                    raise ValueError('Reload/equivalence verification failed')
                files = _inventory(stage)
                # A bad footprint estimate may consume reserve; preserve the stage,
                # stop publication/deletion, and let the operator resolve it.
                self.require_space(0)
                _json(stage / 'manifest.json', {'owner': state['id'], 'object': token,
                      'kind': kind, 'metric': metric, 'name': name,
                      'metadata': metadata or {}, 'files': files})
                target = self._object(token)
                stage.rename(target)
                previous = None
                if kind == 'production':
                    state['production'][name] = token
                else:
                    previous = state[kind]
                    previous = previous['object'] if kind == 'best' and previous else previous
                    state[kind] = {'object': token, 'metric': metric} if kind == 'best' else token
                if previous:
                    state['retired'].append(previous)
                _json(self.root / 'store.json', state)
                self._event({'event': 'published', 'kind': kind, 'object': token,
                             'previous': previous, 'inference_bytes': sum(v['bytes'] for k,v in files.items() if k.startswith('inference/')),
                             'resume_bytes': sum(v['bytes'] for k,v in files.items() if k.startswith('resume/'))})
                self._prune_locked()
                return target / 'inference'
            except Exception as exc:
                self._event({'event': 'failed_or_incomplete', 'object': token,
                             'error': repr(exc), 'retained_for_investigation': True})
                raise

    def _prune_locked(self):
        state = self._state()
        protected = set(state['production'].values())
        if state['recovery']:
            protected.add(state['recovery'])
        if state['best']:
            protected.add(state['best']['object'])
        # Validate every active artifact before deleting even one retired object.
        for token in protected:
            self._verified_object(token)
        for token in list(state['retired']):
            if token in protected:
                raise ValueError('Protected checkpoint appears in retirement list')
            folder, manifest = self._verified_object(token)
            self._event({'event': 'delete_verified_obsolete', 'path': str(folder),
                         'object': token, 'files': manifest['files'],
                         'resumption_effect': 'Superseded rolling state or obsolete best; current recovery and best preserved'})
            shutil.rmtree(folder)
            state['retired'].remove(token)
            _json(self.root / 'store.json', state)

    def prune(self):
        """Retry verified retired objects; never auto-delete unknown staging files."""
        with self._lock():
            self._prune_locked()

    def finish(self, *, keep_recovery=False):
        """Seal a completed run and optionally discard only its rolling resume state.

        Requires a separately verified best/production inference object. Dropping
        recovery deliberately removes exact optimizer/RNG resumption; inference
        remains reproducible. The tradeoff is logged before deletion.
        """
        with self._lock():
            state = self._state()
            if not state['best'] and not state['production']:
                raise ValueError('Completion requires protected inference artifacts')
            if not keep_recovery and state['recovery']:
                token = state['recovery']
                self._verified_object(token)
                state['retired'].append(token)
                state['recovery'] = None
                self._event({'event': 'completed_run_drop_resume', 'object': token,
                             'tradeoff': 'Exact optimizer/RNG continuation removed; verified best/production inference retained'})
            state['completed'] = True
            _json(self.root / 'store.json', state)
            self._prune_locked()

    def usage(self):
        """Return allocated/logical usage; no APFS clone savings assumptions."""
        files = _safe_tree(self.root)
        return {'root': str(self.root), 'logical_bytes': sum(p.stat().st_size for p in files),
                'allocated_bytes': sum(p.stat().st_blocks * 512 for p in files),
                'free_bytes': shutil.disk_usage(self.root).free,
                'reserve_bytes': self.reserve_bytes, 'files': len(files)}
