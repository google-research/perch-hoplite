# coding=utf-8
# Copyright 2026 The Perch Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# coding=utf-8
"""Wrapper for downloading and staging model files from Zenodo.

The Zenodo sibling of `hf_hub.py` and `kaggle_hub.py`. It fetches files from
Zenodo records (verifying SHA-256 digests when known and caching locally) or
resolves local and remote `epath` storage paths — **format-agnostic**, so model
classes consume local POSIX paths without embedding download or staging logic.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import pathlib
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid

from absl import logging
from etils import epath

ZENODO_FILE_URL = (
    'https://zenodo.org/records/{record_id}/files/{filename}?download=1'
)
BIRDNET_V3_RECORD_ID = '24362980'
DEFAULT_TIMEOUT_S = 60.0
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024

KNOWN_SHA256: dict[tuple[str, str], str] = {
    (
        BIRDNET_V3_RECORD_ID,
        'BirdNET+_V3.0_Global_12K_FP16.onnx',
    ): 'ae9c42ae50e39f4d70fb1e5a90549456f8357a183450b60afb88d3f1061f8928',
    (
        BIRDNET_V3_RECORD_ID,
        'BirdNET+_V3.0_Global_12K_Labels.csv',
    ): '88d976477fac81127ac8ac4c215c37749d0a6537944112ea606d321317cb7640',
}

_ZENODO_URL_RE = re.compile(r'^https?://zenodo\.org/records/(\d+)/?$')
_CACHE_LOCK = threading.Lock()
_DEFAULT_CACHE_DIR: epath.Path | None = None


def parse_record_id(model_path: str) -> str | None:
  """Extracts a Zenodo record ID from `zenodo:<id>` or a Zenodo record URL."""
  if model_path.startswith('zenodo:'):
    record_id = model_path.removeprefix('zenodo:').strip()
    if record_id.isdigit():
      return record_id
    raise ValueError(f'Invalid Zenodo record specifier: {model_path!r}')
  match = _ZENODO_URL_RE.match(model_path)
  if match:
    return match.group(1)
  return None


def _is_local_file(path: epath.Path) -> bool:
  """Returns True if `path` exists as a regular file on the local filesystem."""
  try:
    return pathlib.Path(path.as_posix()).is_file()
  except OSError:
    return False


def _sha256_file(path: epath.Path) -> str:
  """Computes the lowercase hex SHA-256 digest of `path`."""
  hasher = hashlib.sha256()
  with path.open('rb') as f:
    while True:
      chunk = f.read(_DOWNLOAD_CHUNK_BYTES)
      if not chunk:
        break
      hasher.update(chunk)
  return hasher.hexdigest()


def get_cache_dir(record_id: str | int | None = None) -> epath.Path:
  """Returns the local cache directory for Zenodo downloads.

  Uses `PERCH_ZENODO_CACHE_DIR` when set; otherwise lazily creates a
  user-private temporary directory via `tempfile.mkdtemp` (cleaned up on
  process exit).

  Args:
    record_id: Optional Zenodo record ID used as a subdirectory.

  Returns:
    An `epath.Path` pointing to the cache directory.
  """
  env_dir = os.environ.get('PERCH_ZENODO_CACHE_DIR')
  if env_dir:
    base = epath.Path(env_dir).expanduser()
  else:
    global _DEFAULT_CACHE_DIR
    with _CACHE_LOCK:
      if _DEFAULT_CACHE_DIR is None or not _DEFAULT_CACHE_DIR.is_dir():
        tmp_dir = tempfile.mkdtemp(prefix='perch_hoplite_zenodo_')
        atexit.register(shutil.rmtree, tmp_dir, ignore_errors=True)
        _DEFAULT_CACHE_DIR = epath.Path(tmp_dir)
      base = _DEFAULT_CACHE_DIR
  if record_id is not None:
    return base / str(record_id)
  return base


def download(
    record_id: str | int,
    filename: str,
    local_dir: epath.PathLike | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    expected_sha256: str | None = None,
) -> str:
  """Downloads `filename` from Zenodo `record_id` and returns the local path.

  Files are streamed using `urllib.request.urlopen(..., timeout=timeout_s)`
  into a `.part` temporary file and atomically moved into place only after any
  expected SHA-256 digest matches.

  Args:
    record_id: Numeric Zenodo record ID (e.g. `'24362980'`).
    filename: Name of the file within the Zenodo record.
    local_dir: Optional directory to place the downloaded file in.
    timeout_s: Socket timeout in seconds for network operations.
    expected_sha256: Optional expected hex SHA-256 digest. Defaults to the
      pinned digest in `KNOWN_SHA256` when available.

  Returns:
    Local POSIX path to the cached or downloaded file.

  Raises:
    FileNotFoundError: If the requested file returns HTTP 404 on Zenodo.
    ValueError: If the file fails SHA-256 integrity verification.
  """
  record_id_str = str(record_id)
  digest = (
      expected_sha256.lower().strip()
      if expected_sha256 is not None
      else KNOWN_SHA256.get((record_id_str, filename))
  )

  target_dir = (
      epath.Path(local_dir).expanduser()
      if local_dir is not None
      else get_cache_dir(record_id_str)
  )
  dst_path = target_dir / filename
  if dst_path.is_file():
    if digest is not None:
      actual_sha256 = _sha256_file(dst_path)
      if actual_sha256 != digest:
        raise ValueError(
            f'SHA-256 checksum mismatch for cached file {dst_path}: expected'
            f' {digest}, got {actual_sha256}.'
        )
    return dst_path.as_posix()

  target_dir.mkdir(parents=True, exist_ok=True)
  url = ZENODO_FILE_URL.format(
      record_id=record_id_str, filename=urllib.parse.quote(filename)
  )
  logging.info(
      'Downloading %s from Zenodo record %s (%s)',
      filename,
      record_id_str,
      url,
  )
  tmp_path = target_dir / f'.{filename}.{uuid.uuid4().hex}.part'
  hasher = hashlib.sha256()
  try:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:
      with tmp_path.open('wb') as out_file:
        while True:
          chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
          if not chunk:
            break
          out_file.write(chunk)
          hasher.update(chunk)
    if digest is not None:
      actual_sha256 = hasher.hexdigest()
      if actual_sha256 != digest:
        raise ValueError(
            f'SHA-256 checksum mismatch for {filename!r} from Zenodo record'
            f' {record_id_str}: expected {digest}, got {actual_sha256}.'
        )
    tmp_path.replace(dst_path)
  except BaseException as e:
    tmp_path.unlink(missing_ok=True)
    if isinstance(e, urllib.error.HTTPError) and e.code == 404:
      raise FileNotFoundError(
          f'File {filename!r} not found in Zenodo record {record_id_str}'
          f' ({url})'
      ) from e
    raise
  return dst_path.as_posix()


def resolve_local_file(file_path: epath.PathLike) -> str:
  """Resolves a local or remote `epath` file path to a local POSIX path."""
  src = epath.Path(file_path).expanduser()
  if _is_local_file(src):
    return src.as_posix()
  if not src.is_file():
    raise FileNotFoundError(f'Model file not found: {file_path}')

  parent_key = hashlib.sha256(
      src.parent.as_posix().encode('utf-8')
  ).hexdigest()[:16]
  stage_dir = get_cache_dir() / 'staged' / parent_key
  dst = stage_dir / src.name
  with _CACHE_LOCK:
    if _is_local_file(dst):
      return dst.as_posix()
    stage_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = stage_dir / f'.{src.name}.{uuid.uuid4().hex}.part'
    try:
      src.copy(tmp_path)
      tmp_path.replace(dst)
    except BaseException:
      tmp_path.unlink(missing_ok=True)
      raise
  return dst.as_posix()


def resolve_file(
    model_path: epath.PathLike,
    filename: str,
    default_record_id: str | int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    expected_sha256: str | None = None,
) -> str:
  """Resolves `filename` from a Zenodo record, local dir, or remote storage.

  Args:
    model_path: Empty string (uses `default_record_id`), `'zenodo:<id>'`, a
      Zenodo record URL, or a local/`epath` directory path (including relative
      paths and remote storage URIs).
    filename: File name to resolve within the Zenodo record or directory.
    default_record_id: Zenodo record ID to use when `model_path` is empty.
    timeout_s: Socket timeout in seconds for Zenodo downloads.
    expected_sha256: Optional expected hex SHA-256 digest for Zenodo downloads.

  Returns:
    Local POSIX path to the resolved or downloaded file.
  """
  model_path_str = os.fspath(model_path)
  if not model_path_str:
    if default_record_id is None:
      raise ValueError(
          'model_path is empty and no default_record_id was provided.'
      )
    return download(
        default_record_id,
        filename,
        timeout_s=timeout_s,
        expected_sha256=expected_sha256,
    )

  record_id = parse_record_id(model_path_str)
  if record_id is not None:
    return download(
        record_id,
        filename,
        timeout_s=timeout_s,
        expected_sha256=expected_sha256,
    )

  return resolve_local_file(epath.Path(model_path_str).expanduser() / filename)
