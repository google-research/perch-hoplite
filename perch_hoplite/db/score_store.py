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

"""Backend-independent dense per-window classifier score storage.

This module implements `ScoreStore` and `ScoreStorageMixin` for managing named,
fixed-vocabulary per-window classifier score sets across Hoplite database
backends (e.g. `SQLiteUSearchDB`, `InMemoryGraphSearchDB`, and
`DuckDBUSearchDB`).

Chunk payloads are delegated to a pluggable `ScoreChunkStorage` backend (see
`score_chunk_storage.py`, e.g. on-disk Parquet files or in-memory Arrow tables),
while relational chunk membership is tracked via `ScoreMetadataAdapter`.

Each score chunk table contains columns:
  `recording_id` (int64), `start_time` (float64), `end_time` (float64),
  followed by one float16 (or float32) column per class in the score set's
  fixed, ordered class vocabulary.
"""

from __future__ import annotations

import bisect
import collections
from collections.abc import Mapping, Sequence
import dataclasses
import datetime as dt
import re
import types
from typing import Any, Literal, Protocol

from ml_collections import config_dict
import numpy as np
import pandas as pd
from perch_hoplite.db import datatypes
from perch_hoplite.db import interface
from perch_hoplite.db import score_chunk_storage
import pyarrow as pa

SCORES_DIRNAME = score_chunk_storage.SCORES_DIRNAME
SCORE_SETS_METADATA_KEY = 'score_sets'
SCORE_CHUNKS_TABLE = 'hoplite_score_chunks'
DEFAULT_SCORE_SET = 'default'

_SCORE_SET_NAME_RE = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9._-]*$')
_RESERVED_SCORE_COLUMNS = frozenset({'recording_id', 'start_time', 'end_time'})
SUPPORTED_SCORE_DTYPES = types.MappingProxyType({
    'float16': np.float16,
    'float32': np.float32,
})
_DTYPE_TO_NAME = types.MappingProxyType({
    np.float16: 'float16',
    np.float32: 'float32',
})


def _validate_score_set_name(score_set: str) -> None:
  if not score_set or not _SCORE_SET_NAME_RE.match(score_set):
    raise ValueError(
        f'Invalid score_set name {score_set!r}. Must start with an alphanumeric'
        ' character and contain only letters, digits, `.`, `_`, or `-`.'
    )


def _normalize_dtype_name(dtype: type[Any] | str) -> str:
  """Normalizes a score scalar dtype or name to `'float16'` or `'float32'`."""
  if isinstance(dtype, str):
    if dtype not in SUPPORTED_SCORE_DTYPES:
      raise ValueError(
          f'Unsupported score dtype {dtype!r}. Supported:'
          f' {sorted(SUPPORTED_SCORE_DTYPES)}.'
      )
    return dtype
  np_type = np.dtype(dtype).type
  if np_type not in _DTYPE_TO_NAME:
    raise ValueError(
        f'Unsupported score dtype {dtype!r}. Supported:'
        f' {sorted(SUPPORTED_SCORE_DTYPES)}.'
    )
  return _DTYPE_TO_NAME[np_type]


def _validate_class_labels(classes: Sequence[str]) -> tuple[str, ...]:
  """Validates and normalizes a score set's ordered class vocabulary."""
  labels = tuple(classes)
  if not labels:
    raise ValueError('`classes` must be a non-empty sequence of strings.')
  seen = set()
  for label in labels:
    if not isinstance(label, str) or not label:
      raise ValueError(
          f'Each class label must be a non-empty string; got {label!r}.'
      )
    if label in _RESERVED_SCORE_COLUMNS:
      raise ValueError(
          f'Class label {label!r} collides with reserved score column name.'
      )
    if label in seen:
      raise ValueError(f'Duplicate class label found: {label!r}.')
    seen.add(label)
  return labels


def _to_utc_datetime(value: dt.datetime) -> dt.datetime:
  """Normalizes a datetime to UTC for consistent comparisons and binning."""
  if value.tzinfo is None:
    return value.replace(tzinfo=dt.timezone.utc)
  return value.astimezone(dt.timezone.utc)


def _compute_date_bin(
    value: dt.datetime | None,
    date_bins: Literal['day', 'week'] | Sequence[tuple[dt.datetime, str]],
    sorted_explicit_starts: Sequence[dt.datetime] | None = None,
    sorted_explicit_labels: Sequence[str] | None = None,
) -> Any:
  """Computes the date bin label for a recording datetime, or None."""
  if value is None:
    return None
  utc_dt = _to_utc_datetime(value)
  if isinstance(date_bins, str):
    if date_bins == 'day':
      return dt.datetime(
          utc_dt.year, utc_dt.month, utc_dt.day, tzinfo=dt.timezone.utc
      )
    if date_bins == 'week':
      monday = utc_dt - dt.timedelta(days=utc_dt.weekday())
      return dt.datetime(
          monday.year, monday.month, monday.day, tzinfo=dt.timezone.utc
      )
    raise ValueError(
        f'Unsupported date_bins {date_bins!r}. Expected "day", "week", or a'
        ' sequence of (datetime, label) pairs.'
    )

  assert sorted_explicit_starts is not None
  assert sorted_explicit_labels is not None
  idx = bisect.bisect_right(sorted_explicit_starts, utc_dt) - 1
  if idx < 0:
    return None
  return sorted_explicit_labels[idx]


def _prepare_explicit_date_bins(
    date_bins: (
        Literal['day', 'week'] | Sequence[tuple[dt.datetime, str]] | None
    ),
) -> tuple[list[dt.datetime] | None, list[str] | None]:
  """Validates and sorts explicit `(bin_start, label)` pairs if provided."""
  if date_bins is None or isinstance(date_bins, str):
    if isinstance(date_bins, str) and date_bins not in ('day', 'week'):
      raise ValueError(
          f'Unsupported date_bins {date_bins!r}. Expected "day", "week", or a'
          ' sequence of (datetime, label) pairs.'
      )
    return None, None
  pairs = sorted(
      [(_to_utc_datetime(start), str(label)) for start, label in date_bins],
      key=lambda item: item[0],
  )
  return [p[0] for p in pairs], [p[1] for p in pairs]


def _deterministic_row_hash(
    recording_ids: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    random_seed: float,
) -> np.ndarray:
  """Computes a fast, deterministic uint64 hash per scored window row."""
  seed_bits = np.uint64(
      np.frombuffer(np.float64(random_seed).tobytes(), dtype=np.uint64)[0]
  )
  h = np.asarray(recording_ids, dtype=np.uint64) ^ (
      seed_bits * np.uint64(0x9E3779B97F4A7C15)
  )
  s_bits = np.ascontiguousarray(start_times, dtype=np.float64).view(np.uint64)
  e_bits = np.ascontiguousarray(end_times, dtype=np.float64).view(np.uint64)
  with np.errstate(over='ignore'):
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h ^= s_bits
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h ^= e_bits
    h = (h ^ (h >> np.uint64(31))) * np.uint64(0xD6E8FEB86659FD93)
    h ^= h >> np.uint64(32)
  return h


def _safe_sort_key(value: Any) -> tuple[bool, Any]:
  """Sort key that safely places None values without raising TypeError."""
  if isinstance(value, tuple):
    return (False, tuple(_safe_sort_key(v) for v in value))
  return (value is None, '' if value is None else value)


def _arrow_score_type(dtype_name: str) -> pa.DataType:
  if dtype_name == 'float16':
    return pa.float16()
  if dtype_name == 'float32':
    return pa.float32()
  raise ValueError(f'Unsupported score dtype: {dtype_name!r}')


def _build_scores_arrow_table(
    recording_ids: Sequence[int] | np.ndarray,
    start_times: Sequence[float] | np.ndarray,
    end_times: Sequence[float] | np.ndarray,
    scores: np.ndarray,
    class_labels: Sequence[str],
    dtype_name: str,
) -> pa.Table:
  """Builds a PyArrow Table for a score chunk."""
  np_dtype = SUPPORTED_SCORE_DTYPES[dtype_name]
  pa_dtype = _arrow_score_type(dtype_name)
  scores_typed = np.asarray(scores, dtype=np_dtype)
  arrays = [
      pa.array(np.asarray(recording_ids, dtype=np.int64), type=pa.int64()),
      pa.array(np.asarray(start_times, dtype=np.float64), type=pa.float64()),
      pa.array(np.asarray(end_times, dtype=np.float64), type=pa.float64()),
  ]
  names = ['recording_id', 'start_time', 'end_time']
  for i, class_name in enumerate(class_labels):
    arrays.append(pa.array(scores_typed[:, i], type=pa_dtype))
    names.append(class_name)
  return pa.Table.from_arrays(arrays, names=names)


def _empty_score_batch(
    class_labels: Sequence[str],
    dtype_name: str = 'float16',
) -> datatypes.ScoreBatch:
  return datatypes.ScoreBatch(
      deployment_ids=np.zeros((0,), dtype=np.int64),
      recording_ids=np.zeros((0,), dtype=np.int64),
      start_times=np.zeros((0,), dtype=np.float64),
      end_times=np.zeros((0,), dtype=np.float64),
      scores=np.zeros(
          (0, len(class_labels)), dtype=SUPPORTED_SCORE_DTYPES[dtype_name]
      ),
      class_labels=tuple(class_labels),
  )


def _empty_select_scores_frame(
    named_fields: Sequence[str],
    stratify: bool,
    date_bins: Any,
    selection: str,
) -> pd.DataFrame:
  """Returns an empty pandas DataFrame matching `select_scores` columns."""
  columns = [
      'deployment_id',
      'deployment_name',
      *named_fields,
      'recording_id',
      'recording_filename',
      'recording_datetime',
      'start_time',
      'end_time',
      'score',
  ]
  if stratify:
    columns.append('stratum')
  if date_bins is not None:
    columns.append('date_bin_label')
  if selection == 'binned':
    columns.append('bin_idx')
  return pd.DataFrame(columns=columns)


def _empty_sampling_effort_frame(
    by_deployment: bool,
    named_fields: Sequence[str],
    date_bins: Any,
) -> pd.DataFrame:
  """Returns an empty pandas DataFrame matching `sampling_effort` columns."""
  columns = []
  if by_deployment:
    columns.extend(['deployment_id', 'deployment_name'])
  columns.extend(named_fields)
  if date_bins is not None:
    columns.append('date_bin_label')
  columns.append('n_windows')
  return pd.DataFrame(columns=columns)


@dataclasses.dataclass(frozen=True)
class ScoreChunkRecord:
  """One recording's entry in the internal `hoplite_score_chunks` table.

  Attributes:
    score_set: Name of the score set this chunk belongs to.
    recording_id: Primary key of the recording in `recordings`.
    chunk_path: Relative chunk key within the configured chunk storage.
    num_windows: Number of scored window rows for this recording in the chunk.
  """

  score_set: str
  recording_id: int
  chunk_path: str
  num_windows: int


class ScoreMetadataAdapter(Protocol):
  """Minimal relational-DB adapter used by `ScoreStore`."""

  @property
  def readonly(self) -> bool:
    """Whether the host database was opened read-only."""

  def ensure_score_chunks_table(self) -> None:
    """Creates `hoplite_score_chunks` and indexes if they do not exist."""

  def has_score_chunks_table(self) -> bool:
    """Returns whether `hoplite_score_chunks` exists in the host DB."""

  def get_score_sets_metadata(self) -> dict[str, dict[str, Any]]:
    """Returns the persisted `score_sets` metadata mapping (empty if unset)."""

  def set_score_sets_metadata(
      self, score_sets: Mapping[str, Mapping[str, Any]]
  ) -> None:
    """Persists the `score_sets` metadata mapping in `hoplite_metadata`."""

  def get_score_chunks(
      self,
      score_set: str | None = None,
      recording_ids: Sequence[int] | None = None,
  ) -> Sequence[ScoreChunkRecord]:
    """Returns matching `ScoreChunkRecord` rows (empty if table absent)."""

  def get_score_chunks_by_path(
      self,
      score_set: str,
      chunk_path: str,
  ) -> Sequence[ScoreChunkRecord]:
    """Returns all `ScoreChunkRecord` rows pointing at `chunk_path`."""

  def upsert_score_chunks(self, records: Sequence[ScoreChunkRecord]) -> None:
    """Inserts or replaces `ScoreChunkRecord` entries."""

  def delete_score_chunks(
      self,
      *,
      score_set: str | None = None,
      recording_ids: Sequence[int] | None = None,
  ) -> Sequence[ScoreChunkRecord]:
    """Deletes and returns matching `ScoreChunkRecord` entries."""

  def get_recording_deployment_map(
      self,
      recording_ids: Sequence[int],
  ) -> dict[int, int | None]:
    """Maps existing `recording_ids` to their `deployment_id` (or None)."""

  def get_all_deployments(
      self,
      filter_dict: config_dict.ConfigDict | None = None,
  ) -> Sequence[datatypes.Deployment]:
    """Fetches deployments matching `filter_dict`."""

  def get_all_recordings(
      self,
      filter_dict: config_dict.ConfigDict | None = None,
  ) -> Sequence[datatypes.Recording]:
    """Fetches recordings matching `filter_dict`."""

  def get_valid_columns(self, table: str) -> set[str]:
    """Returns valid column names (built-in + extra) for `table`."""


class ScoreQueryEngine(Protocol):
  """Optional accelerated query engine seam (e.g.

  native or ephemeral DuckDB).
  """

  def select_scores(
      self,
      *,
      store: 'ScoreStore',
      resolved_score_set: str,
      class_name: str,
      selection: Literal['top', 'random', 'binned'],
      n: int,
      bin_edges: Sequence[float] | None,
      deployment_fields: tuple[str, ...],
      date_bins: (
          Literal['day', 'week'] | Sequence[tuple[dt.datetime, str]] | None
      ),
      deployments_filter: config_dict.ConfigDict | None,
      recordings_filter: config_dict.ConfigDict | None,
      min_score: float | None,
      max_score: float | None,
      start_date: dt.datetime | None,
      end_date: dt.datetime | None,
      random_seed: float | None,
  ) -> pd.DataFrame:
    """Executes `select_scores` and returns the formatted pandas DataFrame."""


class ScoreStore:
  """Manages named, fixed-schema dense score sets alongside a Hoplite DB.

  Attributes:
    adapter: Host relational database adapter.
    chunk_storage: Storage backend for score chunks (Parquet files or memory).
    query_engine: Optional accelerated query engine for `select_scores`.
  """

  def __init__(
      self,
      adapter: ScoreMetadataAdapter,
      chunk_storage: score_chunk_storage.ScoreChunkStorage,
      query_engine: ScoreQueryEngine | None = None,
  ) -> None:
    """Initializes the score store."""
    self.adapter = adapter
    self.chunk_storage = chunk_storage
    self.query_engine = query_engine

  # ---------------------------------------------------------------------
  # Validation & routing helpers.
  # ---------------------------------------------------------------------

  def _validate_filter_columns(
      self,
      table: str,
      filter_dict: config_dict.ConfigDict | None,
  ) -> None:
    """Validates that all columns in `filter_dict` exist on `table`."""
    if not filter_dict:
      return
    valid_columns = self.adapter.get_valid_columns(table)
    for _, op_filters in filter_dict.items():
      if not isinstance(op_filters, config_dict.ConfigDict):
        continue
      for column in op_filters.keys():
        if column not in valid_columns:
          raise ValueError(
              f'Unknown column `{column}` in filter for table `{table}`.'
              f' Valid columns are: {sorted(valid_columns)}.'
          )

  def _normalize_by_deployment_fields(
      self,
      by_deployment: bool,
      by_deployment_fields: Sequence[str] | None,
  ) -> tuple[str, ...]:
    """Normalizes and validates deployment stratification column names."""
    if by_deployment and by_deployment_fields:
      raise ValueError(
          'Pass only one of `by_deployment` (shorthand for'
          " `by_deployment_fields=['id']`) or `by_deployment_fields`, not both."
      )
    fields = (
        tuple(by_deployment_fields)
        if by_deployment_fields
        else (('id',) if by_deployment else ())
    )
    if fields:
      valid_columns = self.adapter.get_valid_columns('deployments')
      for field in fields:
        if field not in valid_columns:
          raise ValueError(
              f'Unknown column `{field}` for table `deployments`. Valid'
              f' columns are: {sorted(valid_columns)}.'
          )
    return fields

  def _resolve_score_set(
      self,
      score_set: str | None,
      *,
      class_name: str | None = None,
      classes: Sequence[str] | None = None,
      allow_empty_db: bool = False,
  ) -> tuple[str | None, tuple[str, ...], str]:
    """Resolves `(score_set_name, all_classes, dtype_name)` with routing."""
    score_sets = self.adapter.get_score_sets_metadata()
    if score_set is not None:
      if score_set not in score_sets:
        raise ValueError(
            f'Unknown score_set {score_set!r}. Available: {sorted(score_sets)}.'
        )
      info = score_sets[score_set]
      set_classes = tuple(info['classes'])
      dtype_name = str(info.get('dtype', 'float16'))
      self._validate_requested_classes(
          score_set, set_classes, class_name=class_name, classes=classes
      )
      return score_set, set_classes, dtype_name

    if not score_sets:
      if allow_empty_db:
        return None, (), 'float16'
      raise ValueError('No score sets exist in this database.')

    if len(score_sets) == 1:
      sole_name = next(iter(score_sets))
      info = score_sets[sole_name]
      set_classes = tuple(info['classes'])
      dtype_name = str(info.get('dtype', 'float16'))
      self._validate_requested_classes(
          sole_name, set_classes, class_name=class_name, classes=classes
      )
      return sole_name, set_classes, dtype_name

    # Multiple score sets: attempt class-based routing if requested.
    if class_name is not None:
      matching = [
          name
          for name, info in score_sets.items()
          if class_name in info['classes']
      ]
      if len(matching) == 1:
        name = matching[0]
        info = score_sets[name]
        return name, tuple(info['classes']), str(info.get('dtype', 'float16'))
      if not matching:
        raise ValueError(
            f'Unknown class {class_name!r}. Not found in any score_set'
            f' ({sorted(score_sets)}).'
        )
      raise ValueError(
          f'Class {class_name!r} exists in multiple score sets:'
          f' {sorted(matching)}. Specify `score_set=...` to disambiguate.'
      )

    if classes is not None:
      req_set = set(classes)
      matching = [
          name
          for name, info in score_sets.items()
          if req_set.issubset(info['classes'])
      ]
      if len(matching) == 1:
        name = matching[0]
        info = score_sets[name]
        return name, tuple(info['classes']), str(info.get('dtype', 'float16'))
      if not matching:
        raise ValueError(
            f'Requested classes {list(classes)!r} are not all contained in any'
            f' single score_set ({sorted(score_sets)}).'
        )
      raise ValueError(
          f'Requested classes {list(classes)!r} match multiple score sets:'
          f' {sorted(matching)}. Specify `score_set=...` to disambiguate.'
      )

    raise ValueError(
        f'Multiple score sets exist ({sorted(score_sets)}). Specify'
        ' `score_set=...`.'
    )

  def _validate_requested_classes(
      self,
      score_set: str,
      set_classes: tuple[str, ...],
      *,
      class_name: str | None = None,
      classes: Sequence[str] | None = None,
  ) -> None:
    """Validates that requested class label(s) exist in `set_classes`."""
    if class_name is not None and class_name not in set_classes:
      raise ValueError(
          f'Unknown class {class_name!r} in score_set {score_set!r}.'
      )
    if classes is not None:
      missing = [c for c in classes if c not in set_classes]
      if missing:
        raise ValueError(
            f'Unknown classes {missing!r} in score_set {score_set!r}.'
        )

  # ---------------------------------------------------------------------
  # Score-set lifecycle.
  # ---------------------------------------------------------------------

  def register_score_set(
      self,
      score_set: str,
      classes: Sequence[str],
      dtype: type[Any] | str = np.float16,
  ) -> None:
    """Registers a named score set with a fixed, immutable class vocabulary."""
    if self.adapter.readonly:
      raise RuntimeError('Cannot register a score set on a read-only database.')
    _validate_score_set_name(score_set)
    labels = _validate_class_labels(classes)
    dtype_name = _normalize_dtype_name(dtype)

    score_sets = self.adapter.get_score_sets_metadata()
    if score_set in score_sets:
      existing = score_sets[score_set]
      existing_labels = tuple(existing['classes'])
      existing_dtype = str(existing.get('dtype', 'float16'))
      if existing_labels != labels or existing_dtype != dtype_name:
        raise ValueError(
            f'Score set {score_set!r} already exists with a different'
            ' vocabulary or dtype. Each score_set has an immutable class'
            ' vocabulary; create a new score_set for additional classes.'
        )
      return

    self.adapter.ensure_score_chunks_table()
    score_sets[score_set] = {
        'classes': list(labels),
        'dtype': dtype_name,
    }
    self.adapter.set_score_sets_metadata(score_sets)

  def list_score_sets(self) -> tuple[str, ...]:
    """Returns all registered score set names in sorted order."""
    return tuple(sorted(self.adapter.get_score_sets_metadata().keys()))

  def get_score_classes(
      self,
      score_set: str | None = None,
  ) -> tuple[str, ...]:
    """Returns the ordered class vocabulary for the given (or sole) set."""
    _, classes, _ = self._resolve_score_set(score_set)
    return classes

  def remove_score_set(self, score_set: str) -> None:
    """Deletes a score set, its chunk metadata, and its stored chunks."""
    if self.adapter.readonly:
      raise RuntimeError('Cannot remove a score set on a read-only database.')
    score_sets = self.adapter.get_score_sets_metadata()
    if score_set not in score_sets:
      raise KeyError(f'Score set not found: {score_set!r}')

    deleted = self.adapter.delete_score_chunks(score_set=score_set)
    chunk_paths = {rec.chunk_path for rec in deleted}
    for rel_path in chunk_paths:
      self.chunk_storage.delete_chunk(rel_path)

    self.chunk_storage.delete_score_set(score_set)

    del score_sets[score_set]
    self.adapter.set_score_sets_metadata(score_sets)

  def get_scored_recording_ids(
      self,
      score_set: str | None = None,
      deployment_id: int | None = None,
  ) -> set[int]:
    """Returns IDs of recordings that already have stored scores."""
    resolved_set, _, _ = self._resolve_score_set(score_set, allow_empty_db=True)
    if resolved_set is None:
      return set()
    chunks = self.adapter.get_score_chunks(score_set=resolved_set)
    if not chunks:
      return set()
    if deployment_id is None:
      return {c.recording_id for c in chunks}
    rec_dep_map = self.adapter.get_recording_deployment_map(
        [c.recording_id for c in chunks]
    )
    target_dep = int(deployment_id)
    return {
        c.recording_id
        for c in chunks
        if rec_dep_map.get(c.recording_id) == target_dep
    }

  # ---------------------------------------------------------------------
  # Writing & deletion hooks.
  # ---------------------------------------------------------------------

  def insert_scores(
      self,
      recording_ids: Sequence[int] | np.ndarray,
      start_times: Sequence[float] | np.ndarray,
      end_times: Sequence[float] | np.ndarray,
      scores: np.ndarray,
      *,
      score_set: str = DEFAULT_SCORE_SET,
      classes: Sequence[str] | None = None,
      deployment_id: int | None = None,
      handle_existing_recordings: Literal[
          'error', 'skip', 'overwrite'
      ] = 'error',
  ) -> None:
    """Writes a batch of per-window scores into per-deployment chunks."""
    if self.adapter.readonly:
      raise RuntimeError('Cannot insert scores on a read-only database.')
    if handle_existing_recordings not in ('error', 'skip', 'overwrite'):
      raise ValueError(
          '`handle_existing_recordings` must be one of "error", "skip", or'
          f' "overwrite", got {handle_existing_recordings!r}.'
      )
    _validate_score_set_name(score_set)

    n = len(recording_ids)
    if len(start_times) != n or len(end_times) != n:
      raise ValueError(
          '`recording_ids`, `start_times`, and `end_times` must have the same'
          f' length (got {n}, {len(start_times)}, {len(end_times)}).'
      )
    scores_arr = np.asarray(scores)
    if scores_arr.ndim != 2 or scores_arr.shape[0] != n:
      raise ValueError(
          f'`scores` must be a 2D array with {n} rows, got shape'
          f' {scores_arr.shape}.'
      )

    # Resolve or auto-register score set.
    score_sets = self.adapter.get_score_sets_metadata()
    if score_set not in score_sets:
      if classes is None:
        raise ValueError(
            f'Score set {score_set!r} is not registered. Pass `classes=...` or'
            ' call `register_score_set()` first.'
        )
      labels = _validate_class_labels(classes)
      if scores_arr.shape[1] != len(labels):
        raise ValueError(
            f'`scores` has {scores_arr.shape[1]} columns, expected'
            f' {len(labels)} to match `classes`.'
        )
      self.register_score_set(score_set, labels)
      score_sets = self.adapter.get_score_sets_metadata()
    else:
      existing_labels = tuple(score_sets[score_set]['classes'])
      if classes is not None and tuple(classes) != existing_labels:
        raise ValueError(
            '`classes` does not match the fixed vocabulary of score_set'
            f' {score_set!r}. Create a new score_set for different classes.'
        )
      if scores_arr.shape[1] != len(existing_labels):
        raise ValueError(
            f'`scores` has {scores_arr.shape[1]} columns, expected'
            f' {len(existing_labels)} to match score_set {score_set!r}.'
        )

    class_labels = tuple(score_sets[score_set]['classes'])
    dtype_name = str(score_sets[score_set].get('dtype', 'float16'))
    if n == 0:
      return

    self.adapter.ensure_score_chunks_table()

    rec_ids_arr = np.asarray(recording_ids, dtype=np.int64)
    starts_arr = np.asarray(start_times, dtype=np.float64)
    ends_arr = np.asarray(end_times, dtype=np.float64)
    unique_rec_ids = sorted(set(rec_ids_arr.tolist()))

    # Verify all recording IDs exist and resolve their deployment IDs.
    rec_dep_map = self.adapter.get_recording_deployment_map(unique_rec_ids)
    missing_recs = [r for r in unique_rec_ids if r not in rec_dep_map]
    if missing_recs:
      raise ValueError(
          f'Unknown recording_ids not found in `recordings`: {missing_recs}.'
      )
    if deployment_id is not None:
      target_dep = int(deployment_id)
      wrong_dep = [r for r in unique_rec_ids if rec_dep_map[r] != target_dep]
      if wrong_dep:
        raise ValueError(
            f'Recordings {wrong_dep} do not belong to deployment_id'
            f' {target_dep}.'
        )

    existing_records = {
        rec.recording_id: rec
        for rec in self.adapter.get_score_chunks(
            score_set=score_set, recording_ids=unique_rec_ids
        )
    }
    if existing_records and handle_existing_recordings == 'error':
      raise ValueError(
          f'Recordings already have scores in score_set {score_set!r}:'
          f' {sorted(existing_records)}. Pass'
          " handle_existing_recordings='skip' or 'overwrite'."
      )

    if existing_records and handle_existing_recordings == 'overwrite':
      overwrite_mask = np.isin(rec_ids_arr, list(existing_records))
      self._overwrite_recordings_in_place(
          score_set=score_set,
          existing_records=existing_records,
          class_labels=class_labels,
          dtype_name=dtype_name,
          recording_ids=rec_ids_arr[overwrite_mask],
          start_times=starts_arr[overwrite_mask],
          end_times=ends_arr[overwrite_mask],
          scores=scores_arr[overwrite_mask],
      )

    if existing_records:
      keep_mask = ~np.isin(rec_ids_arr, list(existing_records))
      rec_ids_arr = rec_ids_arr[keep_mask]
      starts_arr = starts_arr[keep_mask]
      ends_arr = ends_arr[keep_mask]
      scores_arr = scores_arr[keep_mask]

    if len(rec_ids_arr) == 0:  # pylint: disable=g-explicit-length-test
      return

    # Group genuinely new rows by deployment so every chunk holds <=1
    # deployment.
    dep_to_indices: dict[int | None, list[int]] = collections.defaultdict(list)
    for idx, rec_id in enumerate(rec_ids_arr.tolist()):
      dep_to_indices[rec_dep_map[rec_id]].append(idx)

    new_chunk_records: list[ScoreChunkRecord] = []
    for dep_id, indices in dep_to_indices.items():
      idx_arr = np.asarray(indices, dtype=np.int64)
      dep_rec_ids = rec_ids_arr[idx_arr]
      dep_starts = starts_arr[idx_arr]
      dep_ends = ends_arr[idx_arr]
      dep_scores = scores_arr[idx_arr]

      rel_path = self.chunk_storage.next_chunk_rel_path(score_set, dep_id)
      table = _build_scores_arrow_table(
          dep_rec_ids,
          dep_starts,
          dep_ends,
          dep_scores,
          class_labels,
          dtype_name,
      )
      self.chunk_storage.write_chunk(rel_path, table)

      uniq_ids, counts = np.unique(dep_rec_ids, return_counts=True)
      for rec_id_val, count_val in zip(uniq_ids.tolist(), counts.tolist()):
        new_chunk_records.append(
            ScoreChunkRecord(
                score_set=score_set,
                recording_id=int(rec_id_val),
                chunk_path=rel_path,
                num_windows=int(count_val),
            )
        )

    self.adapter.upsert_score_chunks(new_chunk_records)

  def _overwrite_recordings_in_place(
      self,
      *,
      score_set: str,
      existing_records: Mapping[int, ScoreChunkRecord],
      class_labels: Sequence[str],
      dtype_name: str,
      recording_ids: np.ndarray,
      start_times: np.ndarray,
      end_times: np.ndarray,
      scores: np.ndarray,
  ) -> None:
    """Rewrites affected chunks in place for overwritten recordings."""
    chunk_to_rec_ids: dict[str, list[int]] = collections.defaultdict(list)
    for rec_id, record in existing_records.items():
      chunk_to_rec_ids[record.chunk_path].append(rec_id)

    updated_records: list[ScoreChunkRecord] = []
    for rel_path, overwritten_ids in chunk_to_rec_ids.items():
      full_table = self.chunk_storage.read_chunk(rel_path)
      existing_rec_col = full_table['recording_id'].to_numpy(
          zero_copy_only=False
      )
      remaining = full_table.filter(
          pa.array(~np.isin(existing_rec_col, overwritten_ids))
      )
      chunk_mask = np.isin(recording_ids, overwritten_ids)
      chunk_rec_ids = recording_ids[chunk_mask]
      new_rows = _build_scores_arrow_table(
          chunk_rec_ids,
          start_times[chunk_mask],
          end_times[chunk_mask],
          scores[chunk_mask],
          class_labels,
          dtype_name,
      )
      updated_table = pa.concat_tables([remaining, new_rows])
      self.chunk_storage.write_chunk(rel_path, updated_table)

      uniq_ids, counts = np.unique(chunk_rec_ids, return_counts=True)
      for rec_id_val, count_val in zip(uniq_ids.tolist(), counts.tolist()):
        updated_records.append(
            ScoreChunkRecord(
                score_set=score_set,
                recording_id=int(rec_id_val),
                chunk_path=rel_path,
                num_windows=int(count_val),
            )
        )

    self.adapter.upsert_score_chunks(updated_records)

  def on_remove_deployment(self, recording_ids: Sequence[int]) -> None:
    """Deletes chunk rows and unlinks score chunks for a deployment."""
    if not recording_ids or not self.adapter.has_score_chunks_table():
      return
    deleted = self.adapter.delete_score_chunks(recording_ids=recording_ids)
    # Because every chunk belongs to at most one deployment, all chunks
    # referenced by this deployment's recordings can be removed directly.
    for rel_path in {rec.chunk_path for rec in deleted}:
      self.chunk_storage.delete_chunk(rel_path)

  def on_remove_recording(self, recording_id: int) -> None:
    """Removes a single recording's scores across all score sets."""
    if not self.adapter.has_score_chunks_table():
      return
    deleted = self.adapter.delete_score_chunks(
        recording_ids=[int(recording_id)]
    )
    if not deleted:
      return

    for record in deleted:
      if not self.chunk_storage.chunk_exists(record.chunk_path):
        continue
      remaining_refs = self.adapter.get_score_chunks_by_path(
          record.score_set, record.chunk_path
      )
      if not remaining_refs:
        self.chunk_storage.delete_chunk(record.chunk_path)
        continue

      full_table = self.chunk_storage.read_chunk(record.chunk_path)
      existing_rec_col = full_table['recording_id'].to_numpy(
          zero_copy_only=False
      )
      filtered = full_table.filter(
          pa.array(existing_rec_col != int(recording_id))
      )
      if filtered.num_rows == 0:
        self.chunk_storage.delete_chunk(record.chunk_path)
      else:
        self.chunk_storage.write_chunk(record.chunk_path, filtered)

  # ---------------------------------------------------------------------
  # Reading & analytical queries.
  # ---------------------------------------------------------------------

  def count_scored_windows(
      self,
      deployment_id: int | None = None,
      score_set: str | None = None,
  ) -> int:
    """Counts scored windows from relational metadata (no chunk reads)."""
    resolved_set, _, _ = self._resolve_score_set(score_set, allow_empty_db=True)
    if resolved_set is None:
      return 0
    chunks = self.adapter.get_score_chunks(score_set=resolved_set)
    if not chunks:
      return 0
    if deployment_id is None:
      return sum(c.num_windows for c in chunks)
    rec_dep_map = self.adapter.get_recording_deployment_map(
        [c.recording_id for c in chunks]
    )
    target_dep = int(deployment_id)
    return sum(
        c.num_windows
        for c in chunks
        if rec_dep_map.get(c.recording_id) == target_dep
    )

  def _filter_deployments_and_recordings(
      self,
      deployments_filter: config_dict.ConfigDict | None,
      recordings_filter: config_dict.ConfigDict | None,
      start_date: dt.datetime | None,
      end_date: dt.datetime | None,
  ) -> tuple[dict[int, datatypes.Deployment], list[datatypes.Recording]]:
    """Fetches and filters deployments and recordings."""
    self._validate_filter_columns('deployments', deployments_filter)
    self._validate_filter_columns('recordings', recordings_filter)

    deployments = self.adapter.get_all_deployments(deployments_filter)
    dep_by_id = {d.id: d for d in deployments}

    recordings = list(self.adapter.get_all_recordings(recordings_filter))
    if deployments_filter is not None:
      recordings = [r for r in recordings if r.deployment_id in dep_by_id]

    start_utc = _to_utc_datetime(start_date) if start_date is not None else None
    end_utc = _to_utc_datetime(end_date) if end_date is not None else None
    if start_utc is not None or end_utc is not None:
      filtered_recs = []
      for rec in recordings:
        if rec.datetime is None:
          continue
        rec_utc = _to_utc_datetime(rec.datetime)
        if start_utc is not None and rec_utc < start_utc:
          continue
        if end_utc is not None and rec_utc > end_utc:
          continue
        filtered_recs.append(rec)
      recordings = filtered_recs

    return dep_by_id, recordings

  def get_scores(
      self,
      deployments_filter: config_dict.ConfigDict | None = None,
      recordings_filter: config_dict.ConfigDict | None = None,
      start_date: dt.datetime | None = None,
      end_date: dt.datetime | None = None,
      classes: Sequence[str] | None = None,
      score_set: str | None = None,
  ) -> datatypes.ScoreBatch:
    """Gets all scored windows matching the filters as a `ScoreBatch`."""
    resolved_set, set_classes, dtype_name = self._resolve_score_set(
        score_set, classes=classes
    )
    assert resolved_set is not None
    target_classes = tuple(classes) if classes is not None else set_classes
    if not target_classes:
      return _empty_score_batch(target_classes, dtype_name)

    _, recordings = self._filter_deployments_and_recordings(
        deployments_filter, recordings_filter, start_date, end_date
    )
    if not recordings:
      return _empty_score_batch(target_classes, dtype_name)

    rec_dep_map = {r.id: r.deployment_id for r in recordings}
    chunks = self.adapter.get_score_chunks(
        score_set=resolved_set, recording_ids=list(rec_dep_map.keys())
    )
    if not chunks:
      return _empty_score_batch(target_classes, dtype_name)

    chunk_to_recs: dict[str, list[int]] = collections.defaultdict(list)
    for rec in chunks:
      chunk_to_recs[rec.chunk_path].append(rec.recording_id)

    read_columns = ['recording_id', 'start_time', 'end_time', *target_classes]
    np_dtype = SUPPORTED_SCORE_DTYPES[dtype_name]

    all_dep_ids = []
    all_rec_ids = []
    all_starts = []
    all_ends = []
    all_scores = []

    for rel_path, chunk_rec_ids in sorted(chunk_to_recs.items()):
      table = self.chunk_storage.read_chunk(
          rel_path,
          columns=read_columns,
          recording_ids=chunk_rec_ids,
      )
      if table.num_rows == 0:
        continue
      rec_col = (
          table['recording_id'].to_numpy(zero_copy_only=False).astype(np.int64)
      )
      start_col = (
          table['start_time'].to_numpy(zero_copy_only=False).astype(np.float64)
      )
      end_col = (
          table['end_time'].to_numpy(zero_copy_only=False).astype(np.float64)
      )
      score_cols = [
          table[c].to_numpy(zero_copy_only=False).astype(np_dtype)
          for c in target_classes
      ]
      dep_col = [rec_dep_map[int(rid)] for rid in rec_col.tolist()]

      all_dep_ids.extend(dep_col)
      all_rec_ids.append(rec_col)
      all_starts.append(start_col)
      all_ends.append(end_col)
      all_scores.append(np.column_stack(score_cols))

    if not all_rec_ids:
      return _empty_score_batch(target_classes, dtype_name)

    has_null_dep = any(d is None for d in all_dep_ids)
    dep_ids_arr = np.array(
        all_dep_ids, dtype=object if has_null_dep else np.int64
    )
    return datatypes.ScoreBatch(
        deployment_ids=dep_ids_arr,
        recording_ids=np.concatenate(all_rec_ids),
        start_times=np.concatenate(all_starts),
        end_times=np.concatenate(all_ends),
        scores=np.vstack(all_scores).astype(np_dtype, copy=False),
        class_labels=target_classes,
    )

  def get_scores_batch(
      self,
      recording_ids: Sequence[int] | np.ndarray,
      start_times: Sequence[float] | np.ndarray,
      end_times: Sequence[float] | np.ndarray,
      *,
      classes: Sequence[str] | None = None,
      score_set: str | None = None,
  ) -> np.ndarray:
    """Gets score vectors for exact (recording_id, start, end) keys."""
    resolved_set, set_classes, dtype_name = self._resolve_score_set(
        score_set, classes=classes
    )
    assert resolved_set is not None
    target_classes = tuple(classes) if classes is not None else set_classes
    np_dtype = SUPPORTED_SCORE_DTYPES[dtype_name]

    n = len(recording_ids)
    if len(start_times) != n or len(end_times) != n:
      raise ValueError(
          '`recording_ids`, `start_times`, and `end_times` must have the same'
          f' length (got {n}, {len(start_times)}, {len(end_times)}).'
      )
    if n == 0:
      return np.empty((0, len(target_classes)), dtype=np_dtype)

    req_rec_ids = [int(r) for r in recording_ids]
    req_starts = [float(s) for s in start_times]
    req_ends = [float(e) for e in end_times]
    unique_rec_ids = sorted(set(req_rec_ids))

    chunks = self.adapter.get_score_chunks(
        score_set=resolved_set, recording_ids=unique_rec_ids
    )
    if not chunks:
      raise KeyError(
          'No score rows found for the requested recordings in score_set'
          f' {resolved_set!r}.'
      )

    chunk_to_recs: dict[str, list[int]] = collections.defaultdict(list)
    for rec in chunks:
      chunk_to_recs[rec.chunk_path].append(rec.recording_id)

    read_columns = ['recording_id', 'start_time', 'end_time', *target_classes]
    # Group loaded rows by recording_id for fast O(windows_in_rec) matching.
    rec_rows: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for rel_path, chunk_rec_ids in chunk_to_recs.items():
      table = self.chunk_storage.read_chunk(
          rel_path,
          columns=read_columns,
          recording_ids=chunk_rec_ids,
      )
      if table.num_rows == 0:
        continue
      rec_col = (
          table['recording_id'].to_numpy(zero_copy_only=False).astype(np.int64)
      )
      start_col = (
          table['start_time'].to_numpy(zero_copy_only=False).astype(np.float64)
      )
      end_col = (
          table['end_time'].to_numpy(zero_copy_only=False).astype(np.float64)
      )
      score_mat = np.column_stack([
          table[c].to_numpy(zero_copy_only=False).astype(np_dtype)
          for c in target_classes
      ])
      for rid in chunk_rec_ids:
        mask = rec_col == rid
        if np.any(mask):
          rec_rows[rid] = (start_col[mask], end_col[mask], score_mat[mask])

    result = np.full((n, len(target_classes)), np.nan, dtype=np_dtype)
    missing = []
    for idx, (rid, s_req, e_req) in enumerate(
        zip(req_rec_ids, req_starts, req_ends)
    ):
      entry = rec_rows.get(rid)
      if entry is None:
        missing.append(idx)
        continue
      starts_r, ends_r, scores_r = entry
      matches = np.where(
          (np.abs(starts_r - s_req) < 1e-6) & (np.abs(ends_r - e_req) < 1e-6)
      )[0]
      if len(matches) == 0:  # pylint: disable=g-explicit-length-test
        missing.append(idx)
        continue
      result[idx] = scores_r[matches[0]]

    if missing:
      raise KeyError(
          'No score row found for the following requested indices'
          f' (0-indexed into the input batch): {missing}.'
      )
    return result

  def sampling_effort(
      self,
      by_deployment: bool = False,
      by_deployment_fields: Sequence[str] | None = None,
      date_bins: (
          Literal['day', 'week'] | Sequence[tuple[dt.datetime, str]] | None
      ) = None,
      deployments_filter: config_dict.ConfigDict | None = None,
      recordings_filter: config_dict.ConfigDict | None = None,
      start_date: dt.datetime | None = None,
      end_date: dt.datetime | None = None,
      score_set: str | None = None,
  ) -> pd.DataFrame:
    """Counts scored windows per stratum (including zero-count strata).

    Uses `hoplite_score_chunks.num_windows` directly so no score chunks are
    read or scanned.

    Args:
      by_deployment: If True, stratify by deployment ID.
      by_deployment_fields: Optional deployment columns to stratify by.
      date_bins: Optional `'day'`, `'week'`, or `(bin_start, label)` pairs.
      deployments_filter: Optional filter on `deployments`.
      recordings_filter: Optional filter on `recordings`.
      start_date: Optional inclusive lower bound on `recordings.datetime`.
      end_date: Optional inclusive upper bound on `recordings.datetime`.
      score_set: Optional score set name (auto-routed if unambiguous).

    Returns:
      A pandas DataFrame with stratum columns and `n_windows`.
    """
    deployment_fields = self._normalize_by_deployment_fields(
        by_deployment, by_deployment_fields
    )
    named_fields = [f for f in deployment_fields if f != 'id']
    include_dep_id = 'id' in deployment_fields
    explicit_starts, explicit_labels = _prepare_explicit_date_bins(date_bins)

    resolved_set, _, _ = self._resolve_score_set(score_set, allow_empty_db=True)
    dep_by_id, recordings = self._filter_deployments_and_recordings(
        deployments_filter, recordings_filter, start_date, end_date
    )

    if deployment_fields and not dep_by_id:
      return _empty_sampling_effort_frame(
          include_dep_id, named_fields, date_bins
      )

    # Determine date bin axis.
    bin_axis: list[Any] | None = None
    if date_bins is not None:
      if isinstance(date_bins, str):
        seen_bins = set()
        for rec in recordings:
          if deployment_fields and rec.deployment_id not in dep_by_id:
            continue
          b_label = _compute_date_bin(rec.datetime, date_bins)
          if b_label is not None:
            seen_bins.add(b_label)
        bin_axis = sorted(seen_bins)
      else:
        assert explicit_labels is not None
        bin_axis = list(explicit_labels)
      if not bin_axis:
        return _empty_sampling_effort_frame(
            include_dep_id, named_fields, date_bins
        )

    # Build deployment axis (preserving every deployment/field combo even with
    # zero recordings).
    dep_axis_rows: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    if deployment_fields:
      seen_dep_keys = set()
      for dep in sorted(dep_by_id.values(), key=lambda d: d.id):
        key_parts = tuple(getattr(dep, f, None) for f in deployment_fields)
        if key_parts in seen_dep_keys:
          continue
        seen_dep_keys.add(key_parts)
        row_dict: dict[str, Any] = {}
        if include_dep_id:
          row_dict['deployment_id'] = dep.id
          row_dict['deployment_name'] = dep.name
        for field in named_fields:
          row_dict[field] = getattr(dep, field, None)
        dep_axis_rows.append((key_parts, row_dict))
      dep_axis_rows.sort(key=lambda item: _safe_sort_key(item[0]))
    else:
      dep_axis_rows = [((), {})]

    # Accumulate scored window counts per stratum key from relational metadata.
    counts: collections.Counter[tuple[Any, ...]] = collections.Counter()
    if resolved_set is not None and recordings:
      rec_by_id = {r.id: r for r in recordings}
      chunks = self.adapter.get_score_chunks(
          score_set=resolved_set, recording_ids=list(rec_by_id.keys())
      )
      for chunk in chunks:
        rec = rec_by_id.get(chunk.recording_id)
        if rec is None:
          continue
        if deployment_fields:
          dep = (
              dep_by_id.get(rec.deployment_id)
              if rec.deployment_id is not None
              else None
          )
          if dep is None:
            continue
          dep_key = tuple(getattr(dep, f, None) for f in deployment_fields)
        else:
          dep_key = ()

        if date_bins is not None:
          b_label = _compute_date_bin(
              rec.datetime, date_bins, explicit_starts, explicit_labels
          )
          if b_label is None:
            continue
          full_key = (*dep_key, b_label)
        else:
          full_key = dep_key

        counts[full_key] += chunk.num_windows

    output_rows = []
    date_axis_iter = bin_axis if bin_axis is not None else [None]
    for dep_key, dep_cols in dep_axis_rows:
      for b_label in date_axis_iter:
        row = dict(dep_cols)
        if date_bins is not None:
          row['date_bin_label'] = b_label
          full_key = (*dep_key, b_label)
        else:
          full_key = dep_key
        row['n_windows'] = int(counts.get(full_key, 0))
        output_rows.append(row)

    return pd.DataFrame(output_rows)

  def select_scores(
      self,
      class_name: str,
      selection: Literal['top', 'random', 'binned'] = 'top',
      n: int | None = None,
      bin_edges: Sequence[float] | None = None,
      by_deployment: bool = False,
      by_deployment_fields: Sequence[str] | None = None,
      date_bins: (
          Literal['day', 'week'] | Sequence[tuple[dt.datetime, str]] | None
      ) = None,
      deployments_filter: config_dict.ConfigDict | None = None,
      recordings_filter: config_dict.ConfigDict | None = None,
      min_score: float | None = None,
      max_score: float | None = None,
      start_date: dt.datetime | None = None,
      end_date: dt.datetime | None = None,
      random_seed: float | None = None,
      score_set: str | None = None,
  ) -> pd.DataFrame:
    """Selects top, random, or percentile-binned scores for a single class."""
    if selection not in ('top', 'random', 'binned'):
      raise ValueError(
          f'Unsupported selection {selection!r}. Expected "top", "random", or'
          ' "binned".'
      )
    if n is None or n <= 0:
      raise ValueError('`n` must be a positive integer.')
    if selection == 'binned':
      if not bin_edges or len(bin_edges) < 2:
        raise ValueError(
            '`bin_edges` with at least 2 edges in [0, 1] is required when'
            ' selection="binned".'
        )
      edges = [float(e) for e in bin_edges]
      if (
          edges[0] < 0.0
          or edges[-1] > 1.0
          or any(edges[i] > edges[i + 1] for i in range(len(edges) - 1))
      ):
        raise ValueError(
            f'`bin_edges` must be non-decreasing values in [0, 1]; got {edges}.'
        )

    deployment_fields = self._normalize_by_deployment_fields(
        by_deployment, by_deployment_fields
    )
    named_fields = [f for f in deployment_fields if f != 'id']
    stratify = bool(deployment_fields) or date_bins is not None
    explicit_starts, explicit_labels = _prepare_explicit_date_bins(date_bins)

    resolved_set, _, _ = self._resolve_score_set(
        score_set, class_name=class_name
    )
    assert resolved_set is not None

    if self.query_engine is not None:
      return self.query_engine.select_scores(
          store=self,
          resolved_score_set=resolved_set,
          class_name=class_name,
          selection=selection,
          n=int(n),
          bin_edges=bin_edges,
          deployment_fields=deployment_fields,
          date_bins=date_bins,
          deployments_filter=deployments_filter,
          recordings_filter=recordings_filter,
          min_score=min_score,
          max_score=max_score,
          start_date=start_date,
          end_date=end_date,
          random_seed=random_seed,
      )

    dep_by_id, recordings = self._filter_deployments_and_recordings(
        deployments_filter, recordings_filter, start_date, end_date
    )
    if not recordings:
      return _empty_select_scores_frame(
          named_fields, stratify, date_bins, selection
      )

    # Pre-compute stratum & metadata per recording before reading any score
    # chunk (since strata depend solely on deployment/recording metadata).
    rec_info: dict[
        int,
        tuple[Any, Any, datatypes.Recording, datatypes.Deployment | None, Any],
    ] = {}
    for rec in recordings:
      dep = (
          dep_by_id.get(rec.deployment_id)
          if rec.deployment_id is not None
          else None
      )
      if deployment_fields and dep is None:
        continue
      if date_bins is not None:
        b_label = _compute_date_bin(
            rec.datetime, date_bins, explicit_starts, explicit_labels
        )
      else:
        b_label = None
      if date_bins is not None and b_label is None:
        continue

      axes_dict: dict[str, Any] = {}
      key_parts: list[Any] = []
      for field in deployment_fields:
        val = getattr(dep, field, None)
        axis_name = 'deployment_id' if field == 'id' else field
        axes_dict[axis_name] = val
        key_parts.append(val)
      if date_bins is not None:
        axes_dict['date_bin'] = b_label
        key_parts.append(b_label)

      if not axes_dict:
        stratum_key: Any = 0
        stratum_display: Any = 0
      elif len(axes_dict) == 1:
        stratum_key = key_parts[0]
        stratum_display = key_parts[0]
      else:
        stratum_key = tuple(key_parts)
        stratum_display = axes_dict

      rec_info[rec.id] = (stratum_key, stratum_display, rec, dep, b_label)

    if not rec_info:
      return _empty_select_scores_frame(
          named_fields, stratify, date_bins, selection
      )

    chunks = self.adapter.get_score_chunks(
        score_set=resolved_set, recording_ids=list(rec_info.keys())
    )
    if not chunks:
      return _empty_select_scores_frame(
          named_fields, stratify, date_bins, selection
      )

    chunk_to_recs: dict[str, list[int]] = collections.defaultdict(list)
    for chunk in chunks:
      chunk_to_recs[chunk.chunk_path].append(chunk.recording_id)

    rng = (
        np.random.default_rng()
        if (selection == 'random' and random_seed is None)
        else None
    )

    # Per-stratum accumulators.
    # For 'top' / 'random': bounded to <= n entries per stratum while streaming.
    # For 'binned': accumulates 1D projected scalars per stratum.
    stratum_buffers: dict[
        Any,
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ] = collections.defaultdict(list)
    read_columns = ['recording_id', 'start_time', 'end_time', class_name]

    for rel_path, chunk_rec_ids in sorted(chunk_to_recs.items()):
      table = self.chunk_storage.read_chunk(
          rel_path,
          columns=read_columns,
          recording_ids=chunk_rec_ids,
      )
      if table.num_rows == 0:
        continue

      rec_col = (
          table['recording_id'].to_numpy(zero_copy_only=False).astype(np.int64)
      )
      start_col = (
          table['start_time'].to_numpy(zero_copy_only=False).astype(np.float64)
      )
      end_col = (
          table['end_time'].to_numpy(zero_copy_only=False).astype(np.float64)
      )
      score_col = (
          table[class_name].to_numpy(zero_copy_only=False).astype(np.float64)
      )

      valid_mask = ~np.isnan(score_col)
      if min_score is not None:
        valid_mask &= score_col >= float(min_score)
      if max_score is not None:
        valid_mask &= score_col <= float(max_score)
      if not np.all(valid_mask):
        rec_col = rec_col[valid_mask]
        start_col = start_col[valid_mask]
        end_col = end_col[valid_mask]
        score_col = score_col[valid_mask]
      if len(rec_col) == 0:  # pylint: disable=g-explicit-length-test
        continue

      # Partition chunk rows by stratum key.
      stratum_indices: dict[Any, list[int]] = collections.defaultdict(list)
      for row_i, rid in enumerate(rec_col.tolist()):
        s_key = rec_info[rid][0]
        stratum_indices[s_key].append(row_i)

      for s_key, row_idx_list in stratum_indices.items():
        idx_arr = np.asarray(row_idx_list, dtype=np.int64)
        r_s = rec_col[idx_arr]
        st_s = start_col[idx_arr]
        en_s = end_col[idx_arr]
        sc_s = score_col[idx_arr]

        if selection == 'top':
          rank_key = -sc_s
          if len(r_s) > n:
            top_idx = np.argpartition(rank_key, n)[:n]
            r_s, st_s, en_s, sc_s, rank_key = (
                r_s[top_idx],
                st_s[top_idx],
                en_s[top_idx],
                sc_s[top_idx],
                rank_key[top_idx],
            )
          stratum_buffers[s_key].append((r_s, st_s, en_s, sc_s, rank_key))
          self._compact_top_n_buffer(stratum_buffers[s_key], int(n))
        elif selection == 'random':
          if random_seed is not None:
            rank_key = _deterministic_row_hash(r_s, st_s, en_s, random_seed)
          else:
            assert rng is not None
            rank_key = rng.random(len(r_s))
          if len(r_s) > n:
            top_idx = np.argpartition(rank_key, n)[:n]
            r_s, st_s, en_s, sc_s, rank_key = (
                r_s[top_idx],
                st_s[top_idx],
                en_s[top_idx],
                sc_s[top_idx],
                rank_key[top_idx],
            )
          stratum_buffers[s_key].append((r_s, st_s, en_s, sc_s, rank_key))
          self._compact_top_n_buffer(stratum_buffers[s_key], int(n))
        else:
          # 'binned': keep all 1D scalars to compute exact stratum quantiles.
          stratum_buffers[s_key].append(
              (r_s, st_s, en_s, sc_s, np.empty(0, dtype=np.float64))
          )

    if not stratum_buffers:
      return _empty_select_scores_frame(
          named_fields, stratify, date_bins, selection
      )

    rows_out: list[dict[str, Any]] = []
    for s_key in sorted(stratum_buffers.keys(), key=_safe_sort_key):
      parts = stratum_buffers[s_key]
      r_all = np.concatenate([p[0] for p in parts])
      st_all = np.concatenate([p[1] for p in parts])
      en_all = np.concatenate([p[2] for p in parts])
      sc_all = np.concatenate([p[3] for p in parts])

      if selection == 'binned':
        assert bin_edges is not None
        cutpoints = np.quantile(sc_all, [float(e) for e in bin_edges])
        bin_idx_arr = np.full(len(sc_all), -1, dtype=np.int64)
        in_range = sc_all >= cutpoints[0]
        for b_i in range(len(bin_edges) - 1):
          mask = in_range & (bin_idx_arr == -1) & (sc_all <= cutpoints[b_i + 1])
          bin_idx_arr[mask] = b_i

        for b_i in range(len(bin_edges) - 1):
          b_indices = np.where(bin_idx_arr == b_i)[0]
          if len(b_indices) == 0:  # pylint: disable=g-explicit-length-test
            continue
          order = np.argsort(-sc_all[b_indices], kind='stable')[: int(n)]
          chosen = b_indices[order]
          for idx in chosen.tolist():
            rows_out.append(
                self._format_selected_row(
                    rec_info[int(r_all[idx])],
                    float(st_all[idx]),
                    float(en_all[idx]),
                    float(sc_all[idx]),
                    named_fields=named_fields,
                    stratify=stratify,
                    date_bins=date_bins,
                    bin_idx=b_i,
                )
            )
      else:
        rk_all = np.concatenate([p[4] for p in parts])
        order = np.argsort(rk_all, kind='stable')[: int(n)]
        # Final presentation order within each stratum is score DESC.
        chosen = order[np.argsort(-sc_all[order], kind='stable')]
        for idx in chosen.tolist():
          rows_out.append(
              self._format_selected_row(
                  rec_info[int(r_all[idx])],
                  float(st_all[idx]),
                  float(en_all[idx]),
                  float(sc_all[idx]),
                  named_fields=named_fields,
                  stratify=stratify,
                  date_bins=date_bins,
                  bin_idx=None,
              )
          )

    if not rows_out:
      return _empty_select_scores_frame(
          named_fields, stratify, date_bins, selection
      )
    return pd.DataFrame(rows_out)

  @staticmethod
  def _compact_top_n_buffer(
      buf: list[
          tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
      ],
      n: int,
  ) -> None:
    """Compacts a per-stratum buffer back to at most `n` entries."""
    if len(buf) <= 1:
      return
    r_all = np.concatenate([p[0] for p in buf])
    st_all = np.concatenate([p[1] for p in buf])
    en_all = np.concatenate([p[2] for p in buf])
    sc_all = np.concatenate([p[3] for p in buf])
    rk_all = np.concatenate([p[4] for p in buf])
    if len(r_all) > n:
      keep = np.argpartition(rk_all, n)[:n]
      buf[:] = [
          (r_all[keep], st_all[keep], en_all[keep], sc_all[keep], rk_all[keep])
      ]
    else:
      buf[:] = [(r_all, st_all, en_all, sc_all, rk_all)]

  @staticmethod
  def _format_selected_row(
      rec_tuple: tuple[
          Any, Any, datatypes.Recording, datatypes.Deployment | None, Any
      ],
      start_time: float,
      end_time: float,
      score: float,
      *,
      named_fields: Sequence[str],
      stratify: bool,
      date_bins: Any,
      bin_idx: int | None,
  ) -> dict[str, Any]:
    """Formats one selected score window row as an output dict."""
    _, stratum_display, rec, dep, b_label = rec_tuple
    row: dict[str, Any] = {
        'deployment_id': rec.deployment_id,
        'deployment_name': dep.name if dep is not None else None,
    }
    for field in named_fields:
      row[field] = getattr(dep, field, None) if dep is not None else None
    row.update({
        'recording_id': rec.id,
        'recording_filename': rec.filename,
        'recording_datetime': rec.datetime,
        'start_time': start_time,
        'end_time': end_time,
        'score': score,
    })
    if stratify:
      row['stratum'] = stratum_display
    if date_bins is not None:
      row['date_bin_label'] = b_label
    if bin_idx is not None:
      row['bin_idx'] = bin_idx
    return row

  def iter_threshold_hits(
      self,
      threshold: float,
      *,
      class_name: str | None = None,
      score_set: str | None = None,
      deployments_filter: config_dict.ConfigDict | None = None,
      recordings_filter: config_dict.ConfigDict | None = None,
      start_date: dt.datetime | None = None,
      end_date: dt.datetime | None = None,
  ) -> list[tuple[int, float, float, str, float]]:
    """Scans score chunks for `(rec_id, start, end, cls, score)` hits."""
    resolved_set, set_classes, _ = self._resolve_score_set(
        score_set, class_name=class_name
    )
    assert resolved_set is not None
    target_classes = (class_name,) if class_name is not None else set_classes

    _, recordings = self._filter_deployments_and_recordings(
        deployments_filter, recordings_filter, start_date, end_date
    )
    if not recordings:
      return []

    chunks = self.adapter.get_score_chunks(
        score_set=resolved_set, recording_ids=[r.id for r in recordings]
    )
    if not chunks:
      return []

    chunk_to_recs: dict[str, list[int]] = collections.defaultdict(list)
    for chunk in chunks:
      chunk_to_recs[chunk.chunk_path].append(chunk.recording_id)

    read_columns = ['recording_id', 'start_time', 'end_time', *target_classes]
    hits: list[tuple[int, float, float, str, float]] = []

    for rel_path, chunk_rec_ids in sorted(chunk_to_recs.items()):
      table = self.chunk_storage.read_chunk(
          rel_path,
          columns=read_columns,
          recording_ids=chunk_rec_ids,
      )
      if table.num_rows == 0:
        continue
      rec_col = table['recording_id'].to_numpy(zero_copy_only=False)
      start_col = table['start_time'].to_numpy(zero_copy_only=False)
      end_col = table['end_time'].to_numpy(zero_copy_only=False)
      for cls in target_classes:
        col = table[cls].to_numpy(zero_copy_only=False).astype(np.float64)
        idxes = np.where(col >= threshold)[0]
        for idx in idxes.tolist():
          hits.append((
              int(rec_col[idx]),
              float(start_col[idx]),
              float(end_col[idx]),
              cls,
              float(col[idx]),
          ))
    return hits


class ScoreStorageMixin:
  """Mixin forwarding top-level `HopliteDBInterface` score methods to a store.

  Subclasses must provide `self._score_store: ScoreStore`.
  """

  _score_store: ScoreStore

  def register_score_set(
      self,
      score_set: str,
      classes: Sequence[str],
      dtype: type[Any] = np.float16,
  ) -> None:
    """Register a named score set with a fixed ordered class vocabulary."""
    self._score_store.register_score_set(score_set, classes, dtype=dtype)

  def list_score_sets(self) -> Sequence[str]:
    """List all registered score set names in this database."""
    return self._score_store.list_score_sets()

  def get_score_classes(
      self,
      score_set: str | None = None,
  ) -> tuple[str, ...]:
    """Get the fixed ordered class vocabulary for a score set."""
    return self._score_store.get_score_classes(score_set=score_set)

  def remove_score_set(self, score_set: str) -> None:
    """Remove a score set and all of its stored score chunks."""
    self._score_store.remove_score_set(score_set)

  def get_scored_recording_ids(
      self,
      score_set: str | None = None,
      deployment_id: int | None = None,
  ) -> set[int]:
    """Get IDs of recordings that already have stored scores."""
    return self._score_store.get_scored_recording_ids(
        score_set=score_set, deployment_id=deployment_id
    )

  def insert_scores(
      self,
      recording_ids: Sequence[int] | np.ndarray,
      start_times: Sequence[float] | np.ndarray,
      end_times: Sequence[float] | np.ndarray,
      scores: np.ndarray,
      *,
      score_set: str = DEFAULT_SCORE_SET,
      classes: Sequence[str] | None = None,
      deployment_id: int | None = None,
      handle_existing_recordings: Literal[
          'error', 'skip', 'overwrite'
      ] = 'error',
  ) -> None:
    """Insert a batch of per-window classifier scores."""
    self._score_store.insert_scores(
        recording_ids=recording_ids,
        start_times=start_times,
        end_times=end_times,
        scores=scores,
        score_set=score_set,
        classes=classes,
        deployment_id=deployment_id,
        handle_existing_recordings=handle_existing_recordings,
    )

  def select_scores(
      self,
      class_name: str,
      selection: Literal['top', 'random', 'binned'] = 'top',
      n: int | None = None,
      bin_edges: Sequence[float] | None = None,
      by_deployment: bool = False,
      by_deployment_fields: Sequence[str] | None = None,
      date_bins: (
          Literal['day', 'week'] | Sequence[tuple[dt.datetime, str]] | None
      ) = None,
      deployments_filter: config_dict.ConfigDict | None = None,
      recordings_filter: config_dict.ConfigDict | None = None,
      min_score: float | None = None,
      max_score: float | None = None,
      start_date: dt.datetime | None = None,
      end_date: dt.datetime | None = None,
      random_seed: float | None = None,
      score_set: str | None = None,
  ) -> pd.DataFrame:
    """Select per-window scores for a single class, optionally stratified."""
    return self._score_store.select_scores(
        class_name=class_name,
        selection=selection,
        n=n,
        bin_edges=bin_edges,
        by_deployment=by_deployment,
        by_deployment_fields=by_deployment_fields,
        date_bins=date_bins,
        deployments_filter=deployments_filter,
        recordings_filter=recordings_filter,
        min_score=min_score,
        max_score=max_score,
        start_date=start_date,
        end_date=end_date,
        random_seed=random_seed,
        score_set=score_set,
    )

  def get_scores(
      self,
      deployments_filter: config_dict.ConfigDict | None = None,
      recordings_filter: config_dict.ConfigDict | None = None,
      start_date: dt.datetime | None = None,
      end_date: dt.datetime | None = None,
      classes: Sequence[str] | None = None,
      score_set: str | None = None,
  ) -> datatypes.ScoreBatch:
    """Get all stored score windows matching the given filters."""
    return self._score_store.get_scores(
        deployments_filter=deployments_filter,
        recordings_filter=recordings_filter,
        start_date=start_date,
        end_date=end_date,
        classes=classes,
        score_set=score_set,
    )

  def get_scores_batch(
      self,
      recording_ids: Sequence[int] | np.ndarray,
      start_times: Sequence[float] | np.ndarray,
      end_times: Sequence[float] | np.ndarray,
      *,
      classes: Sequence[str] | None = None,
      score_set: str | None = None,
  ) -> np.ndarray:
    """Get score vectors for specific (recording_id, start, end) keys."""
    return self._score_store.get_scores_batch(
        recording_ids=recording_ids,
        start_times=start_times,
        end_times=end_times,
        classes=classes,
        score_set=score_set,
    )

  def sampling_effort(
      self,
      by_deployment: bool = False,
      by_deployment_fields: Sequence[str] | None = None,
      date_bins: (
          Literal['day', 'week'] | Sequence[tuple[dt.datetime, str]] | None
      ) = None,
      deployments_filter: config_dict.ConfigDict | None = None,
      recordings_filter: config_dict.ConfigDict | None = None,
      start_date: dt.datetime | None = None,
      end_date: dt.datetime | None = None,
      score_set: str | None = None,
  ) -> pd.DataFrame:
    """Count scored windows per stratum, including zero-count strata."""
    return self._score_store.sampling_effort(
        by_deployment=by_deployment,
        by_deployment_fields=by_deployment_fields,
        date_bins=date_bins,
        deployments_filter=deployments_filter,
        recordings_filter=recordings_filter,
        start_date=start_date,
        end_date=end_date,
        score_set=score_set,
    )

  def count_scored_windows(
      self,
      deployment_id: int | None = None,
      score_set: str | None = None,
  ) -> int:
    """Count total scored windows in a score set (optionally per deployment)."""
    return self._score_store.count_scored_windows(
        deployment_id=deployment_id, score_set=score_set
    )


# ---------------------------------------------------------------------
# Backend-agnostic DataFrame & threshold annotation helpers.
# ---------------------------------------------------------------------


def add_deployment_metadata(
    db: interface.HopliteDBInterface,
    df: pd.DataFrame,
    foreign_key: str = 'deployment_id',
) -> pd.DataFrame:
  """Left-joins `deployments` columns (including extras) onto `df`.

  Works with any `HopliteDBInterface` implementation. Newly added deployment
  columns are placed before `df`'s original columns, and `deployments.name` is
  renamed to `deployment_name`. Columns already present in `df` are skipped
  rather than duplicated or suffixed.

  Args:
    db: Hoplite database to query deployment metadata from.
    df: pandas DataFrame containing a `foreign_key` column of deployment IDs.
    foreign_key: Column name in `df` referencing `deployments.id`.

  Returns:
    A new DataFrame with deployment columns left-joined onto `df`.
  """
  if foreign_key not in df.columns:
    raise ValueError(
        f'`{foreign_key}` is not a column of `df`. Available columns:'
        f' {list(df.columns)}.'
    )

  extra_cols = list(db.get_extra_table_columns().get('deployments', {}).keys())
  dep_ids = sorted({int(v) for v in df[foreign_key].dropna().unique().tolist()})
  deployments = []
  for i in range(0, len(dep_ids), 500):
    batch = dep_ids[i : i + 500]
    deployments.extend(
        db.get_all_deployments(filter=config_dict.create(isin=dict(id=batch)))
    )
  dep_by_id = {dep.id: dep for dep in deployments}
  matched = [
      dep_by_id.get(int(v)) if pd.notna(v) else None
      for v in df[foreign_key].tolist()
  ]

  col_mapping = [
      ('name', 'deployment_name'),
      ('project', 'project'),
      ('latitude', 'latitude'),
      ('longitude', 'longitude'),
      *[(c, c) for c in extra_cols],
  ]
  new_data: dict[str, list[Any]] = {}
  for src_attr, out_col in col_mapping:
    if out_col == foreign_key or out_col in df.columns:
      continue
    new_data[out_col] = [
        getattr(dep, src_attr, None) if dep is not None else None
        for dep in matched
    ]

  if not new_data:
    return df.copy()
  new_df = pd.DataFrame(new_data, index=df.index)
  return pd.concat([new_df, df], axis=1)


def add_recording_metadata(
    db: interface.HopliteDBInterface,
    df: pd.DataFrame,
    foreign_key: str = 'recording_id',
) -> pd.DataFrame:
  """Left-joins `recordings` columns (including extras) onto `df`.

  Works with any `HopliteDBInterface` implementation. Newly added recording
  columns are placed before `df`'s original columns. Columns already present in
  `df` (e.g. `deployment_id`) are skipped rather than duplicated or suffixed.

  Args:
    db: Hoplite database to query recording metadata from.
    df: pandas DataFrame containing a `foreign_key` column of recording IDs.
    foreign_key: Column name in `df` referencing `recordings.id`.

  Returns:
    A new DataFrame with recording columns left-joined onto `df`.
  """
  if foreign_key not in df.columns:
    raise ValueError(
        f'`{foreign_key}` is not a column of `df`. Available columns:'
        f' {list(df.columns)}.'
    )

  extra_cols = list(db.get_extra_table_columns().get('recordings', {}).keys())
  rec_ids = sorted({int(v) for v in df[foreign_key].dropna().unique().tolist()})
  recordings = []
  for i in range(0, len(rec_ids), 500):
    batch = rec_ids[i : i + 500]
    recordings.extend(
        db.get_all_recordings(filter=config_dict.create(isin=dict(id=batch)))
    )
  rec_by_id = {rec.id: rec for rec in recordings}
  matched = [
      rec_by_id.get(int(v)) if pd.notna(v) else None
      for v in df[foreign_key].tolist()
  ]

  col_mapping = [
      ('filename', 'filename'),
      ('datetime', 'datetime'),
      ('deployment_id', 'deployment_id'),
      *[(c, c) for c in extra_cols],
  ]
  new_data: dict[str, list[Any]] = {}
  for src_attr, out_col in col_mapping:
    if out_col == foreign_key or out_col in df.columns:
      continue
    new_data[out_col] = [
        getattr(rec, src_attr, None) if rec is not None else None
        for rec in matched
    ]

  if not new_data:
    return df.copy()
  new_df = pd.DataFrame(new_data, index=df.index)
  return pd.concat([new_df, df], axis=1)


def add_annotations_from_score_threshold(
    db: interface.HopliteDBInterface,
    threshold: float,
    provenance: str,
    *,
    class_name: str | None = None,
    score_set: str | None = None,
    deployments_filter: config_dict.ConfigDict | None = None,
    recordings_filter: config_dict.ConfigDict | None = None,
    start_date: dt.datetime | None = None,
    end_date: dt.datetime | None = None,
    merge_adjacent: bool = True,
    handle_duplicates: Literal['allow', 'overwrite', 'skip', 'error'] = (
        'overwrite'
    ),
    **extra_kwargs: Any,
) -> Sequence[int]:
  """Scans stored scores above `threshold` and inserts annotations.

  Matches `EmbedWorker`'s model-detection convention: inserts `POSITIVE` rows
  into `annotations` with `provenance=provenance` and an extra `model_score`
  float column (merging adjacent/overlapping hits for the same recording and
  class when `merge_adjacent=True`).

  Args:
    db: Hoplite database with a `ScoreStore`.
    threshold: Minimum score (inclusive) for a window to trigger an annotation.
    provenance: Provenance string recorded on inserted annotations (e.g. model
      key).
    class_name: Optional single class to scan. If None, scans all classes in the
      score set.
    score_set: Optional score set name (auto-routed if unambiguous).
    deployments_filter: Optional filter on `deployments`.
    recordings_filter: Optional filter on `recordings`.
    start_date: Optional inclusive lower bound on `recordings.datetime`.
    end_date: Optional inclusive upper bound on `recordings.datetime`.
    merge_adjacent: If True, merges adjacent or overlapping qualifying windows
      for the same `(recording_id, class_name)`, keeping the maximum score.
    handle_duplicates: Duplicate handling passed to `db.insert_annotation()`.
    **extra_kwargs: Extra column values passed to each `db.insert_annotation()`.

  Returns:
    Sequence of inserted (or existing, for `'skip'`) annotation IDs.
  """
  score_store = getattr(db, '_score_store', None)
  if not isinstance(score_store, ScoreStore):
    raise NotImplementedError(
        'Database does not support score threshold scanning.'
    )

  hits = score_store.iter_threshold_hits(
      threshold=threshold,
      class_name=class_name,
      score_set=score_set,
      deployments_filter=deployments_filter,
      recordings_filter=recordings_filter,
      start_date=start_date,
      end_date=end_date,
  )
  if not hits:
    return []

  if 'model_score' not in db.get_extra_table_columns().get('annotations', {}):
    db.add_extra_table_column('annotations', 'model_score', float)

  for key, value in extra_kwargs.items():
    if key not in db.get_extra_table_columns().get('annotations', {}):
      db.add_extra_table_column('annotations', key, type(value))

  # Group by (recording_id, class_name) and optionally merge adjacent windows.
  grouped: dict[tuple[int, str], list[tuple[float, float, float]]] = (
      collections.defaultdict(list)
  )
  for rec_id, start_s, end_s, cls, score in hits:
    grouped[(rec_id, cls)].append((start_s, end_s, score))

  annotation_ids: list[int] = []
  for (rec_id, cls), segments in sorted(grouped.items()):
    segments.sort(key=lambda seg: (seg[0], seg[1]))
    if merge_adjacent:
      merged: list[tuple[float, float, float]] = []
      curr_start, curr_end, curr_score = segments[0]
      for start_s, end_s, score in segments[1:]:
        if start_s <= curr_end + 1e-5:
          curr_end = max(curr_end, end_s)
          curr_score = max(curr_score, score)
        else:
          merged.append((curr_start, curr_end, curr_score))
          curr_start, curr_end, curr_score = start_s, end_s, score
      merged.append((curr_start, curr_end, curr_score))
      final_segments = merged
    else:
      final_segments = segments

    for start_s, end_s, score in final_segments:
      ann_id = db.insert_annotation(
          recording_id=rec_id,
          offsets=[start_s, end_s],
          label=cls,
          label_type=datatypes.LabelType.POSITIVE,
          provenance=provenance,
          handle_duplicates=handle_duplicates,
          model_score=score,
          **extra_kwargs,
      )
      annotation_ids.append(ann_id)

  return annotation_ids
