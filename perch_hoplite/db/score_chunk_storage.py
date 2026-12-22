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

"""Chunk storage interface and implementations for dense classifier scores.

Defines the `ScoreChunkStorage` protocol along with two implementations:
  - `ParquetFileChunkStorage`: atomic on-disk Parquet chunk files under
    `<db_path>/scores/<score_set>/deployment_<id>_<n>.parquet` (and
    `deployment_unassigned_<n>.parquet`).
  - `InMemoryScoreChunkStorage`: pure in-memory Arrow-table chunk storage with
    no filesystem I/O.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence
import shutil
from typing import Protocol

from etils import epath
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCORES_DIRNAME = 'scores'
UNASSIGNED_DEPLOYMENT_PREFIX = 'deployment_unassigned_'


class ScoreChunkStorage(Protocol):
  """Storage backend for score chunks (on-disk Parquet files or in-memory)."""

  def next_chunk_rel_path(
      self, score_set: str, deployment_id: int | None
  ) -> str:
    """Allocates the next unused relative chunk key for `(score_set, dep)`."""

  def chunk_exists(self, rel_path: str) -> bool:
    """Returns whether `rel_path` exists in storage."""

  def read_chunk(
      self,
      rel_path: str,
      *,
      columns: Sequence[str] | None = None,
      recording_ids: Sequence[int] | None = None,
  ) -> pa.Table:
    """Reads a chunk as a PyArrow Table, optionally projecting/filtering."""

  def write_chunk(self, rel_path: str, table: pa.Table) -> None:
    """Atomically writes or replaces a chunk table at `rel_path`."""

  def delete_chunk(self, rel_path: str) -> None:
    """Deletes a chunk if it exists."""

  def delete_score_set(self, score_set: str) -> None:
    """Deletes any remaining storage artifacts for `score_set`."""


class ParquetFileChunkStorage:
  """On-disk Parquet file implementation of `ScoreChunkStorage`."""

  def __init__(self, scores_dir: epath.Path) -> None:
    self.scores_dir = scores_dir

  def resolve_path(self, rel_path: str) -> epath.Path:
    """Resolves a chunk path relative to `scores_dir`."""
    return self.scores_dir / rel_path

  def next_chunk_rel_path(
      self, score_set: str, deployment_id: int | None
  ) -> str:
    """Computes the next unused chunk path relative to `scores_dir`."""
    prefix = (
        f'deployment_{int(deployment_id)}_'
        if deployment_id is not None
        else UNASSIGNED_DEPLOYMENT_PREFIX
    )
    set_dir = self.scores_dir / score_set
    existing_suffixes = []
    if set_dir.exists():
      for path in set_dir.glob(f'{prefix}*.parquet'):
        suffix = path.stem[len(prefix) :]
        if suffix.isdigit():
          existing_suffixes.append(int(suffix))
    next_n = max(existing_suffixes, default=-1) + 1
    return f'{score_set}/{prefix}{next_n}.parquet'

  def chunk_exists(self, rel_path: str) -> bool:
    """Returns whether the Parquet file at `rel_path` exists on disk."""
    return self.resolve_path(rel_path).exists()

  def read_chunk(
      self,
      rel_path: str,
      *,
      columns: Sequence[str] | None = None,
      recording_ids: Sequence[int] | None = None,
  ) -> pa.Table:
    """Reads a Parquet chunk file, pushing down columns and `recording_id`."""
    full_path = self.resolve_path(rel_path)
    filters = (
        [('recording_id', 'in', list(recording_ids))]
        if recording_ids is not None
        else None
    )
    return pq.read_table(
        full_path.as_posix(),
        columns=list(columns) if columns is not None else None,
        filters=filters,
    )

  def write_chunk(self, rel_path: str, table: pa.Table) -> None:
    """Atomically writes a PyArrow Table to a Parquet file."""
    full_path = self.resolve_path(rel_path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = full_path.with_suffix('.parquet.tmp')
    pq.write_table(table, tmp_path.as_posix())
    tmp_path.replace(full_path)

  def delete_chunk(self, rel_path: str) -> None:
    """Unlinks a Parquet chunk file if present."""
    full_path = self.resolve_path(rel_path)
    if full_path.exists():
      full_path.unlink()

  def delete_score_set(self, score_set: str) -> None:
    """Removes the score set directory from disk if present."""
    set_dir = self.scores_dir / score_set
    if set_dir.exists():
      shutil.rmtree(set_dir.as_posix(), ignore_errors=True)


class InMemoryScoreChunkStorage:
  """In-memory Arrow-table implementation of `ScoreChunkStorage`."""

  def __init__(self) -> None:
    self._chunks: dict[str, pa.Table] = {}
    self._next_chunk_ids: collections.Counter[tuple[str, int | None]] = (
        collections.Counter()
    )

  def next_chunk_rel_path(
      self, score_set: str, deployment_id: int | None
  ) -> str:
    """Allocates the next unused in-memory chunk key."""
    prefix = (
        f'deployment_{int(deployment_id)}_'
        if deployment_id is not None
        else UNASSIGNED_DEPLOYMENT_PREFIX
    )
    dep_key = int(deployment_id) if deployment_id is not None else None
    next_n = self._next_chunk_ids[(score_set, dep_key)]
    self._next_chunk_ids[(score_set, dep_key)] += 1
    return f'{score_set}/{prefix}{next_n}.parquet'

  def chunk_exists(self, rel_path: str) -> bool:
    """Returns whether `rel_path` exists in memory."""
    return rel_path in self._chunks

  def read_chunk(
      self,
      rel_path: str,
      *,
      columns: Sequence[str] | None = None,
      recording_ids: Sequence[int] | None = None,
  ) -> pa.Table:
    """Reads an in-memory Arrow chunk with optional projection and filtering."""
    table = self._chunks[rel_path]
    if columns is not None and 'recording_id' in columns:
      table = table.select(list(columns))
      if recording_ids is not None:
        rec_col = table['recording_id'].to_numpy(zero_copy_only=False)
        table = table.filter(pa.array(np.isin(rec_col, list(recording_ids))))
      return table
    if recording_ids is not None:
      rec_col = table['recording_id'].to_numpy(zero_copy_only=False)
      table = table.filter(pa.array(np.isin(rec_col, list(recording_ids))))
    if columns is not None:
      table = table.select(list(columns))
    return table

  def write_chunk(self, rel_path: str, table: pa.Table) -> None:
    """Stores or replaces an Arrow table chunk in memory."""
    self._chunks[rel_path] = table

  def delete_chunk(self, rel_path: str) -> None:
    """Removes a chunk from memory if present."""
    self._chunks.pop(rel_path, None)

  def delete_score_set(self, score_set: str) -> None:
    """Removes all in-memory chunks for `score_set`."""
    prefix = f'{score_set}/'
    for rel_path in [k for k in self._chunks if k.startswith(prefix)]:
      del self._chunks[rel_path]
    for key in [k for k in self._next_chunk_ids if k[0] == score_set]:
      del self._next_chunk_ids[key]
