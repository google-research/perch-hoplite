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

"""Tests for ScoreStore across SQLiteUSearchDB and InMemoryGraphSearchDB."""

from collections.abc import Callable
import datetime as dt
import shutil

from etils import epath
from ml_collections import config_dict
import numpy as np
import pandas as pd
from perch_hoplite.db import datatypes
from perch_hoplite.db import in_mem_impl
from perch_hoplite.db import interface
from perch_hoplite.db import score_store
from perch_hoplite.db import sqlite_usearch_impl
import pyarrow.parquet as pq

from absl.testing import absltest
from absl.testing import parameterized


class _NoScoresDB(interface.HopliteDBInterface):
  """Minimal stub DB that does not override optional score methods."""

  def __init__(self):
    pass

  @classmethod
  def create(cls, **kwargs):
    return cls()

  def add_extra_table_column(self, table_name, column_name, column_type):
    raise NotImplementedError

  def get_extra_table_columns(self):
    return {}

  def commit(self):
    pass

  def rollback(self):
    pass

  def thread_split(self):
    return self

  def insert_metadata(self, key, value):
    raise NotImplementedError

  def get_metadata(self, key):
    raise NotImplementedError

  def remove_metadata(self, key):
    raise NotImplementedError

  def insert_deployment(
      self, name, project, latitude=None, longitude=None, **kwargs
  ):
    raise NotImplementedError

  def get_deployment(self, deployment_id):
    raise NotImplementedError

  def remove_deployment(self, deployment_id):
    raise NotImplementedError

  def insert_recording(
      self, filename, datetime=None, deployment_id=None, **kwargs
  ):
    raise NotImplementedError

  def get_recording(self, recording_id):
    raise NotImplementedError

  def remove_recording(self, recording_id):
    raise NotImplementedError

  def insert_window(
      self,
      recording_id,
      offsets,
      embedding=None,
      handle_duplicates='error',
      **kwargs,
  ):
    raise NotImplementedError

  def get_window(self, window_id, include_embedding=False):
    raise NotImplementedError

  def get_embedding(self, window_id):
    raise NotImplementedError

  def remove_window(self, window_id):
    raise NotImplementedError

  def insert_annotation(
      self,
      recording_id,
      offsets,
      label,
      label_type,
      provenance,
      handle_duplicates='error',
      **kwargs,
  ):
    raise NotImplementedError

  def get_annotation(self, annotation_id):
    raise NotImplementedError

  def remove_annotation(self, annotation_id):
    raise NotImplementedError

  def count_embeddings(self):
    return 0

  def match_window_ids(
      self,
      deployments_filter=None,
      recordings_filter=None,
      windows_filter=None,
      annotations_filter=None,
      limit=None,
  ):
    return []

  def get_all_projects(self):
    return []

  def get_all_deployments(self, filter=None):  # pylint: disable=redefined-builtin
    return []

  def get_all_recordings(self, filter=None):  # pylint: disable=redefined-builtin
    return []

  def get_all_windows(
      self,
      include_embedding=False,
      deployments_filter=None,
      recordings_filter=None,
      filter=None,  # pylint: disable=redefined-builtin
      annotations_filter=None,
  ):
    return []

  def get_all_annotations(self, filter=None):  # pylint: disable=redefined-builtin
    return []

  def get_all_labels(self, label_type=None):
    return []

  def count_each_label(self, label_type=None):
    raise NotImplementedError

  def get_embedding_dim(self):
    return 0

  def get_embedding_dtype(self):
    return np.float16


def _utc(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0
) -> dt.datetime:
  return dt.datetime(year, month, day, hour, minute, tzinfo=dt.timezone.utc)


class ScoreStoreTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.tempdir = epath.Path(self.create_tempdir().full_path)

  def _create_scores_only_db(
      self, name: str = 'scores_db'
  ) -> sqlite_usearch_impl.SQLiteUSearchDB:
    return sqlite_usearch_impl.SQLiteUSearchDB.create(
        (self.tempdir / name).as_posix(),
        use_embeddings=False,
    )

  def _populate_basic_db(
      self,
      name: str = 'basic_db',
      classes: tuple[str, ...] = ('crow', 'owl', 'frog'),
  ) -> tuple[sqlite_usearch_impl.SQLiteUSearchDB, dict[str, int]]:
    db = self._create_scores_only_db(name)
    db.add_extra_table_column('deployments', 'habitat', str)
    db.add_extra_table_column('recordings', 'device_id', str)

    dep1 = db.insert_deployment(
        name='site_a',
        project='proj1',
        latitude=37.0,
        longitude=-122.0,
        habitat='forest',
    )
    dep2 = db.insert_deployment(
        name='site_b',
        project='proj2',
        latitude=38.0,
        longitude=-121.0,
        habitat='meadow',
    )
    rec1 = db.insert_recording(
        filename='a1.wav',
        datetime=_utc(2025, 6, 1, 6, 0),
        deployment_id=dep1,
        device_id='dev1',
    )
    rec2 = db.insert_recording(
        filename='a2.wav',
        datetime=_utc(2025, 6, 2, 6, 0),
        deployment_id=dep1,
        device_id='dev1',
    )
    rec3 = db.insert_recording(
        filename='b1.wav',
        datetime=_utc(2025, 6, 8, 6, 0),
        deployment_id=dep2,
        device_id='dev2',
    )
    db.commit()

    db.register_score_set('default', classes)
    # Deployment 1: 4 windows across 2 recordings.
    db.insert_scores(
        recording_ids=[rec1, rec1, rec2, rec2],
        start_times=[0.0, 5.0, 0.0, 5.0],
        end_times=[5.0, 10.0, 5.0, 10.0],
        scores=np.array(
            [
                [0.10, 0.80, 0.20],
                [0.90, 0.10, 0.30],
                [0.50, 0.60, 0.40],
                [0.70, 0.20, 0.50],
            ],
            dtype=np.float32,
        ),
        deployment_id=dep1,
    )
    # Deployment 2: 2 windows in 1 recording.
    db.insert_scores(
        recording_ids=[rec3, rec3],
        start_times=[0.0, 5.0],
        end_times=[5.0, 10.0],
        scores=np.array(
            [
                [0.25, 0.95, 0.15],
                [0.85, 0.05, 0.90],
            ],
            dtype=np.float32,
        ),
        deployment_id=dep2,
    )
    db.commit()
    ids = {
        'dep1': dep1,
        'dep2': dep2,
        'rec1': rec1,
        'rec2': rec2,
        'rec3': rec3,
    }
    return db, ids

  # ------------------------------------------------------------------
  # Score-set lifecycle & validation
  # ------------------------------------------------------------------

  def test_register_list_get_and_remove_score_set(self):
    db = self._create_scores_only_db()
    self.assertEmpty(db.list_score_sets())

    db.register_score_set('perch_v2', ['crow', 'owl'])
    # Re-registering with identical vocabulary and dtype is idempotent.
    db.register_score_set('perch_v2', ['crow', 'owl'], dtype=np.float16)
    self.assertEqual(db.list_score_sets(), ('perch_v2',))
    self.assertEqual(db.get_score_classes(), ('crow', 'owl'))
    self.assertEqual(db.get_score_classes('perch_v2'), ('crow', 'owl'))

    # Mutating classes or dtype raises ValueError.
    with self.assertRaisesRegex(ValueError, 'immutable class vocabulary'):
      db.register_score_set('perch_v2', ['crow', 'owl', 'frog'])
    with self.assertRaisesRegex(ValueError, 'immutable class vocabulary'):
      db.register_score_set('perch_v2', ['owl', 'crow'])
    with self.assertRaisesRegex(ValueError, 'immutable class vocabulary'):
      db.register_score_set('perch_v2', ['crow', 'owl'], dtype=np.float32)

    dep_id = db.insert_deployment(name='d', project='p')
    rec_id = db.insert_recording(filename='f.wav', deployment_id=dep_id)
    db.insert_scores(
        [rec_id], [0.0], [5.0], np.array([[0.5, 0.25]]), score_set='perch_v2'
    )
    db.commit()
    self.assertTrue((db.scores_dir / 'perch_v2').exists())

    db.remove_score_set('perch_v2')
    db.commit()
    self.assertEmpty(db.list_score_sets())
    self.assertFalse((db.scores_dir / 'perch_v2').exists())
    self.assertEqual(db.count_scored_windows(), 0)

    with self.assertRaises(KeyError):
      db.remove_score_set('perch_v2')

  @parameterized.named_parameters(
      ('empty_name', '', ['a'], np.float16, 'Invalid score_set name'),
      ('leading_dash', '-bad', ['a'], np.float16, 'Invalid score_set name'),
      ('slash_in_name', 'a/b', ['a'], np.float16, 'Invalid score_set name'),
      ('empty_classes', 'ok', [], np.float16, 'non-empty sequence'),
      ('empty_label', 'ok', [''], np.float16, 'non-empty string'),
      ('duplicate_label', 'ok', ['a', 'a'], np.float16, 'Duplicate class'),
      ('reserved_rec_id', 'ok', ['recording_id'], np.float16, 'reserved'),
      ('reserved_start', 'ok', ['start_time'], np.float16, 'reserved'),
      ('reserved_end', 'ok', ['end_time'], np.float16, 'reserved'),
      ('bad_dtype', 'ok', ['a'], np.float64, 'Unsupported score dtype'),
  )
  def test_register_score_set_validation(
      self, name: str, classes: list[str], dtype, error_regex: str
  ):
    db = self._create_scores_only_db()
    with self.assertRaisesRegex(ValueError, error_regex):
      db.register_score_set(name, classes, dtype=dtype)

  def test_insert_scores_auto_registers_and_validates(self):
    db = self._create_scores_only_db()
    dep_id = db.insert_deployment(name='d', project='p')
    rec_id = db.insert_recording(filename='f.wav', deployment_id=dep_id)
    db.commit()

    # Unregistered score set without classes raises.
    with self.assertRaisesRegex(ValueError, 'is not registered'):
      db.insert_scores([rec_id], [0.0], [5.0], np.array([[0.1, 0.2]]))

    # Auto-registers when classes are provided.
    db.insert_scores(
        [rec_id],
        [0.0],
        [5.0],
        np.array([[0.1, 0.2]]),
        score_set='auto_set',
        classes=['c1', 'c2'],
    )
    self.assertEqual(db.list_score_sets(), ('auto_set',))
    self.assertEqual(db.get_score_classes('auto_set'), ('c1', 'c2'))

    # Passing different classes on subsequent insert raises.
    rec2 = db.insert_recording(filename='f2.wav', deployment_id=dep_id)
    with self.assertRaisesRegex(ValueError, 'fixed vocabulary'):
      db.insert_scores(
          [rec2],
          [0.0],
          [5.0],
          np.array([[0.1, 0.2]]),
          score_set='auto_set',
          classes=['c1', 'c3'],
      )

    # Wrong column count raises.
    with self.assertRaisesRegex(ValueError, 'expected 2'):
      db.insert_scores(
          [rec2],
          [0.0],
          [5.0],
          np.array([[0.1, 0.2, 0.3]]),
          score_set='auto_set',
      )

    # Mismatched sequence lengths raise.
    with self.assertRaisesRegex(ValueError, 'same length'):
      db.insert_scores(
          [rec2],
          [0.0, 5.0],
          [5.0],
          np.array([[0.1, 0.2]]),
          score_set='auto_set',
      )

    # Unknown recording ID raises.
    with self.assertRaisesRegex(ValueError, 'Unknown recording_ids'):
      db.insert_scores(
          [9999], [0.0], [5.0], np.array([[0.1, 0.2]]), score_set='auto_set'
      )

    # Wrong deployment_id raises.
    dep2 = db.insert_deployment(name='d2', project='p')
    with self.assertRaisesRegex(ValueError, 'do not belong to deployment_id'):
      db.insert_scores(
          [rec2],
          [0.0],
          [5.0],
          np.array([[0.1, 0.2]]),
          score_set='auto_set',
          deployment_id=dep2,
      )

  def test_readonly_blocks_score_mutations(self):
    db, ids = self._populate_basic_db()
    db_path = db.db_path.as_posix()
    ro_db = sqlite_usearch_impl.SQLiteUSearchDB.create(
        db_path, readonly=True, use_embeddings=False
    )
    with self.assertRaisesRegex(RuntimeError, 'read-only'):
      ro_db.register_score_set('new_set', ['a'])
    with self.assertRaisesRegex(RuntimeError, 'read-only'):
      ro_db.insert_scores(
          [ids['rec1']],
          [0.0],
          [5.0],
          np.array([[0.1, 0.2, 0.3]]),
          handle_existing_recordings='overwrite',
      )
    with self.assertRaisesRegex(RuntimeError, 'read-only'):
      ro_db.remove_score_set('default')

  # ------------------------------------------------------------------
  # Chunking, dtype storage, unassigned recordings, existing handling
  # ------------------------------------------------------------------

  def test_parquet_schema_dtypes_and_multi_deployment_grouping(self):
    db = self._create_scores_only_db()
    dep1 = db.insert_deployment(name='d1', project='p')
    dep2 = db.insert_deployment(name='d2', project='p')
    rec1 = db.insert_recording(filename='r1.wav', deployment_id=dep1)
    rec2 = db.insert_recording(filename='r2.wav', deployment_id=dep2)
    rec_unassigned = db.insert_recording(
        filename='unassigned.wav', deployment_id=None
    )
    db.commit()

    # Default float16 score set with mixed deployments in one insert call.
    db.register_score_set('f16_set', ['sp a', 'sp-b'])
    db.insert_scores(
        recording_ids=[rec1, rec2, rec_unassigned],
        start_times=[0.0, 0.0, 0.0],
        end_times=[5.0, 5.0, 5.0],
        scores=np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        score_set='f16_set',
    )
    # Float32 score set.
    db.register_score_set('f32_set', ['sp a'], dtype=np.float32)
    db.insert_scores(
        recording_ids=[rec1],
        start_times=[0.0],
        end_times=[5.0],
        scores=np.array([[0.123456]], dtype=np.float32),
        score_set='f32_set',
    )
    db.commit()

    # Check chunk paths & schemas on disk.
    f16_files = sorted(
        p.name for p in (db.scores_dir / 'f16_set').glob('*.parquet')
    )
    self.assertEqual(
        f16_files,
        [
            f'deployment_{dep1}_0.parquet',
            f'deployment_{dep2}_0.parquet',
            'deployment_unassigned_0.parquet',
        ],
    )
    f16_schema = pq.read_schema(
        (db.scores_dir / 'f16_set' / f'deployment_{dep1}_0.parquet').as_posix()
    )
    self.assertEqual(str(f16_schema.field('sp a').type), 'halffloat')
    self.assertEqual(str(f16_schema.field('sp-b').type), 'halffloat')

    f32_schema = pq.read_schema(
        (db.scores_dir / 'f32_set' / f'deployment_{dep1}_0.parquet').as_posix()
    )
    self.assertEqual(str(f32_schema.field('sp a').type), 'float')

    # Unassigned deployment_id preserved as None in ScoreBatch.
    batch = db.get_scores(score_set='f16_set')
    self.assertLen(batch, 3)
    self.assertIn(None, batch.deployment_ids.tolist())
    self.assertEqual(db.count_scored_windows(score_set='f16_set'), 3)
    self.assertEqual(
        db.count_scored_windows(deployment_id=dep1, score_set='f16_set'), 1
    )

  def test_handle_existing_recordings_error_skip_and_overwrite(self):
    db = self._create_scores_only_db()
    dep = db.insert_deployment(name='d1', project='p')
    r1 = db.insert_recording(filename='r1.wav', deployment_id=dep)
    r2 = db.insert_recording(filename='r2.wav', deployment_id=dep)
    r3 = db.insert_recording(filename='r3.wav', deployment_id=dep)
    r4 = db.insert_recording(filename='r4.wav', deployment_id=dep)
    db.register_score_set('default', ['crow', 'owl'])

    # Chunk 0 holds r1 and r2; chunk 1 holds r3.
    db.insert_scores(
        [r1, r2], [0.0, 0.0], [5.0, 5.0], np.array([[0.1, 0.2], [0.3, 0.4]])
    )
    db.insert_scores([r3], [0.0], [5.0], np.array([[0.5, 0.6]]))
    db.commit()
    self.assertEqual(db.get_scored_recording_ids(), {r1, r2, r3})
    self.assertEqual(db.count_scored_windows(), 3)

    # 'error' is atomic: r4 must NOT be inserted when r1 collides.
    with self.assertRaisesRegex(ValueError, 'already have scores'):
      db.insert_scores(
          [r1, r4],
          [0.0, 0.0],
          [5.0, 5.0],
          np.array([[0.9, 0.9], [0.7, 0.8]]),
          handle_existing_recordings='error',
      )
    self.assertEqual(db.get_scored_recording_ids(), {r1, r2, r3})

    # 'skip' inserts only r4, leaving r1 untouched.
    db.insert_scores(
        [r1, r4],
        [0.0, 0.0],
        [5.0, 5.0],
        np.array([[0.9, 0.9], [0.7, 0.8]]),
        handle_existing_recordings='skip',
    )
    self.assertEqual(db.get_scored_recording_ids(), {r1, r2, r3, r4})
    np.testing.assert_allclose(
        db.get_scores_batch([r1, r4], [0.0, 0.0], [5.0, 5.0]),
        np.array([[0.1, 0.2], [0.7, 0.8]], dtype=np.float16),
        atol=1e-3,
    )

    # 'overwrite' across two chunks (r1 in chunk 0, r3 in chunk 1), changing
    # r1 from 1 window to 2 windows while keeping sibling r2 intact.
    db.insert_scores(
        [r1, r1, r3],
        [0.0, 5.0, 0.0],
        [5.0, 10.0, 5.0],
        np.array([[0.91, 0.11], [0.92, 0.12], [0.85, 0.15]]),
        handle_existing_recordings='overwrite',
    )
    db.commit()
    self.assertEqual(db.count_scored_windows(), 5)
    np.testing.assert_allclose(
        db.get_scores_batch(
            [r1, r1, r2, r3, r4],
            [0.0, 5.0, 0.0, 0.0, 0.0],
            [5.0, 10.0, 5.0, 5.0, 5.0],
        ),
        np.array(
            [
                [0.91, 0.11],
                [0.92, 0.12],
                [0.3, 0.4],
                [0.85, 0.15],
                [0.7, 0.8],
            ],
            dtype=np.float16,
        ),
        atol=1e-3,
    )
    # Verify overwritten chunk preserved float16 dtype on disk.
    schema = pq.read_schema(
        (db.scores_dir / 'default' / f'deployment_{dep}_0.parquet').as_posix()
    )
    self.assertEqual(str(schema.field('crow').type), 'halffloat')

  # ------------------------------------------------------------------
  # Cascading removals
  # ------------------------------------------------------------------

  def test_remove_recording_rewrites_shared_chunk_and_unlinks_sole_chunk(self):
    db, ids = self._populate_basic_db()
    dep1_chunk = (
        db.scores_dir / 'default' / f'deployment_{ids["dep1"]}_0.parquet'
    )
    dep2_chunk = (
        db.scores_dir / 'default' / f'deployment_{ids["dep2"]}_0.parquet'
    )
    self.assertTrue(dep1_chunk.exists())
    self.assertTrue(dep2_chunk.exists())

    # Removing rec1 from shared chunk rewrites chunk, keeping rec2 intact.
    db.remove_recording(ids['rec1'])
    db.commit()
    self.assertTrue(dep1_chunk.exists())
    self.assertEqual(db.get_scored_recording_ids(), {ids['rec2'], ids['rec3']})
    self.assertEqual(db.count_scored_windows(), 4)
    batch = db.get_scores(
        deployments_filter=config_dict.create(eq=dict(id=ids['dep1']))
    )
    self.assertEqual(set(batch.recording_ids.tolist()), {ids['rec2']})

    # Removing rec3 (sole recording in dep2_chunk) unlinks the Parquet file.
    db.remove_recording(ids['rec3'])
    db.commit()
    self.assertFalse(dep2_chunk.exists())
    self.assertEqual(db.get_scored_recording_ids(), {ids['rec2']})
    self.assertEqual(db.count_scored_windows(), 2)

  def test_remove_deployment_unlinks_chunks_across_score_sets(self):
    db, ids = self._populate_basic_db()
    db.register_score_set('second', ['wren'])
    db.insert_scores(
        [ids['rec1']], [0.0], [5.0], np.array([[0.8]]), score_set='second'
    )
    db.commit()

    chunk_default = (
        db.scores_dir / 'default' / f'deployment_{ids["dep1"]}_0.parquet'
    )
    chunk_second = (
        db.scores_dir / 'second' / f'deployment_{ids["dep1"]}_0.parquet'
    )
    self.assertTrue(chunk_default.exists())
    self.assertTrue(chunk_second.exists())

    db.remove_deployment(ids['dep1'])
    db.commit()
    self.assertFalse(chunk_default.exists())
    self.assertFalse(chunk_second.exists())
    self.assertEqual(
        db.get_scored_recording_ids(score_set='default'), {ids['rec3']}
    )
    self.assertEmpty(db.get_scored_recording_ids(score_set='second'))
    self.assertEqual(db.count_scored_windows(score_set='default'), 2)

  # ------------------------------------------------------------------
  # get_scores, ScoreBatch, get_scores_batch
  # ------------------------------------------------------------------

  def test_get_scores_filtering_projection_and_score_batch(self):
    db, ids = self._populate_basic_db()

    full = db.get_scores()
    self.assertLen(full, 6)
    self.assertEqual(full.class_labels, ('crow', 'owl', 'frog'))
    self.assertEqual(full.scores.shape, (6, 3))
    self.assertEqual(full.scores.dtype, np.float16)

    # Indexing (positive, negative, out-of-bounds).
    first = full[0]
    self.assertEqual(first['class_labels'], ('crow', 'owl', 'frog'))
    self.assertEqual(first['scores'].shape, (3,))
    last = full[-1]
    self.assertEqual(last['recording_id'], full.recording_ids[-1])
    with self.assertRaises(IndexError):
      _ = full[6]
    with self.assertRaises(IndexError):
      _ = full[-7]

    # to_pandas()
    df = full.to_pandas()
    self.assertEqual(
        list(df.columns),
        [
            'deployment_id',
            'recording_id',
            'start_time',
            'end_time',
            'crow',
            'owl',
            'frog',
        ],
    )
    self.assertLen(df, 6)

    # Class subset + deployment filter + date filter.
    filtered = db.get_scores(
        deployments_filter=config_dict.create(eq=dict(project='proj1')),
        start_date=_utc(2025, 6, 2, 0, 0),
        end_date=_utc(2025, 6, 3, 0, 0),
        classes=['frog', 'crow'],
    )
    self.assertLen(filtered, 2)
    self.assertEqual(filtered.class_labels, ('frog', 'crow'))
    self.assertEqual(set(filtered.recording_ids.tolist()), {ids['rec2']})
    np.testing.assert_allclose(
        filtered.scores,
        np.array([[0.40, 0.50], [0.50, 0.70]], dtype=np.float16),
        atol=1e-3,
    )

    # Empty result when no recordings match.
    empty = db.get_scores(
        recordings_filter=config_dict.create(eq=dict(filename='none.wav'))
    )
    self.assertEmpty(empty)
    self.assertEqual(empty.scores.shape, (0, 3))

  def test_get_scores_batch_exact_tolerance_subset_and_missing(self):
    db, ids = self._populate_basic_db()

    # Exact + ±1e-7 float tolerance across both deployment chunks.
    mat = db.get_scores_batch(
        recording_ids=[ids['rec3'], ids['rec1']],
        start_times=[5.0 + 1e-7, 5.0 - 1e-7],
        end_times=[10.0, 10.0],
        classes=['owl', 'crow'],
    )
    self.assertEqual(mat.shape, (2, 2))
    np.testing.assert_allclose(
        mat, np.array([[0.05, 0.85], [0.10, 0.90]], dtype=np.float16), atol=1e-3
    )

    # Empty input.
    empty = db.get_scores_batch([], [], [], classes=['crow'])
    self.assertEqual(empty.shape, (0, 1))

    # Missing window raises KeyError naming the missing batch index.
    with self.assertRaisesRegex(KeyError, r'\[1\]'):
      db.get_scores_batch(
          recording_ids=[ids['rec1'], ids['rec1']],
          start_times=[0.0, 99.0],
          end_times=[5.0, 104.0],
      )

  # ------------------------------------------------------------------
  # select_scores: top, random, binned, stratification, filters
  # ------------------------------------------------------------------

  def test_select_scores_top_and_filters(self):
    db, ids = self._populate_basic_db()

    top2 = db.select_scores('crow', selection='top', n=2)
    self.assertLen(top2, 2)
    np.testing.assert_allclose(
        top2['score'].to_numpy(), [0.90, 0.85], atol=1e-3
    )
    self.assertNotIn('stratum', top2.columns)

    # min_score / max_score + deployments_filter + recordings_filter + dates.
    bounded = db.select_scores(
        'crow',
        selection='top',
        n=10,
        min_score=0.20,
        max_score=0.80,
        deployments_filter=config_dict.create(eq=dict(habitat='forest')),
        recordings_filter=config_dict.create(eq=dict(device_id='dev1')),
        start_date=_utc(2025, 6, 2, 0, 0),
        end_date=_utc(2025, 6, 3, 0, 0),
    )
    self.assertLen(bounded, 2)
    self.assertEqual(set(bounded['recording_id'].tolist()), {ids['rec2']})
    np.testing.assert_allclose(
        bounded['score'].to_numpy(), [0.70, 0.50], atol=1e-3
    )

  def test_select_scores_stratification_and_date_bins(self):
    db, ids = self._populate_basic_db()

    # by_deployment=True.
    by_dep = db.select_scores('crow', selection='top', n=1, by_deployment=True)
    self.assertLen(by_dep, 2)
    self.assertIn('stratum', by_dep.columns)
    dep_scores = dict(zip(by_dep['deployment_id'], by_dep['score']))
    self.assertAlmostEqual(dep_scores[ids['dep1']], 0.90, places=2)
    self.assertAlmostEqual(dep_scores[ids['dep2']], 0.85, places=2)

    # by_deployment_fields with extra column.
    by_hab = db.select_scores(
        'owl', selection='top', n=1, by_deployment_fields=['habitat']
    )
    self.assertIn('habitat', by_hab.columns)
    hab_scores = dict(zip(by_hab['habitat'], by_hab['score']))
    self.assertAlmostEqual(hab_scores['forest'], 0.80, places=2)
    self.assertAlmostEqual(hab_scores['meadow'], 0.95, places=2)

    # date_bins='day' (3 distinct days: June 1, 2, 8).
    by_day = db.select_scores('crow', selection='top', n=1, date_bins='day')
    self.assertLen(by_day, 3)
    self.assertIn('date_bin_label', by_day.columns)

    # date_bins='week' (June 1 is Sun of May 26 week; June 2 & 8 are Mon & Sun
    # of June 2 week -> 2 distinct ISO weeks).
    by_week = db.select_scores('crow', selection='top', n=1, date_bins='week')
    self.assertLen(by_week, 2)

    # Explicit date_bins + by_deployment composed.
    explicit_bins = [
        (_utc(2025, 6, 1), 'early'),
        (_utc(2025, 6, 5), 'late'),
    ]
    composed = db.select_scores(
        'crow',
        selection='top',
        n=1,
        by_deployment=True,
        date_bins=explicit_bins,
    )
    self.assertLen(composed, 2)
    self.assertIsInstance(composed['stratum'].iloc[0], dict)
    self.assertEqual(set(composed['date_bin_label']), {'early', 'late'})

  def test_select_scores_random_deterministic_across_chunk_layouts(self):
    # Create two DBs with identical rows split into 1 chunk vs 3 chunks.
    def make_db(name: str, split_chunks: bool):
      db = self._create_scores_only_db(name)
      dep = db.insert_deployment(name='d', project='p')
      recs = [
          db.insert_recording(filename=f'r{i}.wav', deployment_id=dep)
          for i in range(6)
      ]
      db.register_score_set('default', ['crow'])
      rng = np.random.default_rng(123)
      all_scores = rng.random((24, 1)).astype(np.float16)

      def _expand_windows(rec_list: list[int]):
        rec_ids, starts, ends = [], [], []
        for r in rec_list:
          for k in range(4):
            rec_ids.append(r)
            starts.append(float(k * 5))
            ends.append(float((k + 1) * 5))
        return rec_ids, starts, ends

      if not split_chunks:
        rec_ids, starts, ends = _expand_windows(recs)
        db.insert_scores(rec_ids, starts, ends, all_scores)
      else:
        for chunk_i in range(3):
          sub_recs = recs[chunk_i * 2 : (chunk_i + 1) * 2]
          rec_ids, starts, ends = _expand_windows(sub_recs)
          db.insert_scores(
              rec_ids,
              starts,
              ends,
              all_scores[chunk_i * 8 : (chunk_i + 1) * 8],
          )
      db.commit()
      return db

    db_single = make_db('rand_single', split_chunks=False)
    db_multi = make_db('rand_multi', split_chunks=True)

    res_a = db_single.select_scores(
        'crow', selection='random', n=5, random_seed=42
    )
    res_b = db_multi.select_scores(
        'crow', selection='random', n=5, random_seed=42
    )
    res_diff_seed = db_single.select_scores(
        'crow', selection='random', n=5, random_seed=99
    )

    self.assertLen(res_a, 5)
    self.assertEqual(
        list(zip(res_a['recording_id'], res_a['start_time'])),
        list(zip(res_b['recording_id'], res_b['start_time'])),
    )
    self.assertNotEqual(
        list(zip(res_a['recording_id'], res_a['start_time'])),
        list(zip(res_diff_seed['recording_id'], res_diff_seed['start_time'])),
    )

    # Unseeded random selection also succeeds.
    res_unseeded = db_single.select_scores('crow', selection='random', n=5)
    self.assertLen(res_unseeded, 5)

  def test_select_scores_binned(self):
    db = self._create_scores_only_db()
    dep = db.insert_deployment(name='d', project='p')
    rec = db.insert_recording(filename='r.wav', deployment_id=dep)
    db.register_score_set('default', ['crow', 'flat'])
    # 10 windows: linearly spaced crow scores 0.1..1.0 and constant flat=0.5.
    crow_scores = np.linspace(0.1, 1.0, 10, dtype=np.float32)
    flat_scores = np.full(10, 0.5, dtype=np.float32)
    db.insert_scores(
        [rec] * 10,
        [float(i * 5) for i in range(10)],
        [float((i + 1) * 5) for i in range(10)],
        np.column_stack([crow_scores, flat_scores]),
    )
    db.commit()

    # 3 bins: [0, 0.5, 0.75, 1.0], n=2 per bin -> up to 6 rows.
    binned = db.select_scores(
        'crow', selection='binned', n=2, bin_edges=[0.0, 0.5, 0.75, 1.0]
    )
    self.assertEqual(set(binned['bin_idx']), {0, 1, 2})
    self.assertLen(binned, 6)
    # Scores in bin 0 <= bin 1 <= bin 2.
    max_b0 = binned[binned['bin_idx'] == 0]['score'].max()
    min_b1 = binned[binned['bin_idx'] == 1]['score'].min()
    max_b1 = binned[binned['bin_idx'] == 1]['score'].max()
    min_b2 = binned[binned['bin_idx'] == 2]['score'].min()
    self.assertLessEqual(max_b0, min_b1)
    self.assertLessEqual(max_b1, min_b2)

    # Partial range [0.5, 1.0]: excludes scores below median.
    upper = db.select_scores(
        'crow', selection='binned', n=10, bin_edges=[0.5, 1.0]
    )
    self.assertEqual(set(upper['bin_idx']), {0})
    self.assertLen(upper, 5)
    self.assertGreaterEqual(upper['score'].min(), 0.55)

    # Constant scores: no crash, no duplicate windows across bins.
    const_res = db.select_scores(
        'flat', selection='binned', n=3, bin_edges=[0.0, 0.5, 1.0]
    )
    self.assertLen(const_res, 3)
    self.assertEqual(set(const_res['bin_idx']), {0})

  def test_select_scores_validation_errors(self):
    db, _ = self._populate_basic_db()
    with self.assertRaisesRegex(ValueError, '`n` must be a positive integer'):
      db.select_scores('crow', n=0)
    with self.assertRaisesRegex(ValueError, '`bin_edges`'):
      db.select_scores('crow', selection='binned', n=2)
    with self.assertRaisesRegex(ValueError, 'non-decreasing'):
      db.select_scores('crow', selection='binned', n=2, bin_edges=[0.8, 0.2])
    with self.assertRaisesRegex(ValueError, 'not both'):
      db.select_scores(
          'crow', n=1, by_deployment=True, by_deployment_fields=['project']
      )
    with self.assertRaisesRegex(ValueError, 'Unknown column'):
      db.select_scores(
          'crow',
          n=1,
          deployments_filter=config_dict.create(eq=dict(deployment_id=1)),
      )
    with self.assertRaisesRegex(ValueError, 'Unknown class'):
      db.select_scores('not_a_bird', n=1)

  # ------------------------------------------------------------------
  # sampling_effort
  # ------------------------------------------------------------------

  def test_sampling_effort_preserves_zero_count_strata(self):
    db, ids = self._populate_basic_db()
    # Add a third deployment with zero scored windows.
    dep3 = db.insert_deployment(
        name='site_empty', project='proj3', habitat='desert'
    )
    db.commit()

    # Global effort.
    total_df = db.sampling_effort()
    self.assertEqual(total_df['n_windows'].tolist(), [6])

    # By deployment preserves dep3 with n_windows == 0.
    by_dep = db.sampling_effort(by_deployment=True)
    effort_by_dep = dict(zip(by_dep['deployment_id'], by_dep['n_windows']))
    self.assertEqual(effort_by_dep, {ids['dep1']: 4, ids['dep2']: 2, dep3: 0})

    # By deployment_fields + explicit date_bins cross product preserves zeros.
    bins = [(_utc(2025, 6, 1), 'early'), (_utc(2025, 6, 5), 'late')]
    grid = db.sampling_effort(by_deployment_fields=['habitat'], date_bins=bins)
    self.assertLen(grid, 6)  # 3 habitats x 2 date bins
    lookup = dict(
        zip(zip(grid['habitat'], grid['date_bin_label']), grid['n_windows'])
    )
    self.assertEqual(lookup[('forest', 'early')], 4)
    self.assertEqual(lookup[('forest', 'late')], 0)
    self.assertEqual(lookup[('meadow', 'early')], 0)
    self.assertEqual(lookup[('meadow', 'late')], 2)
    self.assertEqual(lookup[('desert', 'early')], 0)
    self.assertEqual(lookup[('desert', 'late')], 0)

  # ------------------------------------------------------------------
  # Multiple score sets & automatic routing
  # ------------------------------------------------------------------

  def test_multiple_score_sets_auto_routing_and_disambiguation(self):
    db = self._create_scores_only_db()
    dep = db.insert_deployment(name='d', project='p')
    rec = db.insert_recording(filename='r.wav', deployment_id=dep)
    db.commit()

    db.insert_scores(
        [rec],
        [0.0],
        [5.0],
        np.array([[0.9, 0.2]]),
        score_set='perch_v2',
        classes=['crow', 'owl'],
    )
    db.insert_scores(
        [rec],
        [0.0],
        [5.0],
        np.array([[0.7, 0.8]]),
        score_set='custom_clf',
        classes=['owl', 'frog'],
    )
    db.commit()
    self.assertEqual(db.list_score_sets(), ('custom_clf', 'perch_v2'))

    # Unique classes auto-route without specifying score_set.
    crow_df = db.select_scores('crow', n=1)
    self.assertAlmostEqual(crow_df['score'].iloc[0], 0.9, places=2)
    frog_df = db.select_scores('frog', n=1)
    self.assertAlmostEqual(frog_df['score'].iloc[0], 0.8, places=2)
    crow_batch = db.get_scores(classes=['crow'])
    self.assertAlmostEqual(float(crow_batch.scores[0, 0]), 0.9, places=2)

    # Shared class 'owl' is ambiguous unless score_set is given.
    with self.assertRaisesRegex(ValueError, 'exists in multiple score sets'):
      db.select_scores('owl', n=1)
    with self.assertRaisesRegex(ValueError, 'Multiple score sets exist'):
      db.get_scores()

    # Explicit score_set disambiguates.
    owl_perch = db.select_scores('owl', n=1, score_set='perch_v2')
    owl_custom = db.select_scores('owl', n=1, score_set='custom_clf')
    self.assertAlmostEqual(owl_perch['score'].iloc[0], 0.2, places=2)
    self.assertAlmostEqual(owl_custom['score'].iloc[0], 0.7, places=2)

  # ------------------------------------------------------------------
  # Portability, legacy backwards-compatibility, unified embeddings+scores
  # ------------------------------------------------------------------

  def test_db_directory_is_portable_when_moved(self):
    db, ids = self._populate_basic_db('orig_dir')
    orig_path = db.db_path
    moved_path = self.tempdir / 'moved_dir'
    shutil.move(orig_path.as_posix(), moved_path.as_posix())

    reopened = sqlite_usearch_impl.SQLiteUSearchDB.create(
        moved_path.as_posix(), use_embeddings=False
    )
    self.assertEqual(reopened.count_scored_windows(), 6)
    top1 = reopened.select_scores('crow', n=1)
    self.assertAlmostEqual(top1['score'].iloc[0], 0.90, places=2)
    mat = reopened.get_scores_batch([ids['rec1']], [5.0], [10.0])
    np.testing.assert_allclose(
        mat, np.array([[0.90, 0.10, 0.30]], dtype=np.float16), atol=1e-3
    )

  def test_legacy_sqlite_db_without_score_table_opens_readonly(self):
    db_dir = self.tempdir / 'legacy_db'
    cfg = sqlite_usearch_impl.get_default_usearch_config(embedding_dim=8)
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(
        db_dir.as_posix(), usearch_cfg=cfg
    )
    dep = db.insert_deployment(name='d', project='p')
    rec = db.insert_recording(filename='r.wav', deployment_id=dep)
    db.insert_window(
        recording_id=rec,
        offsets=[0.0, 5.0],
        embedding=np.ones(8, dtype=np.float32),
    )
    db.commit()

    # Confirm hoplite_score_chunks table was NOT created on an embeddings DB.
    tables = {
        row[0]
        for row in db.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    self.assertNotIn(score_store.SCORE_CHUNKS_TABLE, tables)

    # Open readonly and exercise all read-only score APIs safely.
    ro_db = sqlite_usearch_impl.SQLiteUSearchDB.create(
        db_dir.as_posix(), readonly=True
    )
    self.assertEmpty(ro_db.list_score_sets())
    self.assertEmpty(ro_db.get_scored_recording_ids())
    self.assertEqual(ro_db.count_scored_windows(), 0)
    self.assertEqual(ro_db.sampling_effort()['n_windows'].tolist(), [0])

  def test_unified_db_stores_embeddings_and_scores_together(self):
    db_dir = self.tempdir / 'unified_db'
    cfg = sqlite_usearch_impl.get_default_usearch_config(embedding_dim=16)
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(
        db_dir.as_posix(), usearch_cfg=cfg
    )
    dep = db.insert_deployment(name='d', project='p')
    rec = db.insert_recording(filename='r.wav', deployment_id=dep)
    emb = np.arange(16, dtype=np.float32)
    wid = db.insert_window(recording_id=rec, offsets=[0.0, 5.0], embedding=emb)
    db.insert_scores(
        [rec],
        [0.0],
        [5.0],
        np.array([[0.1, 0.9, 0.2]]),
        score_set='perch',
        classes=['a', 'b', 'c'],
    )
    db.commit()

    reopened = sqlite_usearch_impl.SQLiteUSearchDB.create(db_dir.as_posix())
    self.assertEqual(reopened.get_embedding_dim(), 16)
    np.testing.assert_allclose(reopened.get_embedding(wid), emb, atol=1e-2)
    self.assertEqual(reopened.get_score_classes('perch'), ('a', 'b', 'c'))
    self.assertEqual(reopened.count_scored_windows(), 1)
    top = reopened.select_scores('b', n=1)
    self.assertAlmostEqual(top['score'].iloc[0], 0.9, places=2)

  # ------------------------------------------------------------------
  # Helpers & InMemoryGraphSearchDB default NotImplementedError
  # ------------------------------------------------------------------

  def test_add_deployment_and_recording_metadata_helpers(self):
    db, ids = self._populate_basic_db()
    # Add an unassigned recording to verify object-dtype deployment_id join.
    rec_none = db.insert_recording(filename='orphan.wav', deployment_id=None)
    db.insert_scores([rec_none], [0.0], [5.0], np.array([[0.3, 0.3, 0.3]]))
    db.commit()

    df = db.get_scores().to_pandas()
    with_dep = score_store.add_deployment_metadata(db, df)
    self.assertIn('habitat', with_dep.columns)
    self.assertIn('deployment_name', with_dep.columns)
    self.assertLen(with_dep, len(df))
    # Calling again skips overlapping columns without suffixing or raising.
    with_dep_again = score_store.add_deployment_metadata(db, with_dep)
    self.assertEqual(list(with_dep_again.columns), list(with_dep.columns))

    with_rec = score_store.add_recording_metadata(db, with_dep)
    self.assertIn('device_id', with_rec.columns)
    self.assertIn('filename', with_rec.columns)
    # deployment_id is not duplicated.
    self.assertEqual(list(with_rec.columns).count('deployment_id'), 1)
    rec1_rows = with_rec[with_rec['recording_id'] == ids['rec1']]
    self.assertTrue((rec1_rows['device_id'] == 'dev1').all())

    # Empty DataFrame preserves expected schema without dtype merge errors.
    empty_df = pd.DataFrame({
        'deployment_id': pd.Series(dtype=np.int64),
        'recording_id': pd.Series(dtype=np.int64),
    })
    empty_joined = score_store.add_deployment_metadata(db, empty_df)
    self.assertEmpty(empty_joined)
    self.assertIn('habitat', empty_joined.columns)

    with self.assertRaisesRegex(ValueError, 'is not a column'):
      score_store.add_deployment_metadata(db, pd.DataFrame({'x': [1]}))
    with self.assertRaisesRegex(ValueError, 'is not a column'):
      score_store.add_recording_metadata(db, pd.DataFrame({'x': [1]}))

  def test_add_annotations_from_score_threshold(self):
    db = self._create_scores_only_db()
    dep = db.insert_deployment(name='d', project='p')
    rec = db.insert_recording(filename='r.wav', deployment_id=dep)
    db.register_score_set('default', ['crow', 'owl'])
    # Three windows: [0,5] & [5,10] adjacent above 0.5 for crow; [15,20] apart.
    db.insert_scores(
        [rec, rec, rec],
        [0.0, 5.0, 15.0],
        [5.0, 10.0, 20.0],
        np.array([[0.6, 0.2], [0.85, 0.9], [0.7, 0.1]]),
    )
    db.commit()

    # merge_adjacent=True merges [0,5] and [5,10] into [0,10] (max score 0.85).
    ann_ids = score_store.add_annotations_from_score_threshold(
        db,
        threshold=0.5,
        provenance='perch_v2',
        class_name='crow',
        merge_adjacent=True,
    )
    self.assertLen(ann_ids, 2)
    anns = sorted(db.get_all_annotations(), key=lambda a: a.offsets[0])
    self.assertEqual(anns[0].offsets, [0.0, 10.0])
    self.assertAlmostEqual(anns[0].model_score, 0.85, places=2)
    self.assertEqual(anns[0].label, 'crow')
    self.assertEqual(anns[0].label_type, datatypes.LabelType.POSITIVE)
    self.assertEqual(anns[0].provenance, 'perch_v2')
    self.assertEqual(anns[1].offsets, [15.0, 20.0])
    self.assertAlmostEqual(anns[1].model_score, 0.70, places=2)

    # merge_adjacent=False and class_name=None scans all classes unmerged.
    ann_ids_all = score_store.add_annotations_from_score_threshold(
        db,
        threshold=0.5,
        provenance='unmerged',
        merge_adjacent=False,
    )
    # 3 crow windows + 1 owl window = 4 unmerged annotations.
    self.assertLen(ann_ids_all, 4)

  def test_base_interface_default_score_methods_raise_not_implemented(self):
    stub_db = _NoScoresDB()
    with self.assertRaises(NotImplementedError):
      stub_db.register_score_set('default', ['a'])
    with self.assertRaises(NotImplementedError):
      stub_db.list_score_sets()
    with self.assertRaises(NotImplementedError):
      stub_db.get_score_classes()
    with self.assertRaises(NotImplementedError):
      stub_db.remove_score_set('default')
    with self.assertRaises(NotImplementedError):
      stub_db.get_scored_recording_ids()
    with self.assertRaises(NotImplementedError):
      stub_db.insert_scores([], [], [], np.zeros((0, 1)))
    with self.assertRaises(NotImplementedError):
      stub_db.select_scores('a', n=1)
    with self.assertRaises(NotImplementedError):
      stub_db.get_scores()
    with self.assertRaises(NotImplementedError):
      stub_db.get_scores_batch([], [], [])
    with self.assertRaises(NotImplementedError):
      stub_db.sampling_effort()
    with self.assertRaises(NotImplementedError):
      stub_db.count_scored_windows()
    with self.assertRaises(NotImplementedError):
      score_store.add_annotations_from_score_threshold(
          stub_db, threshold=0.5, provenance='m'
      )


class ScoreBackendParityTest(parameterized.TestCase):
  """Verifies score behavior matches across SQLite and in-memory backends."""

  def setUp(self):
    super().setUp()
    self.tempdir = epath.Path(self.create_tempdir().full_path)

  def _make_pair(self, name: str = 'parity', embedding_dim: int = 8) -> tuple[
      sqlite_usearch_impl.SQLiteUSearchDB,
      in_mem_impl.InMemoryGraphSearchDB,
  ]:
    cfg = sqlite_usearch_impl.get_default_usearch_config(
        embedding_dim=embedding_dim
    )
    sqlite_db = sqlite_usearch_impl.SQLiteUSearchDB.create(
        (self.tempdir / name).as_posix(),
        usearch_cfg=cfg,
    )
    mem_db = in_mem_impl.InMemoryGraphSearchDB.create(
        embedding_dim=embedding_dim
    )
    return sqlite_db, mem_db

  def _populate_identical(
      self,
      dbs: tuple[interface.HopliteDBInterface, ...],
  ) -> dict[str, int]:
    """Populates all `dbs` with identical deployments, recordings, and scores."""
    ids_per_db = []
    for db in dbs:
      db.add_extra_table_column('deployments', 'habitat', str)
      db.add_extra_table_column('recordings', 'device_id', str)

      dep1 = db.insert_deployment(
          name='site_a',
          project='proj1',
          latitude=37.0,
          longitude=-122.0,
          habitat='forest',
      )
      dep2 = db.insert_deployment(
          name='site_b',
          project='proj2',
          latitude=38.0,
          longitude=-121.0,
          habitat='meadow',
      )
      dep3 = db.insert_deployment(
          name='site_empty',
          project='proj3',
          habitat='desert',
      )
      rec1 = db.insert_recording(
          filename='a1.wav',
          datetime=_utc(2025, 6, 1, 6, 0),
          deployment_id=dep1,
          device_id='dev1',
      )
      rec2 = db.insert_recording(
          filename='a2.wav',
          datetime=_utc(2025, 6, 2, 6, 0),
          deployment_id=dep1,
          device_id='dev1',
      )
      rec3 = db.insert_recording(
          filename='b1.wav',
          datetime=_utc(2025, 6, 8, 6, 0),
          deployment_id=dep2,
          device_id='dev2',
      )
      rec_orphan = db.insert_recording(
          filename='orphan.wav',
          datetime=_utc(2025, 6, 3, 6, 0),
          deployment_id=None,
          device_id='dev3',
      )
      db.commit()

      db.register_score_set('perch_v2', ['crow', 'owl', 'frog', 'flat'])
      db.insert_scores(
          recording_ids=[rec1, rec1, rec2, rec2],
          start_times=[0.0, 5.0, 0.0, 5.0],
          end_times=[5.0, 10.0, 5.0, 10.0],
          scores=np.array(
              [
                  [0.10, 0.80, 0.20, 0.50],
                  [0.90, 0.10, 0.30, 0.50],
                  [0.50, 0.60, 0.40, 0.50],
                  [0.70, 0.20, 0.50, 0.50],
              ],
              dtype=np.float32,
          ),
          score_set='perch_v2',
          deployment_id=dep1,
      )
      db.insert_scores(
          recording_ids=[rec3, rec3, rec_orphan],
          start_times=[0.0, 5.0, 0.0],
          end_times=[5.0, 10.0, 5.0],
          scores=np.array(
              [
                  [0.25, 0.95, 0.15, 0.50],
                  [0.85, 0.05, 0.90, 0.50],
                  [0.40, 0.40, 0.60, 0.50],
              ],
              dtype=np.float32,
          ),
          score_set='perch_v2',
      )
      db.register_score_set('custom_clf', ['owl', 'wren'], dtype=np.float32)
      db.insert_scores(
          recording_ids=[rec1, rec3],
          start_times=[0.0, 5.0],
          end_times=[5.0, 10.0],
          scores=np.array([[0.33, 0.77], [0.88, 0.12]], dtype=np.float32),
          score_set='custom_clf',
      )
      db.commit()
      ids_per_db.append({
          'dep1': dep1,
          'dep2': dep2,
          'dep3': dep3,
          'rec1': rec1,
          'rec2': rec2,
          'rec3': rec3,
          'rec_orphan': rec_orphan,
      })

    self.assertEqual(ids_per_db[0], ids_per_db[1])
    return ids_per_db[0]

  def test_parity_lifecycle_routing_and_get_scores(self):
    sqlite_db, mem_db = self._make_pair('lifecycle')
    ids = self._populate_identical((sqlite_db, mem_db))

    self.assertEqual(sqlite_db.list_score_sets(), mem_db.list_score_sets())
    self.assertEqual(
        sqlite_db.get_score_classes('perch_v2'),
        mem_db.get_score_classes('perch_v2'),
    )
    self.assertEqual(
        sqlite_db.get_score_classes('custom_clf'),
        mem_db.get_score_classes('custom_clf'),
    )
    self.assertEqual(
        sqlite_db.get_scored_recording_ids(score_set='perch_v2'),
        mem_db.get_scored_recording_ids(score_set='perch_v2'),
    )
    self.assertEqual(
        sqlite_db.get_scored_recording_ids(
            score_set='perch_v2', deployment_id=ids['dep1']
        ),
        mem_db.get_scored_recording_ids(
            score_set='perch_v2', deployment_id=ids['dep1']
        ),
    )
    self.assertEqual(
        sqlite_db.count_scored_windows(score_set='perch_v2'),
        mem_db.count_scored_windows(score_set='perch_v2'),
    )
    self.assertEqual(
        sqlite_db.count_scored_windows(
            deployment_id=ids['dep1'], score_set='perch_v2'
        ),
        mem_db.count_scored_windows(
            deployment_id=ids['dep1'], score_set='perch_v2'
        ),
    )

    # Full get_scores (including unassigned recording) and filtered subset.
    get_scores_queries: list[
        Callable[[interface.HopliteDBInterface], datatypes.ScoreBatch]
    ] = [
        lambda db: db.get_scores(score_set='perch_v2'),
        lambda db: db.get_scores(classes=['crow', 'frog']),  # Auto-routes.
        lambda db: db.get_scores(classes=['wren']),  # Auto-routes.
        lambda db: db.get_scores(
            score_set='perch_v2',
            deployments_filter=config_dict.create(eq=dict(habitat='forest')),
            recordings_filter=config_dict.create(eq=dict(device_id='dev1')),
            start_date=_utc(2025, 6, 2),
            end_date=_utc(2025, 6, 3),
        ),
        lambda db: db.get_scores(
            score_set='perch_v2',
            recordings_filter=config_dict.create(eq=dict(filename='none')),
        ),
    ]
    for query in get_scores_queries:
      sq_batch = query(sqlite_db)
      mm_batch = query(mem_db)
      self.assertEqual(sq_batch.class_labels, mm_batch.class_labels)
      self.assertEqual(sq_batch.scores.dtype, mm_batch.scores.dtype)
      pd.testing.assert_frame_equal(sq_batch.to_pandas(), mm_batch.to_pandas())

    # Ambiguous class raises ValueError on both backends.
    for db in (sqlite_db, mem_db):
      with self.assertRaisesRegex(ValueError, 'exists in multiple score sets'):
        db.select_scores('owl', n=1)
      with self.assertRaisesRegex(ValueError, 'Multiple score sets exist'):
        db.get_scores()

    # get_scores_batch exact, ±1e-7 tolerance, and missing KeyError.
    batch_queries: list[
        Callable[[interface.HopliteDBInterface], np.ndarray]
    ] = [
        lambda db: db.get_scores_batch(
            recording_ids=[ids['rec3'], ids['rec1'], ids['rec_orphan']],
            start_times=[5.0 + 1e-7, 5.0 - 1e-7, 0.0],
            end_times=[10.0, 10.0, 5.0],
            classes=['frog', 'crow'],
        ),
        lambda db: db.get_scores_batch(
            recording_ids=[ids['rec1'], ids['rec3']],
            start_times=[0.0, 5.0],
            end_times=[5.0, 10.0],
            score_set='custom_clf',
        ),
    ]
    for query in batch_queries:
      sq_mat = query(sqlite_db)
      mm_mat = query(mem_db)
      self.assertEqual(sq_mat.dtype, mm_mat.dtype)
      np.testing.assert_array_equal(sq_mat, mm_mat)

    for db in (sqlite_db, mem_db):
      with self.assertRaises(KeyError):
        db.get_scores_batch(
            [ids['rec1']], [99.0], [104.0], score_set='perch_v2'
        )

  def test_parity_select_scores_and_sampling_effort(self):
    sqlite_db, mem_db = self._make_pair('queries')
    self._populate_identical((sqlite_db, mem_db))

    explicit_bins = [
        (_utc(2025, 6, 1), 'early'),
        (_utc(2025, 6, 5), 'late'),
    ]
    select_queries: list[
        Callable[[interface.HopliteDBInterface], pd.DataFrame]
    ] = [
        lambda db: db.select_scores(class_name='crow', selection='top', n=3),
        lambda db: db.select_scores(
            class_name='crow',
            selection='top',
            n=2,
            min_score=0.2,
            max_score=0.88,
            deployments_filter=config_dict.create(eq=dict(project='proj1')),
        ),
        lambda db: db.select_scores(
            class_name='crow', selection='top', n=2, by_deployment=True
        ),
        lambda db: db.select_scores(
            class_name='owl',
            selection='top',
            n=1,
            by_deployment_fields=['habitat'],
            score_set='perch_v2',
        ),
        lambda db: db.select_scores(
            class_name='crow', selection='top', n=1, date_bins='day'
        ),
        lambda db: db.select_scores(
            class_name='crow', selection='top', n=1, date_bins='week'
        ),
        lambda db: db.select_scores(
            class_name='crow',
            selection='top',
            n=1,
            by_deployment=True,
            date_bins=explicit_bins,
        ),
        lambda db: db.select_scores(
            class_name='crow',
            selection='random',
            n=4,
            random_seed=42,
        ),
        lambda db: db.select_scores(
            class_name='crow',
            selection='random',
            n=2,
            by_deployment=True,
            random_seed=7,
        ),
        lambda db: db.select_scores(
            class_name='crow',
            selection='binned',
            n=2,
            bin_edges=[0.0, 0.5, 0.75, 1.0],
        ),
        lambda db: db.select_scores(
            class_name='crow',
            selection='binned',
            n=5,
            bin_edges=[0.5, 1.0],
        ),
        lambda db: db.select_scores(
            class_name='flat',
            selection='binned',
            n=2,
            bin_edges=[0.0, 0.5, 1.0],
        ),
        lambda db: db.select_scores(
            class_name='wren',
            selection='top',
            n=5,
        ),
    ]
    for query in select_queries:
      sq_df = query(sqlite_db)
      mm_df = query(mem_db)
      pd.testing.assert_frame_equal(sq_df, mm_df)

    effort_queries: list[
        Callable[[interface.HopliteDBInterface], pd.DataFrame]
    ] = [
        lambda db: db.sampling_effort(score_set='perch_v2'),
        lambda db: db.sampling_effort(by_deployment=True, score_set='perch_v2'),
        lambda db: db.sampling_effort(
            by_deployment_fields=['habitat'],
            date_bins=explicit_bins,
            score_set='perch_v2',
        ),
        lambda db: db.sampling_effort(
            by_deployment=True, date_bins='week', score_set='perch_v2'
        ),
        lambda db: db.sampling_effort(
            by_deployment=True, score_set='custom_clf'
        ),
    ]
    for query in effort_queries:
      sq_ef = query(sqlite_db)
      mm_ef = query(mem_db)
      pd.testing.assert_frame_equal(sq_ef, mm_ef)

  def test_parity_mutations_deletions_and_helpers(self):
    sqlite_db, mem_db = self._make_pair('mutations')
    ids = self._populate_identical((sqlite_db, mem_db))

    # Overwrite across two chunks (rec1 in dep1 chunk 0, rec3 in dep2 chunk 0)
    # and skip existing while adding a new recording.
    new_rec_ids = []
    for db in (sqlite_db, mem_db):
      r_new = db.insert_recording(
          filename='a3.wav',
          datetime=_utc(2025, 6, 4, 6, 0),
          deployment_id=ids['dep1'],
          device_id='dev1',
      )
      new_rec_ids.append(r_new)
      with self.assertRaisesRegex(ValueError, 'already have scores'):
        db.insert_scores(
            [ids['rec1'], r_new],
            [0.0, 0.0],
            [5.0, 5.0],
            np.ones((2, 4), dtype=np.float32),
            score_set='perch_v2',
            handle_existing_recordings='error',
        )
      db.insert_scores(
          [ids['rec1'], r_new],
          [0.0, 0.0],
          [5.0, 5.0],
          np.array(
              [[0.99, 0.99, 0.99, 0.99], [0.65, 0.35, 0.45, 0.50]],
              dtype=np.float32,
          ),
          score_set='perch_v2',
          handle_existing_recordings='skip',
      )
      db.insert_scores(
          [ids['rec1'], ids['rec3']],
          [0.0, 0.0],
          [5.0, 5.0],
          np.array(
              [[0.95, 0.05, 0.15, 0.50], [0.80, 0.20, 0.30, 0.50]],
              dtype=np.float32,
          ),
          score_set='perch_v2',
          handle_existing_recordings='overwrite',
      )
      db.commit()

    self.assertEqual(new_rec_ids[0], new_rec_ids[1])
    self.assertEqual(
        sqlite_db.count_scored_windows(score_set='perch_v2'),
        mem_db.count_scored_windows(score_set='perch_v2'),
    )
    pd.testing.assert_frame_equal(
        sqlite_db.get_scores(score_set='perch_v2').to_pandas(),
        mem_db.get_scores(score_set='perch_v2').to_pandas(),
    )

    # Metadata join helpers and threshold annotations match identically.
    sq_joined = score_store.add_recording_metadata(
        sqlite_db,
        score_store.add_deployment_metadata(
            sqlite_db, sqlite_db.get_scores(score_set='perch_v2').to_pandas()
        ),
    )
    mm_joined = score_store.add_recording_metadata(
        mem_db,
        score_store.add_deployment_metadata(
            mem_db, mem_db.get_scores(score_set='perch_v2').to_pandas()
        ),
    )
    pd.testing.assert_frame_equal(sq_joined, mm_joined)

    for db in (sqlite_db, mem_db):
      score_store.add_annotations_from_score_threshold(
          db,
          threshold=0.5,
          provenance='perch_v2',
          class_name='crow',
          score_set='perch_v2',
          merge_adjacent=True,
      )
    sq_anns = sorted(
        sqlite_db.get_all_annotations(),
        key=lambda a: (a.recording_id, a.offsets[0], a.label),
    )
    mm_anns = sorted(
        mem_db.get_all_annotations(),
        key=lambda a: (a.recording_id, a.offsets[0], a.label),
    )
    self.assertEqual(
        [
            (a.recording_id, a.offsets, a.label, a.label_type, a.provenance)
            for a in sq_anns
        ],
        [
            (a.recording_id, a.offsets, a.label, a.label_type, a.provenance)
            for a in mm_anns
        ],
    )
    np.testing.assert_allclose(
        [a.model_score for a in sq_anns],
        [a.model_score for a in mm_anns],
        atol=1e-4,
    )

    # Cascading deletes: remove_recording, remove_deployment, remove_score_set.
    for db in (sqlite_db, mem_db):
      db.remove_recording(ids['rec1'])
      db.commit()
    self.assertEqual(
        sqlite_db.get_scored_recording_ids(score_set='perch_v2'),
        mem_db.get_scored_recording_ids(score_set='perch_v2'),
    )
    pd.testing.assert_frame_equal(
        sqlite_db.get_scores(score_set='perch_v2').to_pandas(),
        mem_db.get_scores(score_set='perch_v2').to_pandas(),
    )

    for db in (sqlite_db, mem_db):
      db.remove_deployment(ids['dep1'])
      db.commit()
    self.assertEqual(
        sqlite_db.count_scored_windows(score_set='perch_v2'),
        mem_db.count_scored_windows(score_set='perch_v2'),
    )
    pd.testing.assert_frame_equal(
        sqlite_db.get_scores(score_set='perch_v2').to_pandas(),
        mem_db.get_scores(score_set='perch_v2').to_pandas(),
    )

    for db in (sqlite_db, mem_db):
      db.remove_score_set('custom_clf')
      db.commit()
    self.assertEqual(sqlite_db.list_score_sets(), mem_db.list_score_sets())

  def test_parity_unified_embeddings_and_scores(self):
    sqlite_db, mem_db = self._make_pair('unified', embedding_dim=8)
    emb = np.arange(8, dtype=np.float32)
    wids = []
    for db in (sqlite_db, mem_db):
      dep = db.insert_deployment(name='d', project='p')
      rec = db.insert_recording(filename='r.wav', deployment_id=dep)
      wid = db.insert_window(
          recording_id=rec, offsets=[0.0, 5.0], embedding=emb
      )
      wids.append(wid)
      db.insert_scores(
          [rec],
          [0.0],
          [5.0],
          np.array([[0.2, 0.8]]),
          score_set='perch',
          classes=['a', 'b'],
      )
      db.commit()

    self.assertEqual(sqlite_db.get_embedding_dim(), mem_db.get_embedding_dim())
    np.testing.assert_allclose(
        sqlite_db.get_embedding(wids[0]),
        mem_db.get_embedding(wids[1]),
        atol=1e-2,
    )
    pd.testing.assert_frame_equal(
        sqlite_db.select_scores('b', n=1),
        mem_db.select_scores('b', n=1),
    )


if __name__ == '__main__':
  absltest.main()
