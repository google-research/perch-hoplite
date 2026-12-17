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

"""Tests for ONNX zoo model wrappers."""

from __future__ import annotations

from concurrent import futures
import dataclasses
import hashlib
import importlib
import importlib.util
import io
import os
import threading
import time
from typing import Any
from unittest import mock

from ml_collections import config_dict
import numpy as np
from perch_hoplite.taxonomy import namespace
from perch_hoplite.zoo import model_configs
from perch_hoplite.zoo import models_onnx
from perch_hoplite.zoo import zenodo_hub

from absl.testing import absltest
from absl.testing import parameterized

_HAS_ONNXRUNTIME = models_onnx.has_onnxruntime()
_HAS_ONNX = importlib.util.find_spec('onnx') is not None

_SAMPLE_LABELS_CSV = (
    '\n'.join([
        'ix,birdnet_id,scientific_name,common_name,taxon_group,inat_id,ebird_code',
        (
            '0,BN00001,Abeillia abeillei,Emerald-chinned'
            ' Hummingbird,Aves,6028,emchum1'
        ),
        (
            '1,BN00002,Abroscopus albogularis,Rufous-faced'
            ' Warbler,Aves,116786,rufwar1'
        ),
        '2,BN90106,Siren,Siren,Anthropogenic,,',
    ])
    + '\n'
)


@dataclasses.dataclass
class _FakeNodeArg:
  name: str
  shape: list[Any]


class _FakeOnnxSession:
  """In-memory fake ONNX Runtime session for deterministic unit tests."""

  def __init__(
      self,
      num_classes: int = 3,
      embed_dim: int = 4,
      scores_fn: Any = None,
      embeddings_fn: Any = None,
  ):
    self._num_classes = num_classes
    self._embed_dim = embed_dim
    self._scores_fn = scores_fn
    self._embeddings_fn = embeddings_fn
    self.recorded_batches: list[np.ndarray] = []

  def get_outputs(self) -> list[_FakeNodeArg]:
    return [
        _FakeNodeArg('predictions', ['batch_size', self._num_classes]),
        _FakeNodeArg('embeddings', ['batch_size', self._embed_dim]),
    ]

  def run(
      self, output_names: list[str], input_feed: dict[str, np.ndarray]
  ) -> list[np.ndarray]:
    x = input_feed['input']
    self.recorded_batches.append(x.copy())
    batch = x.shape[0]
    if self._scores_fn is not None:
      scores = self._scores_fn(x)
    else:
      scores = np.full((batch, self._num_classes), 0.5, dtype=np.float32)
    if self._embeddings_fn is not None:
      embs = self._embeddings_fn(x)
    else:
      embs = np.repeat(
          x.mean(axis=-1, keepdims=True), self._embed_dim, axis=-1
      ).astype(np.float32)
    outputs = {'predictions': scores, 'embeddings': embs}
    return [outputs[name] for name in output_names]


def _write_tiny_birdnet_v3_onnx(path: str) -> None:
  """Writes a minimal valid ONNX graph matching BirdNET+ V3.0 I/O contract."""
  onnx = importlib.import_module('onnx')
  helper = onnx.helper
  tensor_proto = onnx.TensorProto

  # input: [batch_size, samples] -> mean over samples -> [batch_size, 1]
  axes = helper.make_tensor('axes', tensor_proto.INT64, [1], [1])
  w_emb = helper.make_tensor(
      'w_emb', tensor_proto.FLOAT, [1, 4], [1.0, 2.0, -1.0, 0.5]
  )
  w_pred = helper.make_tensor(
      'w_pred', tensor_proto.FLOAT, [1, 3], [0.0, 1.0, -1.0]
  )

  reduce_mean = helper.make_node(
      'ReduceMean',
      inputs=['input', 'axes'],
      outputs=['mean_val'],
      keepdims=1,
  )
  matmul_emb = helper.make_node(
      'MatMul', inputs=['mean_val', 'w_emb'], outputs=['embeddings']
  )
  matmul_pred = helper.make_node(
      'MatMul', inputs=['mean_val', 'w_pred'], outputs=['raw_logits']
  )
  sigmoid_pred = helper.make_node(
      'Sigmoid', inputs=['raw_logits'], outputs=['predictions']
  )

  graph = helper.make_graph(
      nodes=[reduce_mean, matmul_emb, matmul_pred, sigmoid_pred],
      name='tiny_birdnet_v3',
      inputs=[
          helper.make_tensor_value_info(
              'input', tensor_proto.FLOAT, ['batch_size', 'samples']
          )
      ],
      outputs=[
          helper.make_tensor_value_info(
              'predictions', tensor_proto.FLOAT, ['batch_size', 3]
          ),
          helper.make_tensor_value_info(
              'embeddings', tensor_proto.FLOAT, ['batch_size', 4]
          ),
      ],
      initializer=[axes, w_emb, w_pred],
  )
  model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
  onnx.checker.check_model(model)
  onnx.save(model, path)


class ModelsOnnxTest(parameterized.TestCase):

  def test_birdnet_v3_embed_and_batch_embed_converts_scores_to_logits(self):
    def scores_fn(x: np.ndarray) -> np.ndarray:
      return np.tile(
          np.array([[0.0, 0.5, 1.0, np.nan]], dtype=np.float32),
          (x.shape[0], 1),
      )

    def embeddings_fn(x: np.ndarray) -> np.ndarray:
      out = np.ones((x.shape[0], 4), dtype=np.float32)
      out[:, 0] = np.nan
      out[:, 1] = x.mean(axis=-1)
      return out

    fake_session = _FakeOnnxSession(
        num_classes=4,
        embed_dim=4,
        scores_fn=scores_fn,
        embeddings_fn=embeddings_fn,
    )
    class_list = {
        'birdnet_v3_0': namespace.ClassList(
            'birdnet_v3_0', ('sp_a', 'sp_b', 'sp_c', 'sp_d')
        )
    }
    model = models_onnx.BirdNetV3OnnxModel(
        sample_rate=32000,
        class_list=class_list,
        session=fake_session,
    )

    # Non-unit audio to verify peak normalization is NOT applied by default.
    audio_6s = np.full(6 * 32000, 0.4, dtype=np.float32)
    single_out = model.embed(audio_6s)
    self.assertFalse(single_out.batched)
    self.assertIsNotNone(single_out.embeddings)
    self.assertIsNotNone(single_out.logits)
    assert single_out.embeddings is not None
    assert single_out.logits is not None
    self.assertSequenceEqual(single_out.embeddings.shape, (2, 1, 4))
    self.assertIn('birdnet_v3_0', single_out.logits)
    self.assertSequenceEqual(single_out.logits['birdnet_v3_0'].shape, (2, 4))
    self.assertEqual(single_out.logits['birdnet_v3_0'].dtype, np.float32)
    self.assertEqual(single_out.embeddings.dtype, np.float32)

    # NaN embeddings become 0.0, and input mean 0.4 is preserved unnormalized.
    np.testing.assert_allclose(single_out.embeddings[:, 0, 0], 0.0)
    np.testing.assert_allclose(single_out.embeddings[:, 0, 1], 0.4, atol=1e-6)

    expected_low = np.log(1e-7 / (1.0 - 1e-7))
    expected_high = np.log((1.0 - 1e-7) / 1e-7)
    np.testing.assert_allclose(
        single_out.logits['birdnet_v3_0'][0],
        [expected_low, 0.0, expected_high, expected_low],
        rtol=1e-5,
    )

    audio_batch = np.full((2, 6 * 32000), 0.25, dtype=np.float64)
    batch_out = model.batch_embed(audio_batch)
    self.assertTrue(batch_out.batched)
    self.assertIsNotNone(batch_out.embeddings)
    self.assertIsNotNone(batch_out.logits)
    assert batch_out.embeddings is not None
    assert batch_out.logits is not None
    self.assertSequenceEqual(batch_out.embeddings.shape, (2, 2, 1, 4))
    self.assertSequenceEqual(batch_out.logits['birdnet_v3_0'].shape, (2, 2, 4))
    self.assertEqual(fake_session.recorded_batches[-1].dtype, np.float32)

  def test_birdnet_v3_chunks_inference_batches(self):
    fake_session = _FakeOnnxSession(num_classes=3, embed_dim=4)
    model = models_onnx.BirdNetV3OnnxModel(
        sample_rate=32000,
        inference_batch_size=2,
        session=fake_session,
    )

    # 5 frames of 3s = 15s -> chunked into batch sizes [2, 2, 1].
    frames = [np.full(3 * 32000, float(i), dtype=np.float32) for i in range(5)]
    audio = np.concatenate(frames)
    outputs = model.embed(audio)

    self.assertEqual(
        [b.shape[0] for b in fake_session.recorded_batches], [2, 2, 1]
    )
    self.assertIsNotNone(outputs.embeddings)
    assert outputs.embeddings is not None
    self.assertSequenceEqual(outputs.embeddings.shape, (5, 1, 4))
    np.testing.assert_allclose(
        outputs.embeddings[:, 0, 0], [0.0, 1.0, 2.0, 3.0, 4.0], atol=1e-6
    )

  def test_birdnet_v3_applies_logit_slope_and_intercept(self):
    def scores_fn(x: np.ndarray) -> np.ndarray:
      return np.tile(np.array([[0.5, 0.75]], dtype=np.float32), (x.shape[0], 1))

    fake_session = _FakeOnnxSession(
        num_classes=2, embed_dim=4, scores_fn=scores_fn
    )
    model = models_onnx.BirdNetV3OnnxModel(
        sample_rate=32000,
        logit_slope=0.5,
        logit_intercept=2.0,
        session=fake_session,
    )
    outputs = model.embed(np.zeros(3 * 32000, dtype=np.float32))
    self.assertIsNotNone(outputs.logits)
    assert outputs.logits is not None
    expected = (
        np.array([0.0, np.log(0.75 / 0.25)], dtype=np.float32) * 0.5 + 2.0
    )
    np.testing.assert_allclose(
        outputs.logits['birdnet_v3_0'][0], expected, rtol=1e-5
    )

  def test_birdnet_v3_resolves_local_directory_and_labels(self):
    temp_dir = self.create_tempdir()
    model_file = temp_dir.create_file(
        models_onnx.BIRDNET_V3_DEFAULT_MODEL_FILENAME, content=''
    ).full_path
    labels_file = temp_dir.create_file(
        models_onnx.BIRDNET_V3_DEFAULT_LABELS_FILENAME,
        content=_SAMPLE_LABELS_CSV,
    ).full_path

    cfg = config_dict.ConfigDict({'model_path': temp_dir.full_path})
    resolved = models_onnx.BirdNetV3OnnxModel.resolve_config(cfg)
    self.assertEqual(resolved['model_path'], model_file)
    self.assertEqual(resolved['labels_path'], labels_file)
    self.assertEqual(resolved['sample_rate'], 32000)
    self.assertIn('birdnet_v3_0', resolved['class_list'])
    cl = resolved['class_list']['birdnet_v3_0']
    self.assertEqual(cl.namespace, 'birdnet_v3_0')
    self.assertEqual(
        cl.classes,
        ('Abeillia abeillei', 'Abroscopus albogularis', 'Siren'),
    )

    cfg_ids = config_dict.ConfigDict({
        'model_path': temp_dir.full_path,
        'label_column': 'birdnet_id',
    })
    resolved_ids = models_onnx.BirdNetV3OnnxModel.resolve_config(cfg_ids)
    self.assertEqual(
        resolved_ids['class_list']['birdnet_v3_0'].classes,
        ('BN00001', 'BN00002', 'BN90106'),
    )

  def test_birdnet_v3_resolves_direct_onnx_file(self):
    temp_dir = self.create_tempdir()
    onnx_file = temp_dir.create_file(
        'custom_birdnet.onnx', content=''
    ).full_path

    # Without sibling labels CSV, class_list is omitted (defaults to empty).
    resolved_no_labels = models_onnx.BirdNetV3OnnxModel.resolve_config(
        config_dict.ConfigDict({'model_path': onnx_file})
    )
    self.assertEqual(resolved_no_labels['model_path'], onnx_file)
    self.assertNotIn('class_list', resolved_no_labels)

    # Explicit labels_path is loaded.
    explicit_labels = temp_dir.create_file(
        'my_labels.csv', content=_SAMPLE_LABELS_CSV
    ).full_path
    resolved_explicit = models_onnx.BirdNetV3OnnxModel.resolve_config(
        config_dict.ConfigDict(
            {'model_path': onnx_file, 'labels_path': explicit_labels}
        )
    )
    self.assertEqual(
        resolved_explicit['class_list']['birdnet_v3_0'].classes,
        ('Abeillia abeillei', 'Abroscopus albogularis', 'Siren'),
    )

    # Sibling default labels CSV is auto-discovered when labels_path is unset.
    temp_dir.create_file(
        models_onnx.BIRDNET_V3_DEFAULT_LABELS_FILENAME,
        content=_SAMPLE_LABELS_CSV,
    )
    resolved_sibling = models_onnx.BirdNetV3OnnxModel.resolve_config(
        config_dict.ConfigDict({'model_path': onnx_file})
    )
    self.assertLen(resolved_sibling['class_list']['birdnet_v3_0'].classes, 3)

  def test_birdnet_v3_downloads_from_zenodo_and_caches(self):
    cache_dir = self.create_tempdir().full_path
    model_bytes = b'onnx-bytes'
    labels_bytes = _SAMPLE_LABELS_CSV.encode('utf-8')
    downloaded_calls: list[tuple[str, float]] = []

    def fake_urlopen(url: str, timeout: float):
      downloaded_calls.append((url, timeout))
      return io.BytesIO(labels_bytes if 'Labels.csv' in url else model_bytes)

    self.enter_context(
        mock.patch.dict(os.environ, {'PERCH_ZENODO_CACHE_DIR': cache_dir})
    )
    self.enter_context(
        mock.patch.dict(
            zenodo_hub.KNOWN_SHA256,
            {
                (
                    zenodo_hub.BIRDNET_V3_RECORD_ID,
                    models_onnx.BIRDNET_V3_DEFAULT_MODEL_FILENAME,
                ): hashlib.sha256(model_bytes).hexdigest(),
                (
                    zenodo_hub.BIRDNET_V3_RECORD_ID,
                    models_onnx.BIRDNET_V3_DEFAULT_LABELS_FILENAME,
                ): hashlib.sha256(labels_bytes).hexdigest(),
            },
        )
    )
    mock_urlopen = self.enter_context(
        mock.patch.object(
            zenodo_hub.urllib.request,
            'urlopen',
            side_effect=fake_urlopen,
            autospec=True,
        )
    )

    cfg = config_dict.ConfigDict({'model_path': 'zenodo:24362980'})
    resolved_first = models_onnx.BirdNetV3OnnxModel.resolve_config(cfg)
    self.assertEqual(mock_urlopen.call_count, 2)
    self.assertTrue(os.path.isfile(resolved_first['model_path']))
    self.assertTrue(os.path.isfile(resolved_first['labels_path']))
    expected_model_url = (
        'https://zenodo.org/records/24362980/files/'
        'BirdNET%2B_V3.0_Global_12K_FP16.onnx?download=1'
    )
    expected_labels_url = (
        'https://zenodo.org/records/24362980/files/'
        'BirdNET%2B_V3.0_Global_12K_Labels.csv?download=1'
    )
    self.assertEqual(
        downloaded_calls,
        [
            (expected_model_url, zenodo_hub.DEFAULT_TIMEOUT_S),
            (expected_labels_url, zenodo_hub.DEFAULT_TIMEOUT_S),
        ],
    )

    # Empty model_path falls back to the same Zenodo record and hits cache.
    resolved_second = models_onnx.BirdNetV3OnnxModel.resolve_config(
        config_dict.ConfigDict({'model_path': ''})
    )
    self.assertEqual(mock_urlopen.call_count, 2)
    self.assertEqual(
        resolved_second['model_path'], resolved_first['model_path']
    )

  def test_birdnet_v3_validation_errors(self):
    fake_session = _FakeOnnxSession(num_classes=3, embed_dim=4)
    with self.assertRaisesRegex(ValueError, 'sample_rate=32000'):
      models_onnx.BirdNetV3OnnxModel(sample_rate=48000, session=fake_session)

    with self.assertRaisesRegex(ValueError, 'inference_batch_size'):
      models_onnx.BirdNetV3OnnxModel(
          sample_rate=32000, inference_batch_size=0, session=fake_session
      )

    wrong_class_list = {
        'birdnet_v3_0': namespace.ClassList('birdnet_v3_0', ('only_one',))
    }
    with self.assertRaisesRegex(ValueError, 'does not match ONNX model output'):
      models_onnx.BirdNetV3OnnxModel(
          sample_rate=32000,
          class_list=wrong_class_list,
          session=fake_session,
      )

    temp_dir = self.create_tempdir()
    temp_dir.create_file(
        models_onnx.BIRDNET_V3_DEFAULT_MODEL_FILENAME, content=''
    )
    temp_dir.create_file(
        models_onnx.BIRDNET_V3_DEFAULT_LABELS_FILENAME,
        content='ix,other_col\n0,foo\n',
    )
    with self.assertRaisesRegex(ValueError, 'scientific_name'):
      models_onnx.BirdNetV3OnnxModel.resolve_config(
          config_dict.ConfigDict({'model_path': temp_dir.full_path})
      )

    with self.assertRaises(FileNotFoundError):
      models_onnx.BirdNetV3OnnxModel.resolve_config(
          config_dict.ConfigDict(
              {'model_path': os.path.join(temp_dir.full_path, 'missing.onnx')}
          )
      )

  @absltest.skipIf(
      not (_HAS_ONNXRUNTIME and _HAS_ONNX),
      'onnxruntime and onnx not installed',
  )
  def test_birdnet_v3_end_to_end_real_onnxruntime(self):
    temp_dir = self.create_tempdir()
    onnx_path = os.path.join(
        temp_dir.full_path, models_onnx.BIRDNET_V3_DEFAULT_MODEL_FILENAME
    )
    _write_tiny_birdnet_v3_onnx(onnx_path)
    temp_dir.create_file(
        models_onnx.BIRDNET_V3_DEFAULT_LABELS_FILENAME,
        content=_SAMPLE_LABELS_CSV,
    )

    preset = model_configs.get_preset_model_config(
        model_configs.ModelConfigName.BIRDNET_V3_0
    )
    cfg = preset.model_config.copy_and_resolve_references()
    cfg.model_path = temp_dir.full_path
    model = preset.get_model_class().from_config(cfg)
    self.assertIsInstance(model, models_onnx.BirdNetV3OnnxModel)
    assert isinstance(model, models_onnx.BirdNetV3OnnxModel)
    self.assertEqual(
        model.class_lists['birdnet_v3_0'].classes,
        ('Abeillia abeillei', 'Abroscopus albogularis', 'Siren'),
    )

    # 6s audio = 2 frames of 3s with mean 0.5 and -0.5.
    audio = np.concatenate([
        np.full(3 * 32000, 0.5, dtype=np.float32),
        np.full(3 * 32000, -0.5, dtype=np.float32),
    ])
    outputs = model.embed(audio)
    self.assertFalse(outputs.batched)
    self.assertIsNotNone(outputs.embeddings)
    self.assertIsNotNone(outputs.logits)
    assert outputs.embeddings is not None
    assert outputs.logits is not None
    self.assertSequenceEqual(outputs.embeddings.shape, (2, 1, 4))
    self.assertSequenceEqual(outputs.logits['birdnet_v3_0'].shape, (2, 3))
    np.testing.assert_allclose(
        outputs.embeddings[0, 0], [0.5, 1.0, -0.5, 0.25], atol=1e-5
    )
    np.testing.assert_allclose(
        outputs.embeddings[1, 0], [-0.5, -1.0, 0.5, -0.25], atol=1e-5
    )
    # Predictions are sigmoid([0, mean, -mean]), so logit(predictions) recovers
    # [0, mean, -mean].
    np.testing.assert_allclose(
        outputs.logits['birdnet_v3_0'][0], [0.0, 0.5, -0.5], atol=1e-5
    )
    np.testing.assert_allclose(
        outputs.logits['birdnet_v3_0'][1], [0.0, -0.5, 0.5], atol=1e-5
    )

    # Batch inference on variable 5s windows (confirming dynamic sample dim).
    cfg_5s = cfg.copy_and_resolve_references()
    cfg_5s.window_size_s = 5.0
    cfg_5s.hop_size_s = 5.0
    model_5s = model_configs.get_model_class('birdnet_v3_onnx').from_config(
        cfg_5s
    )
    batch_audio = np.stack([
        np.full(5 * 32000, 0.25, dtype=np.float32),
        np.full(5 * 32000, -0.25, dtype=np.float32),
    ])
    batch_out = model_5s.batch_embed(batch_audio)
    self.assertTrue(batch_out.batched)
    self.assertIsNotNone(batch_out.embeddings)
    self.assertIsNotNone(batch_out.logits)
    assert batch_out.embeddings is not None
    assert batch_out.logits is not None
    self.assertSequenceEqual(batch_out.embeddings.shape, (2, 1, 1, 4))
    self.assertSequenceEqual(batch_out.logits['birdnet_v3_0'].shape, (2, 1, 3))
    np.testing.assert_allclose(
        batch_out.logits['birdnet_v3_0'][:, 0],
        [[0.0, 0.25, -0.25], [0.0, -0.25, 0.25]],
        atol=1e-5,
    )

  def test_concurrent_embed_serializes_session_run_and_isolates_outputs(self):
    num_workers = 8
    probe_lock = threading.Lock()
    active_calls = 0
    max_active_calls = 0
    shared_emb_buf = np.zeros((2, 4), dtype=np.float32)
    shared_scores_buf = np.zeros((2, 3), dtype=np.float32)

    class _NonReentrantReusingSession:

      def get_outputs(self) -> list[_FakeNodeArg]:
        return [
            _FakeNodeArg('predictions', ['batch_size', 3]),
            _FakeNodeArg('embeddings', ['batch_size', 4]),
        ]

      def run(
          self, output_names: list[str], input_feed: dict[str, np.ndarray]
      ) -> list[np.ndarray]:
        nonlocal active_calls, max_active_calls
        with probe_lock:
          active_calls += 1
          max_active_calls = max(max_active_calls, active_calls)
        try:
          x = input_feed['input']
          batch = x.shape[0]
          mean_val = x.mean(axis=-1, keepdims=True).astype(np.float32)
          # Sleep briefly to expose any overlap across threads.
          time.sleep(0.01)
          # Mutate shared buffers in place to catch missing copies under lock.
          shared_emb_buf[:batch, :] = mean_val
          shared_scores_buf[:batch, :] = np.clip(
              0.5 + 0.05 * mean_val, 0.1, 0.9
          )
          outputs = {
              'embeddings': shared_emb_buf[:batch],
              'predictions': shared_scores_buf[:batch],
          }
          return [outputs[name] for name in output_names]
        finally:
          with probe_lock:
            active_calls -= 1

    model = models_onnx.BirdNetV3OnnxModel(
        sample_rate=32000,
        inference_batch_size=2,
        session=_NonReentrantReusingSession(),
    )
    barrier = threading.Barrier(num_workers)

    def run_worker(worker_id: int) -> tuple[int, np.ndarray]:
      # 9s = 3 frames -> tests chunked [2, 1] execution under contention.
      val = float(worker_id + 1)
      audio = np.full(9 * 32000, val, dtype=np.float32)
      barrier.wait(timeout=10.0)
      out = model.embed(audio)
      self.assertIsNotNone(out.embeddings)
      assert out.embeddings is not None
      return worker_id, out.embeddings

    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
      results = list(executor.map(run_worker, range(num_workers)))

    self.assertEqual(max_active_calls, 1)
    for worker_id, embs in results:
      self.assertSequenceEqual(embs.shape, (3, 1, 4))
      np.testing.assert_allclose(embs, float(worker_id + 1), atol=1e-6)

  def test_session_run_exception_releases_lock(self):
    should_fail = True
    fake_session = _FakeOnnxSession(num_classes=3, embed_dim=4)
    original_run = fake_session.run

    def flaky_run(
        output_names: list[str], input_feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
      nonlocal should_fail
      if should_fail:
        should_fail = False
        raise RuntimeError('transient inference failure')
      return original_run(output_names, input_feed)

    fake_session.run = flaky_run
    model = models_onnx.BirdNetV3OnnxModel(
        sample_rate=32000, session=fake_session
    )
    audio = np.full(3 * 32000, 0.25, dtype=np.float32)
    with self.assertRaisesRegex(RuntimeError, 'transient inference failure'):
      model.embed(audio)

    outputs = model.embed(audio)
    self.assertIsNotNone(outputs.embeddings)
    assert outputs.embeddings is not None
    np.testing.assert_allclose(outputs.embeddings, 0.25, atol=1e-6)

  @absltest.skipIf(
      not (_HAS_ONNXRUNTIME and _HAS_ONNX),
      'onnxruntime and onnx not installed',
  )
  def test_birdnet_v3_concurrent_embed_real_onnxruntime(self):
    temp_dir = self.create_tempdir()
    onnx_path = os.path.join(
        temp_dir.full_path, models_onnx.BIRDNET_V3_DEFAULT_MODEL_FILENAME
    )
    _write_tiny_birdnet_v3_onnx(onnx_path)
    temp_dir.create_file(
        models_onnx.BIRDNET_V3_DEFAULT_LABELS_FILENAME,
        content=_SAMPLE_LABELS_CSV,
    )
    preset = model_configs.get_preset_model_config(
        model_configs.ModelConfigName.BIRDNET_V3_0
    )
    cfg = preset.model_config.copy_and_resolve_references()
    cfg.model_path = temp_dir.full_path
    model = preset.get_model_class().from_config(cfg)

    num_workers = 8
    barrier = threading.Barrier(num_workers)

    def run_worker(worker_id: int) -> tuple[float, np.ndarray, np.ndarray]:
      val = (worker_id + 1) * 0.125
      audio = np.full(6 * 32000, val, dtype=np.float32)
      barrier.wait(timeout=10.0)
      out = model.embed(audio)
      self.assertIsNotNone(out.embeddings)
      self.assertIsNotNone(out.logits)
      assert out.embeddings is not None
      assert out.logits is not None
      return val, out.embeddings, out.logits['birdnet_v3_0']

    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
      results = list(executor.map(run_worker, range(num_workers)))

    for val, embs, logits in results:
      np.testing.assert_allclose(
          embs[:, 0],
          np.tile([val, 2 * val, -val, 0.5 * val], (2, 1)),
          atol=1e-5,
      )
      np.testing.assert_allclose(
          logits, np.tile([0.0, val, -val], (2, 1)), atol=1e-5
      )


if __name__ == '__main__':
  absltest.main()
