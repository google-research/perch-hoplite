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

"""Tests for mass-embedding functionality."""

import hashlib
import importlib
import importlib.util
import io
import json
import os
import stat
from unittest import mock
import urllib.error

from ml_collections import config_dict
import numpy as np
from perch_hoplite.zoo import hf_hub
from perch_hoplite.zoo import model_configs
from perch_hoplite.zoo import zenodo_hub
from perch_hoplite.zoo import zoo_interface

from absl.testing import absltest
from absl.testing import parameterized

_HAS_TORCH = (
    importlib.util.find_spec('torch') is not None
    and importlib.util.find_spec('transformers') is not None
)


class ZooTest(parameterized.TestCase):

  def test_pooled_embeddings(self):
    outputs = zoo_interface.InferenceOutputs(
        embeddings=np.zeros([10, 2, 8]), batched=False
    )
    batched_outputs = zoo_interface.InferenceOutputs(
        embeddings=np.zeros([3, 10, 2, 8]), batched=True
    )

    # Check that no-op is no-op.
    non_pooled = outputs.pooled_embeddings('', '')
    self.assertSequenceEqual(non_pooled.shape, outputs.embeddings.shape)
    batched_non_pooled = batched_outputs.pooled_embeddings('', '')
    self.assertSequenceEqual(
        batched_non_pooled.shape, batched_outputs.embeddings.shape
    )

    for pooling_method in zoo_interface.POOLING_METHODS:
      if pooling_method == 'squeeze':
        # The 'squeeze' pooling method throws an exception if axis size is > 1.
        with self.assertRaises(ValueError):
          outputs.pooled_embeddings(pooling_method, '')
        continue
      elif pooling_method == 'flatten':
        # Concatenates over the target axis.
        time_pooled = outputs.pooled_embeddings(pooling_method, '')
        self.assertSequenceEqual(time_pooled.shape, [2, 80])
        continue

      time_pooled = outputs.pooled_embeddings(pooling_method, '')
      self.assertSequenceEqual(time_pooled.shape, [2, 8])
      batched_time_pooled = batched_outputs.pooled_embeddings(
          pooling_method, ''
      )
      self.assertSequenceEqual(batched_time_pooled.shape, [3, 2, 8])

      channel_pooled = outputs.pooled_embeddings('', pooling_method)
      self.assertSequenceEqual(channel_pooled.shape, [10, 8])
      batched_channel_pooled = batched_outputs.pooled_embeddings(
          '', pooling_method
      )
      self.assertSequenceEqual(batched_channel_pooled.shape, [3, 10, 8])

      both_pooled = outputs.pooled_embeddings(pooling_method, pooling_method)
      self.assertSequenceEqual(both_pooled.shape, [8])
      batched_both_pooled = batched_outputs.pooled_embeddings(
          pooling_method, pooling_method
      )
      self.assertSequenceEqual(batched_both_pooled.shape, [3, 8])

  def test_simple_model_configs(self):
    """Load check for configs without framework dependencies."""
    for model_config_name in [
        model_configs.ModelConfigName.PLACEHOLDER,
        model_configs.ModelConfigName.BEANS_BASELINE,
    ]:
      with self.subTest(model_config_name):
        preset_info = model_configs.get_preset_model_config(model_config_name)
        self.assertGreaterEqual(preset_info.embedding_dim, 0)

  def test_beans_baseline_model(self):
    """Load check for configs with framework dependencies."""
    model = model_configs.load_model_by_name(
        model_configs.ModelConfigName.BEANS_BASELINE
    )
    fake_audio = np.zeros([5 * 32000], dtype=np.float32)
    outputs = model.embed(fake_audio)
    self.assertSequenceEqual(outputs.embeddings.shape, [5, 1, 80])

  def test_logits_output_head_model_type(self):
    class_list = zoo_interface.namespace.ClassList('fake', ['alpha', 'beta'])
    # Valid defaults
    head = zoo_interface.LogitsOutputHead(
        model_path='/dev/null',
        logits_key='output_head',
        logits_model=None,
        class_list=class_list,
    )
    self.assertEqual(head.model_type, 'tf_saved_model')

    # Instantiating with invalid model type raises ValueError
    with self.assertRaisesRegex(ValueError, 'Unknown model type'):
      zoo_interface.LogitsOutputHead(
          model_path='/dev/null',
          logits_key='output_head',
          logits_model=None,
          class_list=class_list,
          model_type='unrecognized_type',
      )

    # Test from_config with invalid model_type
    config = config_dict.ConfigDict({
        'model_path': '/dev/null',
        'logits_key': 'output_head',
        'model_type': 'unrecognized_type',
    })
    with self.assertRaisesRegex(ValueError, 'Unknown model type'):
      zoo_interface.LogitsOutputHead.from_config(config)

    # Bypassing __post_init__ to test save_model validation
    head.model_type = 'unrecognized_type'
    with self.assertRaisesRegex(ValueError, 'Unknown model type'):
      head.save_model('/dev/null', '')

  @absltest.skipIf(not _HAS_TORCH, 'torch and transformers not installed')
  @mock.patch('transformers.ClapProcessor.from_pretrained')
  @mock.patch('transformers.ClapModel.from_pretrained')
  def test_clap_model(self, mock_model_load, mock_processor_load):
    mock_processor = mock.Mock()
    mock_model = mock.Mock()
    mock_processor_load.return_value = mock_processor
    mock_model_load.return_value = mock_model

    # Mock processor output
    mock_tensor = mock.Mock()
    mock_processor.return_value = {'input_features': mock_tensor}
    mock_tensor.to.return_value = mock_tensor
    # Mock model output: get_audio_features / get_text_features
    torch = importlib.import_module('torch')
    mock_model.get_audio_features.return_value = torch.full((2, 512), 3.0)
    mock_model.get_text_features.return_value = torch.full((2, 512), 3.0)

    config = config_dict.ConfigDict({
        'sample_rate': 48000,
        'model_path': 'placeholder_path',
    })
    model = model_configs.get_model_class('clap').from_config(config)
    fake_audio = np.zeros([2, 48000 * 5], dtype=np.float32)
    outputs = model.batch_embed(fake_audio)

    self.assertEqual(outputs.embeddings.shape[0], 2)
    self.assertEqual(outputs.embeddings.shape[1], 1)
    self.assertEqual(outputs.embeddings.shape[2], 1)
    self.assertEqual(outputs.embeddings.shape[3], 512)
    np.testing.assert_allclose(
        np.linalg.norm(outputs.embeddings, axis=-1), 1.0, atol=1e-5
    )

    text_embeds = model.embed_text(['prompt 1', 'prompt 2'])
    self.assertEqual(text_embeds.shape, (2, 512))
    np.testing.assert_allclose(
        np.linalg.norm(text_embeds, axis=-1), 1.0, atol=1e-5
    )

  @absltest.skipIf(not _HAS_TORCH, 'torch and transformers not installed')
  @mock.patch('transformers.CLIPProcessor.from_pretrained')
  @mock.patch('transformers.CLIPModel.from_pretrained')
  @mock.patch('librosa.feature.melspectrogram')
  def test_clip_model(self, mock_melspec, mock_model_load, mock_processor_load):
    mock_processor = mock.Mock()
    mock_model = mock.Mock()
    mock_processor_load.return_value = mock_processor
    mock_model_load.return_value = mock_model

    # Mock librosa melspectrogram
    mock_melspec.return_value = np.zeros([128, 500])

    # Mock processor output
    mock_tensor = mock.Mock()
    mock_processor.return_value = {'pixel_values': mock_tensor}
    mock_tensor.to.return_value = mock_tensor

    # Mock model output: get_image_features / get_text_features
    torch = importlib.import_module('torch')
    mock_model.get_image_features.return_value = torch.full((2, 512), 3.0)
    mock_model.get_text_features.return_value = torch.full((2, 512), 3.0)

    config = config_dict.ConfigDict({
        'sample_rate': 32000,
        'model_path': 'placeholder_path',
    })
    model = model_configs.get_model_class('clip').from_config(config)
    fake_audio = np.zeros([2, 32000 * 5], dtype=np.float32)
    outputs = model.batch_embed(fake_audio)

    self.assertEqual(outputs.embeddings.shape[0], 2)
    self.assertEqual(outputs.embeddings.shape[1], 1)
    self.assertEqual(outputs.embeddings.shape[2], 1)
    self.assertEqual(outputs.embeddings.shape[3], 512)
    np.testing.assert_allclose(
        np.linalg.norm(outputs.embeddings, axis=-1), 1.0, atol=1e-5
    )

    text_embeds = model.embed_text(['prompt 1', 'prompt 2'])
    self.assertEqual(text_embeds.shape, (2, 512))
    np.testing.assert_allclose(
        np.linalg.norm(text_embeds, axis=-1), 1.0, atol=1e-5
    )

  @mock.patch('huggingface_hub.hf_hub_download')
  def test_hf_hub_resolve_and_stage(self, mock_download):
    temp_dir = self.create_tempdir()
    local_cfg = temp_dir.create_file('config.json', content='{}').full_path

    self.assertEqual(
        hf_hub.stage_local_dir(temp_dir.full_path), temp_dir.full_path
    )
    self.assertEqual(hf_hub.stage_local_dir('org/repo'), 'org/repo')
    self.assertEqual(
        hf_hub.resolve_file(temp_dir.full_path, 'config.json'), local_cfg
    )
    mock_download.assert_not_called()

    with self.assertRaises(FileNotFoundError):
      hf_hub.stage_local_dir(temp_dir.full_path + '_missing')
    with self.assertRaises(FileNotFoundError):
      hf_hub.resolve_file(temp_dir.full_path, 'missing.json')

    mock_download.return_value = '/cached/config.json'
    self.assertEqual(
        hf_hub.resolve_file('org/repo', 'config.json'), '/cached/config.json'
    )
    mock_download.assert_called_once_with(
        repo_id='org/repo', filename='config.json'
    )

  def test_zenodo_hub_parse_record_id(self):
    self.assertEqual(zenodo_hub.parse_record_id('zenodo:24362980'), '24362980')
    self.assertEqual(
        zenodo_hub.parse_record_id('https://zenodo.org/records/24362980'),
        '24362980',
    )
    self.assertEqual(
        zenodo_hub.parse_record_id('https://zenodo.org/records/24362980/'),
        '24362980',
    )
    self.assertIsNone(zenodo_hub.parse_record_id('/tmp/local_models'))
    with self.assertRaises(ValueError):
      zenodo_hub.parse_record_id('zenodo:not_numeric')

  def test_zenodo_hub_default_cache_dir_uses_mkdtemp(self):
    env_without_override = {
        k: v for k, v in os.environ.items() if k != 'PERCH_ZENODO_CACHE_DIR'
    }
    self.enter_context(
        mock.patch.dict(os.environ, env_without_override, clear=True)
    )
    cache_dir = zenodo_hub.get_cache_dir()
    self.assertTrue(cache_dir.is_dir())
    self.assertEqual(stat.S_IMODE(os.stat(cache_dir.as_posix()).st_mode), 0o700)
    self.assertEqual(zenodo_hub.get_cache_dir(), cache_dir)
    self.assertEqual(
        zenodo_hub.get_cache_dir('24362980'), cache_dir / '24362980'
    )

  def test_zenodo_hub_pinned_birdnet_v3_digests(self):
    for filename in (
        'BirdNET+_V3.0_Global_12K_FP16.onnx',
        'BirdNET+_V3.0_Global_12K_Labels.csv',
    ):
      digest = zenodo_hub.KNOWN_SHA256.get(
          (zenodo_hub.BIRDNET_V3_RECORD_ID, filename)
      )
      self.assertIsNotNone(digest)
      self.assertRegex(digest, r'^[0-9a-f]{64}$')

  def test_zenodo_hub_download_and_resolve(self):
    cache_dir = self.create_tempdir().full_path
    local_dir = self.create_tempdir()
    local_file = local_dir.create_file(
        'weights.onnx', content='local'
    ).full_path
    payload = b'downloaded-onnx-bytes'
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    recorded_calls: list[tuple[str, float]] = []

    def fake_urlopen(url: str, timeout: float):
      recorded_calls.append((url, timeout))
      return io.BytesIO(payload)

    self.enter_context(
        mock.patch.dict(os.environ, {'PERCH_ZENODO_CACHE_DIR': cache_dir})
    )
    self.enter_context(
        mock.patch.dict(
            zenodo_hub.KNOWN_SHA256,
            {
                (
                    '24362980',
                    'BirdNET+_V3.0_Global_12K_FP16.onnx',
                ): payload_sha256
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

    # Local absolute and relative directories resolve without network download.
    self.assertEqual(
        zenodo_hub.resolve_file(local_dir.full_path, 'weights.onnx'),
        local_file,
    )
    rel_dir = os.path.relpath(local_dir.full_path)
    self.assertEqual(
        os.path.abspath(zenodo_hub.resolve_file(rel_dir, 'weights.onnx')),
        os.path.abspath(local_file),
    )
    mock_urlopen.assert_not_called()

    # Zenodo specifier streams into cache dir with timeout and SHA-256 check.
    first_path = zenodo_hub.resolve_file(
        'zenodo:24362980', 'BirdNET+_V3.0_Global_12K_FP16.onnx'
    )
    self.assertTrue(os.path.isfile(first_path))
    self.assertEqual(
        first_path,
        os.path.join(
            cache_dir, '24362980', 'BirdNET+_V3.0_Global_12K_FP16.onnx'
        ),
    )
    expected_url = (
        'https://zenodo.org/records/24362980/files/'
        'BirdNET%2B_V3.0_Global_12K_FP16.onnx?download=1'
    )
    self.assertEqual(
        recorded_calls, [(expected_url, zenodo_hub.DEFAULT_TIMEOUT_S)]
    )

    # Subsequent calls (including empty path with default_record_id) hit cache.
    second_path = zenodo_hub.resolve_file(
        '', 'BirdNET+_V3.0_Global_12K_FP16.onnx', default_record_id='24362980'
    )
    self.assertEqual(second_path, first_path)
    self.assertEqual(mock_urlopen.call_count, 1)

    with self.assertRaises(ValueError):
      zenodo_hub.resolve_file('', 'missing.onnx')

  def test_zenodo_hub_sha256_mismatch_rejects_download_and_cached_file(self):
    cache_dir = self.create_tempdir().full_path
    self.enter_context(
        mock.patch.object(
            zenodo_hub.urllib.request,
            'urlopen',
            side_effect=lambda url, timeout: io.BytesIO(b'tampered-bytes'),
            autospec=True,
        )
    )

    # Pinned digest for BirdNET+ V3.0 rejects mismatched download and cleans up.
    with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
      zenodo_hub.download(
          zenodo_hub.BIRDNET_V3_RECORD_ID,
          'BirdNET+_V3.0_Global_12K_FP16.onnx',
          local_dir=cache_dir,
      )
    self.assertEqual(os.listdir(cache_dir), [])

    # Corrupted pre-existing cached file is also rejected.
    corrupted_path = os.path.join(
        cache_dir, 'BirdNET+_V3.0_Global_12K_FP16.onnx'
    )
    with open(corrupted_path, 'wb') as f:
      f.write(b'corrupted')
    with self.assertRaisesRegex(ValueError, 'SHA-256 checksum mismatch'):
      zenodo_hub.download(
          zenodo_hub.BIRDNET_V3_RECORD_ID,
          'BirdNET+_V3.0_Global_12K_FP16.onnx',
          local_dir=cache_dir,
      )

  def test_zenodo_hub_download_cleans_up_partial_file_on_error(self):
    cache_dir = self.create_tempdir().full_path

    class _FailingStream:

      def __enter__(self):
        return self

      def __exit__(self, *args):
        return False

      def read(self, size: int = -1) -> bytes:
        del size
        raise RuntimeError('network error')

    mock_urlopen = self.enter_context(
        mock.patch.object(
            zenodo_hub.urllib.request,
            'urlopen',
            side_effect=lambda url, timeout: _FailingStream(),
            autospec=True,
        )
    )
    with self.assertRaisesRegex(RuntimeError, 'network error'):
      zenodo_hub.download('24362980', 'model.onnx', local_dir=cache_dir)
    self.assertEqual(os.listdir(cache_dir), [])

    def fail_404(url: str, timeout: float):
      del timeout
      raise urllib.error.HTTPError(url, 404, 'Not Found', {}, None)

    mock_urlopen.side_effect = fail_404
    with self.assertRaises(FileNotFoundError):
      zenodo_hub.download('24362980', 'missing.onnx', local_dir=cache_dir)
    self.assertEqual(os.listdir(cache_dir), [])

  def test_birdcode_preset_config(self):
    preset_info = model_configs.get_preset_model_config(
        model_configs.ModelConfigName.BIRDCODE
    )
    self.assertEqual(preset_info.preset_name, 'birdcode')
    self.assertEqual(preset_info.model_key, 'birdcode')
    self.assertEqual(preset_info.embedding_dim, 1024)
    self.assertEqual(preset_info.model_config.sample_rate, 32000)
    self.assertEqual(preset_info.model_config.window_size_s, 5.0)
    self.assertEqual(preset_info.model_config.hop_size_s, 5.0)

  def test_birdnet_v3_preset_config(self):
    preset_info = model_configs.get_preset_model_config(
        model_configs.ModelConfigName.BIRDNET_V3_0
    )
    self.assertEqual(preset_info.preset_name, 'birdnet_V3.0')
    self.assertEqual(preset_info.model_key, 'birdnet_v3_onnx')
    self.assertEqual(preset_info.embedding_dim, 1280)
    self.assertEqual(preset_info.model_config.sample_rate, 32000)
    self.assertEqual(preset_info.model_config.window_size_s, 3.0)
    self.assertEqual(preset_info.model_config.hop_size_s, 3.0)
    self.assertIsNone(preset_info.model_config.target_peak)
    self.assertEqual(preset_info.model_config.input_name, 'input')
    self.assertDictEqual(
        dict(preset_info.model_config.output_map),
        {'embedding': 'embeddings', 'logits': 'predictions'},
    )

    v2_preset_info = model_configs.get_preset_model_config(
        model_configs.ModelConfigName.BIRDNET_V2_4
    )
    self.assertEqual(v2_preset_info.model_key, 'birdnet')
    self.assertEqual(v2_preset_info.model_config.sample_rate, 48000)

  @absltest.skipIf(not _HAS_TORCH, 'torch and transformers not installed')
  def test_birdcode_model(self):
    torch = importlib.import_module('torch')
    transformers = importlib.import_module('transformers')

    temp_dir = self.create_tempdir()
    ckpt_dir = temp_dir.mkdir('checkpoint')

    labels = [
        'Apteryx owenii',
        'Nestor notabilis',
        'Prosthemadera novaeseelandiae',
    ]
    depths = [1, 1, 1, 1]
    hidden_sizes = [8, 16, 32, 64]
    embed_dim = hidden_sizes[-1]
    num_prototypes = 6
    temp_dir.create_file(
        'config.json',
        content=json.dumps({
            'labels': labels,
            'sample_rate': 32000,
            'target_duration': 5.0,
            'encoder': {
                'type': 'audioprotopnet_frame',
                'num_prototypes': num_prototypes,
                'depths': depths,
                'hidden_sizes': hidden_sizes,
            },
        }),
    )

    backbone_cfg = transformers.ConvNextConfig(
        num_channels=1, depths=depths, hidden_sizes=hidden_sizes
    )
    backbone = transformers.ConvNextModel(backbone_cfg)
    state_dict = {
        f'encoder.backbone.{k}': v for k, v in backbone.state_dict().items()
    }
    state_dict['encoder.prototype_vectors'] = torch.zeros(
        num_prototypes, embed_dim, 1, 1
    )
    state_dict['classifier.weight'] = torch.ones(
        len(labels), num_prototypes // len(labels)
    )
    state_dict['classifier.bias'] = torch.zeros(len(labels))
    torch.save(state_dict, ckpt_dir.create_file('best_model.pt').full_path)

    config = config_dict.ConfigDict({
        'sample_rate': 32000,
        'model_path': temp_dir.full_path,
        'window_size_s': 5.0,
        'hop_size_s': 5.0,
    })
    model = model_configs.get_model_class('birdcode').from_config(config)
    self.assertEqual(model.class_list, {})
    fake_batch = np.zeros([2, 32000 * 5], dtype=np.float32)
    outputs = model.batch_embed(fake_batch)
    self.assertSequenceEqual(outputs.embeddings.shape, [2, 1, 1, embed_dim])
    self.assertIsNone(outputs.logits)

    single_outputs = model.embed(np.zeros([32000 * 10], dtype=np.float32))
    self.assertSequenceEqual(single_outputs.embeddings.shape, [2, 1, embed_dim])

    config_with_logits = config_dict.ConfigDict({
        'sample_rate': 32000,
        'model_path': temp_dir.full_path,
        'window_size_s': 5.0,
        'hop_size_s': 5.0,
        'compute_logits': True,
    })
    logits_model = model_configs.get_model_class('birdcode').from_config(
        config_with_logits
    )
    logits_outputs = logits_model.batch_embed(fake_batch)
    self.assertSequenceEqual(
        logits_outputs.embeddings.shape, [2, 1, 1, embed_dim]
    )
    self.assertIn('birdcode', logits_outputs.logits)
    self.assertSequenceEqual(logits_outputs.logits['birdcode'].shape, [2, 1, 3])
    self.assertEqual(
        logits_model.class_list['birdcode'].namespace, 'gbif_backbone'
    )
    self.assertEqual(logits_model.class_list['birdcode'].classes, tuple(labels))

    config_l2_pool = config_dict.ConfigDict({
        'sample_rate': 32000,
        'model_path': temp_dir.full_path,
        'window_size_s': 5.0,
        'hop_size_s': 5.0,
        'embedding_pooling': 'l2_freq_max_time_mean',
    })
    l2_pool_model = model_configs.get_model_class('birdcode').from_config(
        config_l2_pool
    )
    l2_pool_outputs = l2_pool_model.batch_embed(fake_batch)
    self.assertSequenceEqual(
        l2_pool_outputs.embeddings.shape, [2, 1, 1, embed_dim]
    )

    with self.assertRaises(ValueError):
      model_configs.get_model_class('birdcode').from_config(
          config_dict.ConfigDict({
              'sample_rate': 32000,
              'model_path': temp_dir.full_path,
              'embedding_pooling': 'invalid',
          })
      )


if __name__ == '__main__':
  absltest.main()
