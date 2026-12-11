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

"""Convenience functions for predefined model configs."""

import dataclasses
import enum
import importlib
from typing import Callable

from ml_collections import config_dict
from perch_hoplite.zoo import kaggle_hub
from perch_hoplite.zoo import zoo_interface


class ModelConfigName(enum.Enum):
  """Names of known preset configs."""

  BIRDNET_V2_1 = 'birdnet_V2.1'
  BIRDNET_V2_2 = 'birdnet_V2.2'
  BIRDNET_V2_3 = 'birdnet_V2.3'
  BIRDNET_V2_4 = 'birdnet_V2.4'
  BIRDNET_V3_0 = 'birdnet_V3.0'
  PERCH_V2 = 'perch_v2'
  PERCH_V2_GPU = 'perch_v2_gpu'
  PERCH_V2_CPU = 'perch_v2_cpu'
  PERCH_8 = 'perch_8'
  SURFPERCH = 'surfperch'
  VGGISH = 'vggish'
  YAMNET = 'yamnet'
  HUMPBACK = 'humpback'
  MULTISPECIES_WHALE = 'multispecies_whale'
  BEANS_BASELINE = 'beans_baseline'
  AVES = 'aves'
  BIRDAVES = 'birdaves'
  PLACEHOLDER = 'placeholder'
  PERCH_V2_ONNX = 'perch_v2_onnx'
  BIRDCODE = 'birdcode'
  CLAP = 'clap'
  CLIP = 'clip'


@dataclasses.dataclass
class PresetInfo:
  """Metadata for loading a specific model.

  Attributes:
    preset_name: The name of the preset.
    model_config: The model config.
    model_key: The short name for the model class.
    embedding_dim: The embedding dimension of the model.
    resolve_fn: Optional callback to resolve dynamic config values at load time.
  """

  preset_name: str
  model_config: config_dict.ConfigDict
  model_key: str
  embedding_dim: int
  resolve_fn: Callable[[config_dict.ConfigDict], None] | None = None

  def get_model_class(self) -> type[zoo_interface.EmbeddingModel]:
    """Convenience method to get the model class for this preset."""
    return get_model_class(self.model_key)

  def load_model(self) -> zoo_interface.EmbeddingModel:
    """Loads the embedding model."""
    cfg = config_dict.ConfigDict(self.model_config)  # pyrefly: ignore[bad-argument-type]
    if self.resolve_fn is not None:
      self.resolve_fn(cfg)
    return get_model_class(self.model_key).from_config(cfg)


def has_gpu_tf() -> bool:
  """Returns True if the system has a GPU and TensorFlow installed."""
  try:
    import tensorflow as tf  # pylint: disable=g-import-not-at-top
  except ImportError:
    return False
  return bool(tf.test.gpu_device_name())


def _get_obj(module, attr_name):
  """Get a thing from a module by name."""
  if hasattr(module, attr_name):
    return getattr(module, attr_name)
  else:
    raise ValueError(f'Module {module} does not have attribute {attr_name}')


def get_model_class(model_key: str) -> type[zoo_interface.EmbeddingModel]:
  """Import and return the model class."""
  if model_key in (
      'taxonomy_model_tf',
      'perch_8',
      'perch_v2',
      'perch_v2_cpu',
      'surfperch',
  ):
    module = importlib.import_module('perch_hoplite.zoo.taxonomy_model_tf')
    return _get_obj(module, 'TaxonomyModelTF')
  elif model_key == 'google_whale':
    module = importlib.import_module('perch_hoplite.zoo.models_tf')
    return _get_obj(module, 'GoogleWhaleModel')
  elif model_key == 'placeholder_model':
    module = importlib.import_module('perch_hoplite.zoo.placeholder_model')
    return _get_obj(module, 'PlaceholderModel')
  elif model_key == 'birdnet':
    module = importlib.import_module('perch_hoplite.zoo.models_tf')
    return _get_obj(module, 'BirdNet')
  elif model_key == 'tfhub_model':
    module = importlib.import_module('perch_hoplite.zoo.models_tf')
    return _get_obj(module, 'TFHubModel')
  elif model_key == 'aves':
    module = importlib.import_module('perch_hoplite.zoo.aves_model')
    return _get_obj(module, 'AVES')
  elif model_key == 'handcrafted_features_model':
    module = importlib.import_module(
        'perch_hoplite.zoo.handcrafted_features_model'
    )
    return _get_obj(module, 'HandcraftedFeaturesModel')
  elif model_key == 'perch_v2_onnx':
    module = importlib.import_module('perch_hoplite.zoo.models_onnx')
    return _get_obj(module, 'PerchV2OnnxModel')
  elif model_key == 'birdnet_v3_onnx':
    module = importlib.import_module('perch_hoplite.zoo.models_onnx')
    return _get_obj(module, 'BirdNetV3OnnxModel')
  elif model_key == 'birdcode':
    module = importlib.import_module('perch_hoplite.zoo.birdcode')
    return _get_obj(module, 'BirdCODEModel')
  elif model_key == 'clap':
    module = importlib.import_module('perch_hoplite.zoo.hf_models')
    return _get_obj(module, 'CLAPModel')
  elif model_key == 'clip':
    module = importlib.import_module('perch_hoplite.zoo.hf_models')
    return _get_obj(module, 'CLIPModel')
  else:
    raise ValueError(f'Unknown model key: {model_key}')


def load_model_by_name(
    model_config_name: str | ModelConfigName,
) -> zoo_interface.EmbeddingModel:
  """Loads the embedding model by model name."""
  model_config_name = ModelConfigName(model_config_name)
  preset_info = get_preset_model_config(model_config_name)
  return preset_info.load_model()


def perch_config(
    model_path: str,
    tfhub_version: int | None = None,
) -> config_dict.ConfigDict:
  """Returns a config for a Perch model."""
  model_config = config_dict.ConfigDict()
  model_config.model_path = model_path
  model_config.tfhub_version = tfhub_version
  model_config.window_size_s = 5.0
  model_config.hop_size_s = 5.0
  model_config.sample_rate = 32000
  return model_config


def get_preset_model_config(preset_name: str | ModelConfigName) -> PresetInfo:
  """Get a config_dict for a known model."""
  model_config = config_dict.ConfigDict()
  preset_name = ModelConfigName(preset_name)
  resolve_fn = None

  if preset_name == ModelConfigName.PERCH_8:
    model_key = 'taxonomy_model_tf'
    embedding_dim = 1280
    model_config.window_size_s = 5.0
    model_config.hop_size_s = 5.0
    model_config.sample_rate = 32000
    model_config.tfhub_path = (
        'google/bird-vocalization-classifier/'
        'tensorFlow2/bird-vocalization-classifier'
    )
    model_config.tfhub_version = 8
    model_config.model_path = ''
  elif preset_name == ModelConfigName.PERCH_V2:
    # Check for GPU support, and load the appropriate model.
    if has_gpu_tf():
      return get_preset_model_config(ModelConfigName.PERCH_V2_GPU)
    else:
      return get_preset_model_config(ModelConfigName.PERCH_V2_CPU)
  elif preset_name == ModelConfigName.PERCH_V2_GPU:
    model_key = 'taxonomy_model_tf'
    embedding_dim = 1536
    model_config.window_size_s = 5.0
    model_config.hop_size_s = 5.0
    model_config.sample_rate = 32000
    model_config.logit_slope = 0.97
    model_config.logit_intercept = -10.0
    taxonomy_model_tf = importlib.import_module(
        'perch_hoplite.zoo.taxonomy_model_tf')
    model_config.tfhub_path = kaggle_hub.PERCH_V2_SLUG
    model_config.tfhub_version = 2
    model_config.model_path = ''
  elif preset_name == ModelConfigName.PERCH_V2_CPU:
    model_key = 'taxonomy_model_tf'
    embedding_dim = 1536
    model_config.window_size_s = 5.0
    model_config.hop_size_s = 5.0
    model_config.sample_rate = 32000
    model_config.logit_slope = 0.97
    model_config.logit_intercept = -10.0
    taxonomy_model_tf = importlib.import_module(
        'perch_hoplite.zoo.taxonomy_model_tf')
    model_config.tfhub_path = kaggle_hub.PERCH_V2_CPU_SLUG
    model_config.tfhub_version = 1
    model_config.model_path = ''
  elif preset_name == ModelConfigName.HUMPBACK:
    model_key = 'google_whale'
    embedding_dim = 2048
    model_config.window_size_s = 3.9124
    model_config.sample_rate = 10000
    model_config.model_url = 'google/humpback-whale/tensorFlow2/humpback-whale'
    model_config.peak_norm = 0.02
  elif preset_name == ModelConfigName.MULTISPECIES_WHALE:
    model_key = 'google_whale'
    embedding_dim = 1280
    model_config.window_size_s = 5.0  # Is this correct?
    model_config.sample_rate = 24000
    model_config.model_url = 'google/multispecies-whale/tensorFlow2/default'
    model_config.peak_norm = -1.0
  elif preset_name == ModelConfigName.SURFPERCH:
    model_key = 'taxonomy_model_tf'
    embedding_dim = 1280
    model_config.window_size_s = 5.0
    model_config.hop_size_s = 5.0
    model_config.sample_rate = 32000
    taxonomy_model_tf = importlib.import_module(
        'perch_hoplite.zoo.taxonomy_model_tf')
    model_config.tfhub_version = 1
    model_config.tfhub_path = kaggle_hub.SURFPERCH_SLUG
    model_config.model_path = ''
  elif preset_name == ModelConfigName.BIRDNET_V3_0:
    model_key = 'birdnet_v3_onnx'
    embedding_dim = 1280
    model_config.sample_rate = 32000
    model_config.window_size_s = 3.0
    model_config.hop_size_s = 3.0
    model_config.target_peak = None
    model_config.input_name = 'input'
    model_config.output_map = {
        'embedding': 'embeddings',
        'logits': 'predictions',
    }
    model_config.model_path = 'zenodo:24362980'
  elif preset_name.value.startswith('birdnet'):
    model_key = 'birdnet'
    birdnet_version = preset_name.value.split('_')[-1]
    if birdnet_version not in ('V2.1', 'V2.2', 'V2.3', 'V2.4'):
      raise ValueError(f'Birdnet version not supported: {birdnet_version}')
    elif birdnet_version in ('V2.4'):
      model_config.class_list_name = 'birdnet_v2_4'
    else:
      # Note: The v2_1 class list is appropriate for Birdnet 2.1, 2.2, and 2.3.
      model_config.class_list_name = 'birdnet_v2_1'

    base_path = 'gs://chirp-public-bucket/models/birdnet'

    if birdnet_version == 'V2.1':
      embedding_dim = 420
      model_path = 'V2.1/BirdNET_GLOBAL_2K_V2.1_Model_FP16.tflite'
    elif birdnet_version == 'V2.2':
      embedding_dim = 320
      model_path = 'V2.2/BirdNET_GLOBAL_3K_V2.2_Model_FP16.tflite'
    elif birdnet_version == 'V2.3':
      embedding_dim = 1024
      model_path = 'V2.3/BirdNET_GLOBAL_3K_V2.3_Model_FP16.tflite'
    elif birdnet_version == 'V2.4':
      embedding_dim = 1024
      model_path = 'V2.4/BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite'
      model_config.class_list_name = 'birdnet_v2_4'
    else:
      # TODO(tomdenton): Support V2.4.
      raise ValueError(f'Birdnet version not supported: {birdnet_version}')
    model_config.window_size_s = 3.0
    model_config.hop_size_s = 3.0
    model_config.sample_rate = 48000
    model_config.model_path = f'{base_path}/{model_path}'
    model_config.num_tflite_threads = 4

  elif preset_name == ModelConfigName.YAMNET:
    model_key = 'tfhub_model'
    embedding_dim = 1024
    model_config.sample_rate = 16000
    model_config.model_url = kaggle_hub.YAMNET_SLUG
    model_config.embedding_index = 1
    model_config.logits_index = 0
  elif preset_name == ModelConfigName.VGGISH:
    model_key = 'tfhub_model'
    embedding_dim = 128
    model_config.sample_rate = 16000
    model_config.model_url = kaggle_hub.VGGISH_SLUG
    model_config.embedding_index = -1
    model_config.logits_index = -1
  elif preset_name == ModelConfigName.AVES:
    model_key = 'aves'
    embedding_dim = 768
    model_config.sample_rate = 16000
    module = importlib.import_module('perch_hoplite.zoo.aves_model')
    cache_fn = _get_obj(module, 'cache_onnx_model')
    model_config.model_path = cache_fn(
       'https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.onnx'
    )
  elif preset_name == ModelConfigName.BIRDAVES:
    model_key = 'aves'
    embedding_dim = 768
    model_config.sample_rate = 16000
    module = importlib.import_module('perch_hoplite.zoo.aves_model')
    cache_fn = _get_obj(module, 'cache_onnx_model')
    model_config.model_path = cache_fn(
        'https://storage.googleapis.com/esp-public-files/birdaves/birdaves-biox-large.onnx'
    )
  elif preset_name == ModelConfigName.PERCH_V2_ONNX:
    model_key = 'perch_v2_onnx'
    embedding_dim = 1536
    model_config.sample_rate = 32000
    model_config.window_size_s = 5.0
    model_config.peak_norm = 0.25
    model_config.logit_slope = 0.97
    model_config.logit_intercept = -10.0
    model_config.output_map = {
        'embedding': 'embedding',
        'logits': 'label',
        'frontend': 'spectrogram',
    }
    # No resolve_fn needed, PerchOnnxModel handles downloads.
  elif preset_name == ModelConfigName.PLACEHOLDER:
    model_key = 'placeholder'
    embedding_dim = 128
    model_config.sample_rate = 16000
  elif preset_name == ModelConfigName.BEANS_BASELINE:
    model_key = 'handcrafted_features_model'
    module = importlib.import_module(
        'perch_hoplite.zoo.handcrafted_features_model'
    )
    model_class = _get_obj(module, 'HandcraftedFeaturesModel')
    model_config = model_class.beans_baseline_config()
    embedding_dim = 80
  elif preset_name == ModelConfigName.BIRDCODE:
    model_key = 'birdcode'
    embedding_dim = 1024
    model_config.sample_rate = 32000
    model_config.window_size_s = 5.0
    model_config.hop_size_s = 5.0
    model_config.device = 'gpu'
    model_config.embedding_pooling = 'mean'
    model_config.model_path = 'EarthSpeciesProject/sed-birdcode'
  elif preset_name == ModelConfigName.CLAP:
    model_key = 'clap'
    embedding_dim = 512
    model_config.sample_rate = 48000
    model_config.model_path = 'laion/clap-htsat-unfused'
  elif preset_name == ModelConfigName.CLIP:
    model_key = 'clip'
    embedding_dim = 512
    model_config.sample_rate = 32000
    model_config.model_path = 'openai/clip-vit-base-patch32'
  else:
    raise ValueError('Unsupported model preset: %s' % preset_name)
  return PresetInfo(
      preset_name=preset_name.value,
      model_config=model_config,
      model_key=model_key,
      embedding_dim=embedding_dim,
      resolve_fn=resolve_fn,
  )
