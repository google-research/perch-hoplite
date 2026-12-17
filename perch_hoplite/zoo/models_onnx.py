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

"""Implementations of inference interfaces for applying trained ONNX models."""

from __future__ import annotations

import csv
import dataclasses
import threading
from typing import Any

from absl import logging
from etils import epath
import kagglehub
from ml_collections import config_dict
import numpy as np
from perch_hoplite.taxonomy import namespace
from perch_hoplite.zoo import hf_hub
from perch_hoplite.zoo import zenodo_hub
from perch_hoplite.zoo import zoo_interface

BIRDNET_V3_SAMPLE_RATE = 32_000
BIRDNET_V3_WINDOW_SECONDS = 3.0
BIRDNET_V3_EMBEDDING_DIM = 1280
BIRDNET_V3_LOGITS_KEY = 'birdnet_v3_0'
BIRDNET_V3_TAXONOMY_NAMESPACE = 'birdnet_v3_0'
BIRDNET_V3_DEFAULT_MODEL_FILENAME = 'BirdNET+_V3.0_Global_12K_FP16.onnx'
BIRDNET_V3_DEFAULT_LABELS_FILENAME = 'BirdNET+_V3.0_Global_12K_Labels.csv'
_LOGIT_EPS = 1e-7

ONNX_LOAD_LOCK = threading.Lock()


def _require_onnxruntime():
  """Imports and returns the `onnxruntime` module."""
  try:
    import onnxruntime  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError as e:
    raise ImportError(
        '`onnxruntime` is required to run OnnxModel but is not installed. '
        'Install it via the extra: pip install "perch-hoplite[onnx]".'
    ) from e
  return onnxruntime


def has_onnxruntime() -> bool:
  """Returns True if `onnxruntime` can be imported."""
  try:
    _require_onnxruntime()
  except ImportError:
    return False
  return True


def _scores_to_logits(
    scores: np.ndarray, eps: float = _LOGIT_EPS
) -> np.ndarray:
  """Converts [0, 1] probability scores to float32 log-odds."""
  clean = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
  clipped = np.clip(clean, eps, 1.0 - eps)
  return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def _load_birdnet_v3_labels(
    labels_path: str, label_column: str = 'scientific_name'
) -> namespace.ClassList:
  """Loads a BirdNET+ V3.0 labels CSV file into a `ClassList`."""
  with open(labels_path, 'r', newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    if reader.fieldnames is None or label_column not in reader.fieldnames:
      raise ValueError(
          f'Column {label_column!r} not found in BirdNET+ V3.0 labels CSV'
          f' {labels_path!r} (columns: {reader.fieldnames}).'
      )
    classes = tuple(
        row[label_column].strip() for row in reader if row.get(label_column)
    )
  if not classes:
    raise ValueError(f'No labels found in BirdNET+ V3.0 CSV: {labels_path!r}')
  return namespace.ClassList(BIRDNET_V3_TAXONOMY_NAMESPACE, classes)


@dataclasses.dataclass
class TaxonomyModelOnnx(zoo_interface.EmbeddingModel):
  """Taxonomy model backed by an ONNX Runtime session over a local file.

  Attributes:
    window_size_s: Analysis window length in seconds.
    hop_size_s: Hop size for inference.
    target_peak: Peak normalization value.
    input_name: ONNX input tensor name.
    output_map: Maps the roles 'embedding'/'logits'/'frontend' to ONNX output
      tensor names. Missing roles are skipped.
    model_path: Local path to the `.onnx` file (resolved by the caller).
    class_list: Loaded class_lists for the model's output logits.
    logit_slope: Slope for linear logit transform.
    logit_intercept: Intercept for linear logit transform.
    inference_batch_size: Optional max number of frames per ONNX Runtime call.
    session: Optional pre-constructed ONNX Runtime session (e.g. for testing).
  """

  window_size_s: float = 5.0
  hop_size_s: float = 5.0
  target_peak: float | None = 0.25
  input_name: str = 'inputs'
  output_map: dict[str, str] = dataclasses.field(default_factory=dict)
  model_path: str = ''
  class_list: dict[str, namespace.ClassList] = dataclasses.field(
      default_factory=dict
  )
  logit_slope: float = 1.0
  logit_intercept: float = 0.0
  inference_batch_size: int | None = None
  session: Any = dataclasses.field(default=None, repr=False)

  def __post_init__(self):
    if self.inference_batch_size is not None and self.inference_batch_size <= 0:
      raise ValueError(
          'inference_batch_size must be positive, got'
          f' {self.inference_batch_size}.'
      )
    self._run_lock = threading.Lock()
    if self.session is not None:
      self._session = self.session
    else:
      if not self.model_path:
        raise ValueError('TaxonomyModelOnnx requires a local model_path.')
      ort = _require_onnxruntime()
      with ONNX_LOAD_LOCK:
        available = ort.get_available_providers()
        if 'CUDAExecutionProvider' in available:
          providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
          logging.info('PerchONNX: CUDA provider detected -- using GPU')
        else:
          providers = ['CPUExecutionProvider']
          logging.info('PerchONNX: No GPU found -- using CPU')
        opts = ort.SessionOptions()
        opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self._session = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=providers
        )
    self._available = {o.name for o in self._session.get_outputs()}

  @classmethod
  def from_config(cls, config: config_dict.ConfigDict) -> 'TaxonomyModelOnnx':
    # Tolerate extra keys shared across preset configs.
    known = {f.name for f in dataclasses.fields(cls)}
    # Handle peak_norm -> target_peak rename if it comes from old config
    cfg = dict(config)
    if 'peak_norm' in cfg and 'target_peak' not in cfg:
      cfg['target_peak'] = cfg.pop('peak_norm')
    return cls(**{k: v for k, v in cfg.items() if k in known})

  @property
  def class_lists(self) -> dict[str, namespace.ClassList]:
    return self.class_list

  def _prepare(self, audio_array: np.ndarray) -> np.ndarray:
    framed = self.frame_audio(audio_array, self.window_size_s, self.hop_size_s)
    normalized = self.normalize_audio(framed, self.target_peak)
    return np.ascontiguousarray(normalized, dtype=np.float32)

  def _logits_key(self) -> str:
    if len(self.class_list) == 1:
      return next(iter(self.class_list))
    return 'label'

  def _postprocess_embeddings(self, raw_embeddings: np.ndarray) -> np.ndarray:
    return raw_embeddings

  def _postprocess_logits(self, raw_logits: np.ndarray) -> np.ndarray:
    return raw_logits * self.logit_slope + self.logit_intercept

  def _invoke_session(
      self, names: list[str], batch: np.ndarray
  ) -> list[np.ndarray]:
    """Serializes `InferenceSession.run` calls across threads."""
    with self._run_lock:
      raw = self._session.run(names, {self.input_name: batch})
      # Copy outputs before releasing the lock so ONNX Runtime output buffers
      # are returned to the session arena before another thread enters `run`.
      copied = [np.array(val, copy=True) for val in raw]
      del raw
    return copied

  def _run_session(
      self, names: list[str], prepared_frames: np.ndarray
  ) -> dict[str, np.ndarray]:
    """Runs the ONNX session over `[N, samples]`, chunking if configured."""
    if not names:
      return {}
    batch_size = self.inference_batch_size
    if batch_size is None or prepared_frames.shape[0] <= batch_size:
      outputs = self._invoke_session(names, prepared_frames)
      return dict(zip(names, outputs, strict=True))
    chunks: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for start in range(0, prepared_frames.shape[0], batch_size):
      batch = prepared_frames[start : start + batch_size]
      outputs = self._invoke_session(names, batch)
      for name, val in zip(names, outputs, strict=True):
        chunks[name].append(val)
    return {name: np.concatenate(vals, axis=0) for name, vals in chunks.items()}

  def batch_embed(
      self, audio_batch: np.ndarray
  ) -> zoo_interface.InferenceOutputs:
    wanted = {
        role: name
        for role, name in self.output_map.items()
        if name in self._available
    }
    names = list(wanted.values())

    prepared_audio = self._prepare(audio_batch)
    batch_size, num_frames, window_samples = prepared_audio.shape
    flat_frames = prepared_audio.reshape(
        batch_size * num_frames, window_samples
    )
    results = self._run_session(names, flat_frames)

    emb = results.get(wanted.get('embedding', ''))
    logits = results.get(wanted.get('logits', ''))
    spec = results.get(wanted.get('frontend', ''))

    embeddings = None
    if emb is not None:
      emb = self._postprocess_embeddings(emb)
      embeddings = emb.reshape(batch_size, num_frames, 1, -1)

    logit_map = None
    if logits is not None:
      logits_val = self._postprocess_logits(logits).reshape(
          batch_size, num_frames, -1
      )
      logit_map = {self._logits_key(): logits_val}

    frontend = None
    if spec is not None:
      frontend = spec.reshape(batch_size, num_frames, *spec.shape[1:])

    return zoo_interface.InferenceOutputs(
        embeddings=embeddings,
        logits=logit_map,
        frontend=frontend,
        batched=True,
    )

  def embed(self, audio_array: np.ndarray) -> zoo_interface.InferenceOutputs:
    return zoo_interface.embed_from_batch_embed_fn(
        self.batch_embed, audio_array
    )


class PerchV2OnnxModel(TaxonomyModelOnnx):
  """Perch ONNX model that automatically downloads weights and labels."""

  @classmethod
  def resolve_config(cls, config: config_dict.ConfigDict) -> dict[str, Any]:
    # Download weights from HF Hub
    model_path = hf_hub.download('justinchuby/Perch-onnx', 'perch_v2.onnx')

    # Download labels from Kaggle Hub
    try:
      csv_path = kagglehub.model_download(
          'google/bird-vocalization-classifier/tensorFlow2/perch_v2/2',
          path='assets/labels.csv',
      )
      with open(csv_path, 'r') as f:
        class_list_obj = namespace.ClassList.from_csv(f)
      class_list_dict = {class_list_obj.namespace: class_list_obj}
    except Exception:  # pylint: disable=broad-except
      class_list_dict = {}

    # Create config dict with resolved values
    cfg = dict(config)
    cfg['model_path'] = model_path
    cfg['class_list'] = class_list_dict
    return cfg

  @classmethod
  def from_config(cls, config: config_dict.ConfigDict) -> 'PerchV2OnnxModel':
    resolved_cfg = cls.resolve_config(config)
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in resolved_cfg.items() if k in known})


@dataclasses.dataclass
class BirdNetV3OnnxModel(TaxonomyModelOnnx):
  """BirdNET+ V3.0 Global 12K ONNX model wrapper.

  Model repository: https://github.com/birdnet-team/birdnet-V3.0-dev
  Model release (v3.0.1): https://zenodo.org/records/24362980

  Processes raw 32 kHz float32 waveforms (variable duration, defaulting to 3.0s
  windows) without peak normalization, producing 1280-dimensional embeddings and
  11,725-class log-odds converted from BirdNET+ V3.0's [0, 1] multi-head
  predictions via `logit(clip(scores, 1e-7, 1 - 1e-7))`.

  Attributes:
    window_size_s: Analysis window length in seconds (default 3.0).
    hop_size_s: Hop size in seconds for framing audio (default 3.0).
    target_peak: Peak normalization value. Defaults to `None` because BirdNET+
      V3.0 expects unnormalized waveforms in [-1, 1].
    input_name: ONNX input tensor name (default `'input'`).
    output_map: Maps `'embedding'`/`'logits'` roles to ONNX output names.
    inference_batch_size: Maximum frames per ONNX Runtime call (default 16).
    labels_path: Optional explicit path to the labels CSV file.
    model_filename: ONNX filename within `model_path` directory or Zenodo
      release.
    labels_filename: Labels CSV filename within `model_path` directory or Zenodo
      release.
    label_column: Column of the labels CSV used to construct `class_list`.
  """

  window_size_s: float = BIRDNET_V3_WINDOW_SECONDS
  hop_size_s: float = BIRDNET_V3_WINDOW_SECONDS
  target_peak: float | None = None
  input_name: str = 'input'
  output_map: dict[str, str] = dataclasses.field(
      default_factory=lambda: {
          'embedding': 'embeddings',
          'logits': 'predictions',
      }
  )
  inference_batch_size: int | None = 16
  labels_path: str = ''
  model_filename: str = BIRDNET_V3_DEFAULT_MODEL_FILENAME
  labels_filename: str = BIRDNET_V3_DEFAULT_LABELS_FILENAME
  label_column: str = 'scientific_name'

  def __post_init__(self):
    if self.sample_rate != BIRDNET_V3_SAMPLE_RATE:
      raise ValueError(
          f'BirdNET+ V3.0 expects sample_rate={BIRDNET_V3_SAMPLE_RATE}, got'
          f' {self.sample_rate}.'
      )
    super().__post_init__()
    if self.class_list and 'logits' in self.output_map:
      logits_name = self.output_map['logits']
      logits_output = next(
          (o for o in self._session.get_outputs() if o.name == logits_name),
          None,
      )
      if logits_output is not None and logits_output.shape:
        num_outputs = logits_output.shape[-1]
        if isinstance(num_outputs, int):
          for cl in self.class_list.values():
            if len(cl.classes) != num_outputs:
              raise ValueError(
                  f'Labels count ({len(cl.classes)}) does not match ONNX model'
                  f' output dimension ({num_outputs}).'
              )

  def _logits_key(self) -> str:
    if len(self.class_list) == 1:
      return next(iter(self.class_list))
    return BIRDNET_V3_LOGITS_KEY

  def _postprocess_embeddings(self, raw_embeddings: np.ndarray) -> np.ndarray:
    return np.nan_to_num(raw_embeddings, nan=0.0).astype(np.float32)

  def _postprocess_logits(self, raw_logits: np.ndarray) -> np.ndarray:
    return super()._postprocess_logits(_scores_to_logits(raw_logits))

  @classmethod
  def resolve_config(cls, config: config_dict.ConfigDict) -> dict[str, Any]:
    """Resolves model and label paths from local, remote storage, or Zenodo."""
    cfg = dict(config)
    if 'peak_norm' in cfg and 'target_peak' not in cfg:
      cfg['target_peak'] = cfg.pop('peak_norm')
    cfg.setdefault('sample_rate', BIRDNET_V3_SAMPLE_RATE)

    model_path = cfg.get('model_path') or ''
    labels_path = cfg.get('labels_path') or ''
    model_filename = cfg.get(
        'model_filename', BIRDNET_V3_DEFAULT_MODEL_FILENAME
    )
    labels_filename = cfg.get(
        'labels_filename', BIRDNET_V3_DEFAULT_LABELS_FILENAME
    )
    label_column = cfg.get('label_column', 'scientific_name')
    existing_class_list = cfg.get('class_list')

    resolved_labels_path: str | None = None
    if model_path.endswith('.onnx'):
      resolved_model_path = zenodo_hub.resolve_local_file(model_path)
      if labels_path:
        resolved_labels_path = zenodo_hub.resolve_local_file(labels_path)
      elif not existing_class_list:
        sibling = epath.Path(model_path).expanduser().parent / labels_filename
        if sibling.is_file():
          resolved_labels_path = zenodo_hub.resolve_local_file(sibling)
        else:
          logging.warning(
              'BirdNET+ V3.0 labels file not found alongside %s; class_list'
              ' will be empty.',
              model_path,
          )
    else:
      resolved_model_path = zenodo_hub.resolve_file(
          model_path,
          model_filename,
          default_record_id=zenodo_hub.BIRDNET_V3_RECORD_ID,
      )
      if labels_path:
        resolved_labels_path = zenodo_hub.resolve_local_file(labels_path)
      elif not existing_class_list:
        resolved_labels_path = zenodo_hub.resolve_file(
            model_path,
            labels_filename,
            default_record_id=zenodo_hub.BIRDNET_V3_RECORD_ID,
        )

    cfg['model_path'] = resolved_model_path
    if resolved_labels_path is not None:
      cfg['labels_path'] = resolved_labels_path
      cfg['class_list'] = {
          BIRDNET_V3_LOGITS_KEY: _load_birdnet_v3_labels(
              resolved_labels_path, label_column=label_column
          )
      }
    return cfg

  @classmethod
  def from_config(cls, config: config_dict.ConfigDict) -> 'BirdNetV3OnnxModel':
    resolved_cfg = cls.resolve_config(config)
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in resolved_cfg.items() if k in known})
