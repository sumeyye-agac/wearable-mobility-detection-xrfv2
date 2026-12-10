"""Dataset adapters for synthetic and XRFV2 H5 sources."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import h5py
import numpy as np

Segment = dict[str, float | int]
_IMU_RECEIVER_NAMES = ("imu_gl", "imu_lh", "imu_rh", "imu_lp", "imu_rp")


class RawAdapter(ABC):
    """Abstract interface for raw sequence adapters."""

    @property
    @abstractmethod
    def modalities(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def split_ids(self, split: str) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def get_sample(
        self, sample_id: str, split: str
    ) -> tuple[dict[str, np.ndarray], list[Segment], dict[str, Any]]:
        raise NotImplementedError


class DummyAdapter(RawAdapter):
    """Synthetic adapter that requires no external dataset."""

    def __init__(
        self,
        seed: int = 42,
        num_train: int = 24,
        num_test: int = 8,
        num_val: int = 8,
        seq_len: int = 160,
        feat_dim: int = 6,
        num_classes: int = 5,
        modalities: list[str] | None = None,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._num_classes = num_classes
        self._seq_len = seq_len
        self._feat_dim = feat_dim
        self._modalities = modalities or ["imu_phone", "imu_watch", "imu_earbuds", "imu_glasses"]
        self._data: dict[str, dict[str, dict[str, Any]]] = {"train": {}, "val": {}, "test": {}}

        self._build_split("train", num_train)
        self._build_split("test", num_test)
        self._build_split("val", num_val)

    @property
    def modalities(self) -> list[str]:
        return list(self._modalities)

    def _build_split(self, split: str, count: int) -> None:
        for idx in range(count):
            sample_id = str(idx)
            subject_id = f"subject_{idx % 4}"
            segments = self._sample_segments()
            sample: dict[str, Any] = {
                "subject_id": subject_id,
                "segments": segments,
                "x": {},
            }
            for modality in self._modalities:
                x = self._rng.normal(0.0, 0.2, size=(self._seq_len, self._feat_dim)).astype(
                    np.float32
                )
                for seg in segments:
                    start = int(seg["start"])
                    end = int(seg["end"])
                    label = int(seg["label"])
                    x[start:end, :] += label * 0.3
                sample["x"][modality] = x
            self._data[split][sample_id] = sample

    def _sample_segments(self) -> list[Segment]:
        out: list[Segment] = []
        n_segments = int(self._rng.integers(1, 4))
        for _ in range(n_segments):
            start = int(self._rng.integers(0, self._seq_len - 20))
            duration = int(self._rng.integers(8, 30))
            end = min(self._seq_len, start + duration)
            label = int(self._rng.integers(1, self._num_classes))
            out.append({"start": float(start), "end": float(end), "label": label})
        out.sort(key=lambda x: float(x["start"]))
        return out

    def split_ids(self, split: str) -> list[str]:
        self._require_split(split)
        return list(self._data[split].keys())

    def get_sample(
        self, sample_id: str, split: str
    ) -> tuple[dict[str, np.ndarray], list[Segment], dict[str, Any]]:
        self._require_split(split)
        if sample_id not in self._data[split]:
            raise KeyError(f"Unknown sample_id={sample_id} for split={split}")

        sample = self._data[split][sample_id]
        x = {k: np.array(v, copy=True) for k, v in sample["x"].items()}
        segments = [dict(s) for s in sample["segments"]]
        meta = {"subject_id": sample["subject_id"]}
        return x, segments, meta

    def get_segments(
        self, sample_id: str, split: str, source_modality: str = "imu"
    ) -> list[Segment]:
        del source_modality
        _, segments, _ = self.get_sample(sample_id=sample_id, split=split)
        return segments

    @property
    def available_splits(self) -> list[str]:
        return ["train", "val", "test"]

    @staticmethod
    def _require_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be one of train/val/test, got: {split}")


class XRFV2H5Adapter(RawAdapter):
    """Loader for XRFV2 Kaggle/SDP-style H5 + JSON format."""

    REQUIRED_FILES = {
        "train": ["train_data.h5", "train_label.json"],
        "test": ["test_data.h5", "test_label.json"],
        "meta": ["info.json"],
    }

    def __init__(
        self,
        data_root: str | Path,
        participant_split: dict[str, Any] | None = None,
        load_base_modalities: list[str] | None = None,
    ) -> None:
        """Create the adapter.

        `participant_split`: when set, train/val/test are all carved out of
        `train_data.h5` by participant id (first field of `imu_file_names`,
        e.g. `3_1_7.h5_12` -> participant `3`). Keys: `val_participants`,
        `test_participants` (lists of ids); every other participant is train.
        This is needed because the public Kaggle release ships no separate
        test file, and its sliding windows overlap by 90%, so any
        sample-level split would leak.

        `load_base_modalities`: optional subset of base H5 datasets to read
        (e.g. `["imu", "airpods"]`) to skip the large Wi-Fi tensor.
        """
        self.data_root = Path(data_root)
        self._participant_split = dict(participant_split) if participant_split else None
        self._validate_required_files()

        info_path = self.data_root / "info.json"
        self.info = self._load_json(info_path)
        base = self._infer_modalities(self.info)
        if load_base_modalities:
            keep = [str(m) for m in load_base_modalities]
            unknown = sorted(set(keep) - set(base))
            if unknown:
                raise ValueError(f"load_base_modalities has unknown entries: {unknown}")
            base = [m for m in base if m in keep]
        self._base_modalities = base
        self._modalities = self._expand_modalities(self._base_modalities)

        if self._participant_split is None:
            self._labels_by_modality: dict[str, dict[str, dict[str, list[Segment]]]] = {
                "train": self._load_label_file(self.data_root / "train_label.json"),
                "test": self._load_label_file(self.data_root / "test_label.json"),
            }
            self._counts = {
                "train": self._sample_count(self.data_root / "train_data.h5"),
                "test": self._sample_count(self.data_root / "test_data.h5"),
            }
            self._split_index: dict[str, list[str]] = {
                split: [str(i) for i in range(count)] for split, count in self._counts.items()
            }
            self._split_file = {"train": "train", "test": "test"}
        else:
            raw_label = self._load_json(self.data_root / "train_label.json")
            train_labels = self._parse_label_payload(
                raw_label, self.data_root / "train_label.json"
            )
            self._labels_by_modality = {s: train_labels for s in ("train", "val", "test")}
            total = self._sample_count(self.data_root / "train_data.h5")
            participants = self._participants_from_file_names(raw_label, total)
            self._split_index = self._participant_split_index(
                participants, self._participant_split
            )
            self._counts = {s: len(ids) for s, ids in self._split_index.items()}
            self._split_file = {"train": "train", "val": "train", "test": "train"}
            self.sample_participant = participants

    @property
    def available_splits(self) -> list[str]:
        return list(self._split_index.keys())

    @property
    def modalities(self) -> list[str]:
        return list(self._modalities)

    def split_ids(self, split: str) -> list[str]:
        self._require_split(split)
        return list(self._split_index[split])

    @staticmethod
    def _participants_from_file_names(raw_label: Any, total: int) -> list[str]:
        if not isinstance(raw_label, dict):
            raise ValueError("participant_split needs a label JSON object with imu_file_names")
        names = raw_label.get("imu_file_names")
        if not isinstance(names, dict) or len(names) != total:
            raise ValueError(
                "participant_split needs `imu_file_names` with one entry per sample "
                f"(found {0 if not isinstance(names, dict) else len(names)}, expected {total})"
            )
        out: list[str] = []
        for idx in range(total):
            name = str(names[str(idx)])
            out.append(name.split("_", 1)[0])
        return out

    @staticmethod
    def _participant_split_index(
        participants: list[str], cfg: dict[str, Any]
    ) -> dict[str, list[str]]:
        val_p = {str(p) for p in cfg.get("val_participants", [])}
        test_p = {str(p) for p in cfg.get("test_participants", [])}
        if not test_p:
            raise ValueError("participant_split.test_participants must not be empty")
        overlap = val_p & test_p
        if overlap:
            raise ValueError(f"participants in both val and test: {sorted(overlap)}")
        present = set(participants)
        missing = sorted((val_p | test_p) - present)
        if missing:
            raise ValueError(f"participant ids not found in data: {missing}")
        index: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        for idx, pid in enumerate(participants):
            if pid in test_p:
                index["test"].append(str(idx))
            elif pid in val_p:
                index["val"].append(str(idx))
            else:
                index["train"].append(str(idx))
        if not index["train"]:
            raise ValueError("participant_split leaves no training participants")
        return index

    def get_sample(
        self, sample_id: str, split: str
    ) -> tuple[dict[str, np.ndarray], list[Segment], dict[str, Any]]:
        self._require_split(split)
        try:
            idx = int(sample_id)
        except ValueError as exc:
            raise ValueError(f"sample_id must be an integer-like string, got: {sample_id}") from exc

        if self._participant_split is None:
            if idx < 0 or idx >= self._counts[split]:
                raise IndexError(f"sample_id out of range for split {split}: {sample_id}")
        elif str(idx) not in self._split_members(split):
            raise IndexError(f"sample_id {sample_id} is not in participant split {split}")

        h5_path = self.data_root / f"{self._split_file[split]}_data.h5"
        x: dict[str, np.ndarray] = {}
        with h5py.File(h5_path, "r") as h5f:
            for modality in self._base_modalities:
                dataset = self._resolve_modality_dataset(h5f, modality)
                arr = np.asarray(dataset[idx], dtype=np.float32)
                if modality == "imu":
                    imu_t30 = self._normalize_imu_to_t30(arr)
                    x["imu"] = imu_t30
                    x.update(self._split_imu_receivers(imu_t30))
                elif modality == "airpods":
                    x["airpods"] = self._process_airpods(arr)
                else:
                    x[modality] = self._normalize_time_feature(arr)

        segments = self.get_segments(sample_id=str(idx), split=split, source_modality="imu")
        meta: dict[str, Any] = {"sample_id": str(idx), "source": split}
        if self._participant_split is not None:
            meta["subject_id"] = self.sample_participant[idx]
        return x, [dict(s) for s in segments], meta

    def get_segments(
        self, sample_id: str, split: str, source_modality: str = "imu"
    ) -> list[Segment]:
        self._require_split(split)
        by_modality = self._labels_by_modality[split]
        sid = str(sample_id)

        if source_modality == "merged_dedup":
            merged: list[Segment] = []
            for per_sample in by_modality.values():
                merged.extend(per_sample.get(sid, []))
            return self._dedup_segments(merged)

        if source_modality in by_modality:
            return [dict(seg) for seg in by_modality[source_modality].get(sid, [])]

        available = ", ".join(sorted(by_modality.keys()))
        raise ValueError(
            f"source_modality='{source_modality}' not found in label file. "
            f"Available source modalities: {available}. "
            "Use labels.source_modality='imu' or 'merged_dedup'."
        )

    def _split_members(self, split: str) -> set[str]:
        cache = getattr(self, "_split_member_cache", None)
        if cache is None:
            cache = {s: set(ids) for s, ids in self._split_index.items()}
            self._split_member_cache = cache
        return cache[split]

    def _validate_required_files(self) -> None:
        missing: list[str] = []
        for key, group in self.REQUIRED_FILES.items():
            if key == "test" and self._participant_split is not None:
                continue
            for name in group:
                if not (self.data_root / name).exists():
                    missing.append(name)
        if missing:
            joined = ", ".join(sorted(missing))
            raise FileNotFoundError(
                f"XRFV2 directory is missing required files: {joined}. "
                "Expected train_data.h5/train_label.json/test_data.h5/test_label.json/info.json"
            )

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {path}, got {type(raw)!r}")
        return raw

    def _infer_modalities(self, info: dict[str, Any]) -> list[str]:
        candidates = [
            info.get("modalities"),
            info.get("modality_list"),
            info.get("sensors"),
        ]
        for candidate in candidates:
            if isinstance(candidate, list) and all(isinstance(x, str) for x in candidate):
                return list(candidate)

        train_h5 = self.data_root / "train_data.h5"
        with h5py.File(train_h5, "r") as h5f:
            keys = self._collect_h5_paths(h5f)
        if not keys:
            raise ValueError("No datasets found in train_data.h5 to infer modalities")
        return keys

    def _sample_count(self, h5_path: Path) -> int:
        with h5py.File(h5_path, "r") as h5f:
            first = self._resolve_modality_dataset(h5f, self._base_modalities[0])
            return int(first.shape[0])

    @staticmethod
    def _expand_modalities(base_modalities: list[str]) -> list[str]:
        out: list[str] = []
        for modality in base_modalities:
            if modality not in out:
                out.append(modality)
            if modality == "imu":
                for receiver in _IMU_RECEIVER_NAMES:
                    if receiver not in out:
                        out.append(receiver)
        return out

    @staticmethod
    def _normalize_time_feature(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            return arr.reshape(-1, 1).astype(np.float32, copy=False)
        if arr.ndim == 2:
            if arr.shape[0] < arr.shape[1] and arr.shape[0] in {9, 30}:
                return arr.transpose(1, 0).astype(np.float32, copy=False)
            return arr.astype(np.float32, copy=False)
        if arr.ndim > 2:
            return arr.reshape(arr.shape[0], -1).astype(np.float32, copy=False)
        raise ValueError(f"Unsupported array ndim={arr.ndim}")

    @staticmethod
    def _normalize_imu_to_t30(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            if arr.shape[1] == 30:
                return arr.astype(np.float32, copy=False)
            if arr.shape[0] == 30:
                return arr.transpose(1, 0).astype(np.float32, copy=False)
            raise ValueError(f"Unsupported imu 2D shape {arr.shape}. Expected [T,30] or [30,T].")

        if arr.ndim == 3:
            if arr.shape[1:] == (5, 6):
                imu_t56 = arr
            elif arr.shape[0:2] == (5, 6):
                imu_t56 = np.transpose(arr, (2, 0, 1))
            elif arr.shape[0] == 5 and arr.shape[2] == 6:
                imu_t56 = np.transpose(arr, (1, 0, 2))
            elif arr.shape[1] == 6 and arr.shape[2] == 5:
                imu_t56 = np.transpose(arr, (0, 2, 1))
            elif arr.shape[0] == 6 and arr.shape[1] == 5:
                imu_t56 = np.transpose(arr, (2, 1, 0))
            elif arr.shape[0] == 6 and arr.shape[2] == 5:
                imu_t56 = np.transpose(arr, (1, 2, 0))
            else:
                raise ValueError(
                    f"Unsupported imu 3D shape {arr.shape}. "
                    "Expected permutations of [T,5,6], [5,6,T], [5,T,6], [T,6,5], [6,5,T], [6,T,5]."
                )
            return imu_t56.reshape(imu_t56.shape[0], 30).astype(np.float32, copy=False)

        raise ValueError(
            f"Unsupported imu shape {arr.shape}. Expected [T,30] or permutations of [T,5,6]."
        )

    @staticmethod
    def _split_imu_receivers(imu_t30: np.ndarray) -> dict[str, np.ndarray]:
        if imu_t30.ndim != 2 or imu_t30.shape[1] != 30:
            raise ValueError(f"Expected imu tensor [T,30], got {imu_t30.shape}")
        out: dict[str, np.ndarray] = {}
        for idx, key in enumerate(_IMU_RECEIVER_NAMES):
            out[key] = imu_t30[:, idx * 6 : (idx + 1) * 6]
        return out

    @staticmethod
    def _process_airpods(arr: np.ndarray) -> np.ndarray:
        feat = XRFV2H5Adapter._normalize_time_feature(arr)
        if feat.shape[1] >= 9:
            return feat[:, 3:9].astype(np.float32, copy=False)
        if feat.shape[1] == 6:
            return feat.astype(np.float32, copy=False)
        raise ValueError(
            f"Unsupported airpods shape {arr.shape} -> {feat.shape}. Expected feature dim >= 9 or equal to 6."
        )

    def _load_label_file(self, path: Path) -> dict[str, dict[str, list[Segment]]]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return self._parse_label_payload(raw, path)

    def _parse_label_payload(
        self, raw: Any, source_path: Path
    ) -> dict[str, dict[str, list[Segment]]]:
        # modality-specific schema:
        # {"imu": {"0": [[...]]}, "wifi": {"0": [[...]]}, "imu_file_names": {...}}
        if isinstance(raw, dict):
            modality_out: dict[str, dict[str, list[Segment]]] = {}

            # direct sample mapping schema: {"0": [[...]], "1": [[...]]}
            if raw and all(str(k).strip().lstrip("-").isdigit() for k in raw.keys()):
                modality_out["imu"] = {
                    str(sample_id): self._parse_segments(payload, source_path)
                    for sample_id, payload in raw.items()
                }
                return modality_out

            for top_key, value in raw.items():
                name = str(top_key)
                if name.endswith("_file_names"):
                    continue
                if not isinstance(value, dict):
                    continue
                if not value:
                    modality_out[name] = {}
                    continue

                # per-sample mapping under modality
                if all(str(k).strip().lstrip("-").isdigit() for k in value.keys()):
                    modality_out[name] = {}
                    for sample_id, payload in value.items():
                        modality_out[name][str(sample_id)] = self._parse_segments(
                            payload, source_path
                        )
                    continue

                # fallback: nested map with sample IDs deeper in the structure
                nested_samples: dict[str, list[Segment]] = {}
                for inner_key, inner_payload in value.items():
                    key = str(inner_key)
                    if key.strip().lstrip("-").isdigit():
                        nested_samples[key] = self._parse_segments(inner_payload, source_path)
                if nested_samples:
                    modality_out[name] = nested_samples

            if modality_out:
                return modality_out

            found_keys = ", ".join(sorted(str(k) for k in raw.keys()))
            raise ValueError(
                f"Unsupported label dict schema in {source_path}. Found keys: {found_keys}. "
                "Expected modality mapping such as {'imu': {'0': [[...]]}, 'wifi': {...}} "
                "or direct sample mapping {'0': [[...]], ...}."
            )

        if isinstance(raw, list):
            per_sample: dict[str, list[Segment]] = {}
            for idx, entry in enumerate(raw):
                per_sample[str(idx)] = self._parse_segments(entry, source_path)
            return {"imu": per_sample}

        raise ValueError(
            f"Unsupported label JSON structure in {source_path}. "
            f"Got type {type(raw)!r}; expected dict or list."
        )

    def _parse_segments(self, value: Any, source_path: Path) -> list[Segment]:
        if value is None:
            return []
        if isinstance(value, dict):
            if {"start", "end", "label"}.issubset(value.keys()):
                return [
                    {
                        "start": float(value["start"]),
                        "end": float(value["end"]),
                        "label": int(value["label"]),
                    }
                ]
            # nested dict that still contains segments by key
            merged: list[Segment] = []
            for inner in value.values():
                merged.extend(self._parse_segments(inner, source_path))
            return merged

        if isinstance(value, list):
            if len(value) in {3, 4} and all(
                isinstance(v, (int, float, np.integer, np.floating)) for v in value
            ):
                start, end = float(value[0]), float(value[1])
                label = int(value[2] if len(value) == 3 else value[3])
                return [{"start": start, "end": end, "label": label}]
            out: list[Segment] = []
            for item in value:
                out.extend(self._parse_segments(item, source_path))
            return out

        if isinstance(value, (tuple, np.ndarray)):
            arr = list(value)
            if len(arr) not in {3, 4}:
                raise ValueError(
                    f"Invalid label tuple length={len(arr)} in {source_path}; expected 3 or 4 values"
                )
            start, end = float(arr[0]), float(arr[1])
            label = int(arr[2] if len(arr) == 3 else arr[3])
            return [{"start": start, "end": end, "label": label}]

        if isinstance(value, (int, float, str)):
            raise ValueError(
                f"Unrecognized scalar label value {value!r} in {source_path}; expected segment list/tuple/dict"
            )

        raise ValueError(
            f"Unsupported label item type {type(value)!r} in {source_path}; expected dict/list/tuple"
        )

    @staticmethod
    def _dedup_segments(segments: list[Segment], ndigits: int = 6) -> list[Segment]:
        seen: set[tuple[float, float, int]] = set()
        out: list[Segment] = []
        for seg in segments:
            key = (
                round(float(seg["start"]), ndigits),
                round(float(seg["end"]), ndigits),
                int(seg["label"]),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                    "label": int(seg["label"]),
                }
            )
        return out

    @staticmethod
    def _collect_h5_paths(group: h5py.Group, prefix: str = "") -> list[str]:
        out: list[str] = []
        for key, obj in group.items():
            path = f"{prefix}/{key}" if prefix else key
            if isinstance(obj, h5py.Dataset):
                out.append(path)
            elif isinstance(obj, h5py.Group):
                out.extend(XRFV2H5Adapter._collect_h5_paths(obj, path))
        return out

    def _resolve_modality_dataset(self, h5f: h5py.File, modality: str) -> h5py.Dataset:
        if modality in h5f and isinstance(h5f[modality], h5py.Dataset):
            return h5f[modality]

        for path in self._collect_h5_paths(h5f):
            if path.endswith(f"/{modality}") or path == modality:
                obj = h5f[path]
                if isinstance(obj, h5py.Dataset):
                    return obj

        available = ", ".join(self._collect_h5_paths(h5f))
        raise KeyError(
            f"Modality '{modality}' not found in {h5f.filename}. Available datasets: {available}"
        )

    def _require_split(self, split: str) -> None:
        if split not in self._split_index:
            allowed = "/".join(self._split_index.keys())
            raise ValueError(f"split must be one of {allowed}, got: {split}")
