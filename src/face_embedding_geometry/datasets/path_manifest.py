"""Read existing path TFRecord manifests without importing TensorFlow.

Only scalar bytes/int64 tf.train.Example fields used by path manifests are accepted.
TFRecord CRC32C, declared shard SHA-256, identity offsets and cardinalities are checked.
"""

import hashlib
import struct
from pathlib import Path


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _crc_table() -> tuple[int, ...]:
    table = []
    for number in range(256):
        value = number
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        table.append(value)
    return tuple(table)


CRC_TABLE = _crc_table()


def masked_crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for value in data:
        crc = CRC_TABLE[(crc ^ value) & 0xFF] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def iter_tfrecords(path: Path):
    with path.open("rb") as stream:
        while length_bytes := stream.read(8):
            if len(length_bytes) != 8:
                raise ValueError(f"Truncated TFRecord length: {path}")
            length_crc = stream.read(4)
            if len(length_crc) != 4 or struct.unpack("<I", length_crc)[0] != masked_crc32c(length_bytes):
                raise ValueError(f"TFRecord length CRC mismatch: {path}")
            length = struct.unpack("<Q", length_bytes)[0]
            if length > 1024 * 1024:
                raise ValueError("Path-only TFRecords cannot contain large embedded images")
            record, crc = stream.read(length), stream.read(4)
            if len(record) != length or len(crc) != 4 or struct.unpack("<I", crc)[0] != masked_crc32c(record):
                raise ValueError(f"TFRecord payload CRC mismatch: {path}")
            yield record


def _varint(data: bytes, position: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if position >= len(data):
            raise ValueError("Truncated protobuf varint")
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if byte < 128:
            return value, position
    raise ValueError("Oversized protobuf varint")


def _fields(data: bytes):
    position = 0
    while position < len(data):
        tag, position = _varint(data, position)
        field, wire_type = tag >> 3, tag & 7
        if field < 1:
            raise ValueError("Invalid protobuf tag")
        if wire_type == 0:
            value, position = _varint(data, position)
        elif wire_type == 2:
            length, position = _varint(data, position)
            end = position + length
            if end > len(data):
                raise ValueError("Truncated protobuf field")
            value, position = data[position:end], end
        else:
            raise ValueError("Unsupported protobuf field in path manifest")
        yield field, wire_type, value


def parse_path_example(record: bytes) -> dict:
    outer = list(_fields(record))
    if len(outer) != 1 or outer[0][:2] != (1, 2):
        raise ValueError("Invalid tf.train.Example")
    result = {}
    for tag, wire, entry in _fields(outer[0][2]):
        if (tag, wire) != (1, 2):
            raise ValueError("Invalid Features map")
        fields = {tag: value for tag, wire, value in _fields(entry) if wire == 2}
        name = fields[1].decode("utf-8")
        feature = list(_fields(fields[2]))
        if len(feature) != 1:
            raise ValueError("Expected one Feature kind")
        kind, wire, payload = feature[0]
        values = list(_fields(payload))
        if kind == 1 and values and values[0][:2] == (1, 2):
            value = values[0][2]
        elif kind == 3 and values and values[0][0] == 1:
            if values[0][1] == 2:
                value, consumed = _varint(values[0][2], 0)
                if consumed != len(values[0][2]):
                    raise ValueError("Expected a scalar int64 Feature")
            else:
                value = values[0][2]
        else:
            raise ValueError("Only bytes and int64 Features are supported")
        if len(values) != 1 or name in result:
            raise ValueError("Duplicate or non-scalar Feature")
        result[name] = value
    required = {"relative_path", "byte_size", "label", "sample_id"}
    if set(result) != required or not isinstance(result["relative_path"], bytes):
        raise ValueError("Unexpected path manifest Features")
    result["relative_path"] = result["relative_path"].decode("utf-8")
    if (
        any(not isinstance(result[key], int) or result[key] < 0 or result[key] >= 2**63 for key in ("label", "sample_id", "byte_size"))
        or result["byte_size"] < 1
    ):
        raise ValueError("Invalid path manifest scalar")
    return result


def safe_relative(root: Path, relative: str) -> Path:
    path = Path(relative)
    if not relative or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe manifest path: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Manifest symlink escapes source root: {relative}")
    return resolved


def manifest_records(base: Path, source: dict, verify_hashes: bool = True):
    for shard in source["shards"]:
        file = safe_relative(base, shard["name"])
        if verify_hashes and file_sha256(file) != shard["sha256"]:
            raise ValueError(f"Shard SHA-256 mismatch: {file}")
        for raw in iter_tfrecords(file):
            record = parse_path_example(raw)
            if record["label"] >= source["num_classes"] or record["sample_id"] >= source["num_images"]:
                raise ValueError("Manifest record exceeds its source offsets")
            # Validate the relative syntax; image existence/size is checked on read.
            relative = Path(record["relative_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe image path")
            record["label"] += source["label_offset"]
            record["sample_id"] += source["sample_id_offset"]
            yield record
