"""Binary frame format used by the phone sensor page (and the simulator).

    offset size  field
    0      4     magic  b"SSF1"
    4      4     seq    uint32 little-endian, increments per frame
    8      8     t_cap  float64 little-endian, capture time in ms since epoch (phone clock)
    16     ...   JPEG bytes

A bare JPEG (starting with FF D8) is also accepted for old clients; it gets seq=None/t_cap=None.
The server answers every header frame with {"type":"ack","seq":seq,"t":t_cap}, which the phone
uses for credit-based flow control (at most N unacknowledged frames in flight).
"""
import struct
from dataclasses import dataclass

MAGIC = b"SSF1"
HEADER = struct.Struct("<4sId")
HEADER_SIZE = HEADER.size  # 16


@dataclass
class FramePacket:
    jpeg: bytes
    seq: int | None = None
    t_capture_ms: float | None = None


class BadFrame(ValueError):
    pass


def parse_frame(data: bytes) -> FramePacket:
    if len(data) >= HEADER_SIZE and data[:4] == MAGIC:
        _, seq, t = HEADER.unpack_from(data)
        jpeg = bytes(data[HEADER_SIZE:])
        if jpeg[:2] != b"\xff\xd8":
            raise BadFrame("payload after header is not a JPEG")
        return FramePacket(jpeg, seq, t)
    if data[:2] == b"\xff\xd8":
        return FramePacket(bytes(data))
    raise BadFrame("unknown binary message (expected SSF1 header or JPEG)")


def build_frame(jpeg: bytes, seq: int, t_capture_ms: float) -> bytes:
    return HEADER.pack(MAGIC, seq & 0xFFFFFFFF, t_capture_ms) + jpeg
