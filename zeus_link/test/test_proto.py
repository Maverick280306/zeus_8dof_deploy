"""The copied protocol still does what the STM32 expects."""

import math
import struct

from zeus_link import nexus_proto as P


def test_sizes_and_version_match_firmware_v13():
    # link_proto.h: nexus_state_t 426, nexus_cmd_t 44, nexus_gains_t 106,
    # NEXUS_PROTO_VERSION 13. The bytes are v9's (the state packet lost 8 bytes
    # at v9 when each foot dropped to one switch); v11 changed only what flag
    # bits mean, and the version moved because one of them, HOLD, is a safety
    # meaning a v9 board would ignore. v12 likewise: RETURN, which a v11 board
    # would ignore and leave the robot bent at the start pose. v13: POLICY, which
    # a v12 board would ignore and add the policy's targets to the hard-coded gait.
    assert P.STATE_SIZE == 426
    assert P.COMMAND_SIZE == 44
    assert P.GAINS_SIZE == 106
    assert P.PROTO_VERSION == 13


def test_soft_start_flags_are_distinct_bits_in_their_fields():
    # A HOLD that shares a bit with ENABLE, or a stream flag on top of
    # GAIT_LIVE, would read as the wrong thing on the other side.
    cmd = [P.CMD_ENABLE, P.CMD_HOLD, P.CMD_ZERO_ANKLES, P.CMD_RETURN, P.CMD_POLICY]
    stream = [P.STREAM_GAIT_LIVE, P.STREAM_LEG_TEST, P.STREAM_RAMP, P.STREAM_HOLD,
              P.STREAM_ANKLES_ZEROED, P.STREAM_ARM_BLOCKED, P.STREAM_RETURN, P.STREAM_POLICY]
    for group, width in ((cmd, 16), (stream, 8)):
        assert all(b and (b & (b - 1)) == 0 and b < (1 << width) for b in group)
        assert len(set(group)) == len(group)


def test_hold_reaches_the_wire():
    # The command packet carries flags in its last field before the crc; HOLD
    # and ENABLE together must both be there for the board to arm into a hold.
    raw = P.NexusCommand(seq=7, residual=[0.0] * P.NUM_JOINTS,
                         flags=P.CMD_ENABLE | P.CMD_HOLD).pack()
    f = struct.unpack(P.COMMAND_FORMAT, raw)
    assert f[2] == 13 and f[-2] == (P.CMD_ENABLE | P.CMD_HOLD)


def test_policy_mode_reaches_the_wire():
    # POLICY (v13) with ENABLE and HOLD: what START sends for the policy. Lost on the way, the
    # board would arm the hard-coded gait and add the policy's targets to it.
    raw = P.NexusCommand(seq=8, residual=[0.0] * P.NUM_JOINTS,
                         flags=P.CMD_ENABLE | P.CMD_HOLD | P.CMD_POLICY).pack()
    f = struct.unpack(P.COMMAND_FORMAT, raw)
    assert f[2] == 13 and f[-2] == (P.CMD_ENABLE | P.CMD_HOLD | P.CMD_POLICY)


def test_crc_is_ccitt_false():
    # CRC-16/CCITT-FALSE check value, and the fast path matches the C transcription.
    assert P.crc16(b"123456789") == 0x29B1
    data = bytes(range(256)) * 2
    assert P.crc16(data) == P._crc16_slow(data)


def test_round_trip(packet, state_values):
    for name, want in state_values.items():
        got = getattr(packet, name)
        if isinstance(want, list):
            assert len(got) == len(want), name
            for g, w in zip(got, want):
                if isinstance(w, float) and math.isnan(w):
                    assert math.isnan(g), name
                else:
                    assert g == (struct.unpack("<f", struct.pack("<f", w))[0]
                                 if isinstance(w, float) else w), name


def test_corrupt_packet_is_rejected(packet_bytes):
    bad = bytearray(packet_bytes)
    bad[100] ^= 0xFF
    assert P.NexusState.parse(bytes(bad)) is None


def test_wrong_version_is_rejected(packet_bytes):
    bad = bytearray(packet_bytes)
    bad[3] = 5
    body = bytes(bad[:-2])
    bad[-2:] = struct.pack("<H", P.crc16(body))
    assert P.NexusState.parse(bytes(bad)) is None


def test_finds_packets_across_junk_and_split_reads(packet_bytes):
    stream = bytearray(b"\x00\xA5junk" + packet_bytes[:200])
    pkt, rest = P.NexusState.find_and_parse(stream)
    assert pkt is None                       # half a packet is not a packet
    rest += packet_bytes[200:] + packet_bytes
    first, rest = P.NexusState.find_and_parse(rest)
    second, rest = P.NexusState.find_and_parse(rest)
    assert first is not None and second is not None
    assert first.seq == second.seq == 1234


def test_command_packs_to_the_firmware_layout():
    residual = [0.001 * i for i in range(P.NUM_JOINTS)]
    raw = P.NexusCommand(seq=77, residual=residual, flags=P.CMD_ENABLE).pack()
    assert len(raw) == P.COMMAND_SIZE
    sync, msg_id, version, seq, *rest = struct.unpack(P.COMMAND_FORMAT, raw)
    values, flags, crc = rest[:P.NUM_JOINTS], rest[P.NUM_JOINTS], rest[P.NUM_JOINTS + 1]
    assert (sync, msg_id, version, seq, flags) == (0xA5A5, P.MSG_COMMAND, P.PROTO_VERSION, 77, 1)
    assert crc == P.crc16(raw[:-2])
    assert all(abs(a - b) < 1e-7 for a, b in zip(values, residual))


def test_joint_map_is_the_confirmed_wiring():
    assert P.JOINT_NAMES == (
        "left_hip_pitch", "left_hip_roll", "left_knee_pitch", "left_ankle_pitch",
        "right_hip_pitch", "right_hip_roll", "right_knee_pitch", "right_ankle_pitch",
    )
    # Two legs, no waist: the waist actuators are not in this build, and the
    # two bolted joints are reported separately, not in the packet.
    assert P.NUM_JOINTS == 8
    # No waist in the model any more: both hips bolt straight to the torso, so
    # there is no undriven joint for /joint_states to stand in for.
    assert P.BOLTED_JOINT_NAMES == ()
