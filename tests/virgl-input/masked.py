#!/usr/bin/env python3
"""Record masked7.jsonl: genuine Mesa vtest packets from the measured GLES2 stencil client.

The client is the unmodified rbt-os/scripts/android_stencil.py, pinned below by size and
SHA-256. Its validated bytes are fed to a fresh interpreter over stdin; the path itself is
never executed or imported. Mesa's virgl driver talks to the vtest v0 server in this file,
backed by capture.py's libvirglrenderer Backend on llvmpipe. Payloads are recorded verbatim.

Provenance: Mesa 25.2.8 (Ubuntu), native llvmpipe on LLVM 20.1.2. The capsets are test inputs:
the profile 7 GET_CAPSET version 0 responses, minus the virtio header, of the OS's
HvGpuVirgl.processControl (hv_gpu_virgl.fs, SHA-256
de56cc8bcbe69f895ca13c3de7c977a21480fb712e1f5f2d63ed30f57f49d2b2).

Both readbacks, as RGBA8 bottom row first, must have these SHA-256 digests in the recorded
packets, in the virgl client's output and in a separate llvmpipe run's output:
    71a4a398db3e85a94eb46731664cce6da598c8d6c5b34171e08854edbd88d72a
    27207698639db051640aa04c47de260768b28bf5ecb4650ef2530a18a633312e

Each output line is one event. "packet" is the zero-based vtest packet number, counting the
packets that are not recorded (renderer creation, ping, capsets and waits); a get_reply has
the number of its get. The file is written only if every check passes. Regenerate with:
    /usr/bin/python3 -I -B tests/virgl-input/masked.py /path/to/rbt-os/scripts/android_stencil.py
"""

import base64
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Isolated mode leaves the script's directory out.
import capture as wire  # noqa: E402
sys.path.remove(str(HERE))
require = wire.require

CLIENT_SIZE = 17513
CLIENT_SHA256 = "23a3251877eb2c639386e19f02a440d5bd757e0cf9bdfa749fc49baabe16ad14"
IMAGE_SHA256 = ("71a4a398db3e85a94eb46731664cce6da598c8d6c5b34171e08854edbd88d72a",
                "27207698639db051640aa04c47de260768b28bf5ecb4650ef2530a18a633312e")
# Capset id: (size, SHA-256, base64 of gzip).
CAPSETS = {
    1: (308, "89d453b64f147ad0934c85b65273d20dc34b079fb5cab7f846a5e36e49ecbb59",
        "H4sIAAAAAAACA2NkYGBgYxBgAAEOBghwYCANsEFpcvVTATQg208OqEDjM0KxABofBACiOOnBNAEAAA=="),
    2: (1408, "f10fe4cabb1a00c1048b489f497ec9247f65c00ac64276920f15775f7cfc5884",
        "H4sIAAAAAAACA2NiYGBgYxBgAAEOBghwYCANsEFpcvVTATQg208OqEDjM0KxABofap09fowAAkhmYAMCpDiS"
        "XA+yUCeQ+QdHXINBkFOIQlBqXkpqkb4hmUnGnoMaDhEgNRJHwShAAAB8pLjAgAUAAA=="),
}
MAX_OUTPUT = 64 << 10
PATHS = b"/home/", b"/tmp/", b"/usr/", b"/srv/"
# virgl command ids inside a SUBMIT.
SET_VERTEX_BUFFERS, DRAW_VBO, SET_INDEX_BUFFER = 6, 8, 11


def resource(handle, target, form, bind, width, height):
    return dict(zip(wire.CREATE_FIELDS, (handle, target, form, bind, width, height, 1, 1, 0, 0, 0)))


def transfer(handle, stride, width, height, size):
    return dict(zip(wire.TRANSFER_FIELDS, (handle, 0, stride, 0, 0, 0, 0, width, height, 1, size)))


READBACK = transfer(1, 128, wire.WIDTH, wire.HEIGHT, 3072)
# The only accepted exchange: (packet or None, op, fields, data size or None).
EXPECTED = (
    (None, "create", resource(1, 2, 1, 10, wire.WIDTH, wire.HEIGHT), None),
    (None, "create", resource(2, 2, 20, 1, wire.WIDTH, wire.HEIGHT), None),
    (None, "create", resource(3, 0, 64, 16, 192, 1), None),
    (None, "put", transfer(3, 192, 192, 1, 192), 192),
    (9, "submit", {}, 2008),
    (11, "get", READBACK, None),
    (11, "get_reply", {"handle": 1}, 3072),
    (None, "create", resource(4, 0, 64, 32, 1 << 20, 1), None),
    (None, "put", transfer(4, 1 << 20, 156, 1, 156), 156),
    (15, "submit", {}, 880),
    (17, "get", READBACK, None),
    (17, "get_reply", {"handle": 1}, 3072),
    (None, "submit", {}, None),
    (None, "submit", {}, None),
    (None, "unref", {"handle": 2}, None),
    (None, "submit", {}, None),
    (None, "unref", {"handle": 1}, None),
    (None, "unref", {"handle": 3}, None),
    (None, "unref", {"handle": 4}, None),
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_client(path):
    """Return the client's source, refusing anything but the pinned regular file."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with open(descriptor, "rb") as file:
        status = os.fstat(descriptor)
        require(stat.S_ISREG(status.st_mode) and status.st_size == CLIENT_SIZE,
                f"client is not a regular file of {CLIENT_SIZE} bytes")
        source = file.read(CLIENT_SIZE + 1)
    require(len(source) == CLIENT_SIZE and sha256(source) == CLIENT_SHA256,
            "client is not the measured one")
    return source


def load_capsets():
    capsets = {}
    for capset, (size, digest, text) in CAPSETS.items():
        data = gzip.decompress(base64.b64decode(text, validate=True))
        require(len(data) == size and sha256(data) == digest, f"capset {capset} is corrupt")
        capsets[capset] = data
    return capsets


# ---- vtest v0 server ----

def admit(events, packet, op, fields, data=None):
    """Append the event if it is exactly the next expected one."""
    require(len(events) < len(EXPECTED), f"packet {packet}: {op} after the expected exchange")
    number, *wanted, size = EXPECTED[len(events)]
    require(number in (None, packet) and wanted == [op, fields]
            and (size is None or data is not None and len(data) == size),
            f"packet {packet}: unexpected {op} {fields}, "
            f"{None if data is None else len(data)} bytes; expected {EXPECTED[len(events)]}")
    event = {"packet": packet, "op": op, **fields}
    if data is not None:
        require(not any(path in data for path in PATHS), f"packet {packet}: {op} contains a path")
        event["data"] = data.hex()
    events.append(event)
    return event


def check_image(data, digest):
    """Check a BGRA8 top row first readback against a digest of RGBA8 bottom row first."""
    stride = wire.WIDTH * 4
    rgba = bytearray().join(data[at:at + stride] for at in range(len(data) - stride, -1, -stride))
    rgba[0::4], rgba[2::4] = rgba[2::4], rgba[0::4]
    require(sha256(rgba) == digest, f"readback is {sha256(rgba)}, expected {digest}")


def serve(listener, client_pid, capsets):
    """Serve the one client; return its events."""
    listener.settimeout(wire.TIMEOUT)
    connection, _ = listener.accept()
    listener.close()
    connection.settimeout(wire.TIMEOUT)
    pid, uid, _ = struct.unpack("3i", connection.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
    require((pid, uid) == (client_pid, os.getuid()), "unexpected vtest peer")

    backend = wire.Backend()
    events, live, images = [], set(), list(IMAGE_SHA256)
    unsent, ready, total = dict(capsets), False, 0
    for packet in range(wire.MAX_PACKETS + 1):
        header = wire.receive(connection, 8, eof_ok=True)
        if header is None:
            break
        require(packet < wire.MAX_PACKETS, "too many packets")
        length, command = struct.unpack("<2I", header)
        name = wire.NAMES.get(command)
        require(name, f"unsupported vtest command {command}")
        require(length == wire.FIXED_DWORDS.get(command, length)
                and (command != wire.PUT or length > 11), f"bad {name} length {length}")
        require((command == wire.CREATE_RENDERER) != ready, f"{name} out of order")
        size = length if command == wire.CREATE_RENDERER else length * 4
        total += size
        require(size <= wire.MAX_PAYLOAD and total <= wire.MAX_TOTAL, f"{name} is too large")
        payload = wire.receive(connection, size)
        require(payload is not None, "connection closed inside a packet")

        if command == wire.CREATE_RENDERER:
            require(0 < length <= 64, "bad renderer name length")
            backend.check("context_create", wire.CONTEXT, length, payload)
            # The host's own capset names its GL renderer.
            require(b"llvmpipe" in backend.caps(2).lower(), "host renderer is not llvmpipe")
            ready = True
        elif command == wire.PING:
            pass  # v0 servers do not answer.
        elif command in (wire.GET_CAPS, wire.GET_CAPS2):
            capset = 2 if command == wire.GET_CAPS2 else 1
            require(capset in unsent, f"second {name}")
            caps = unsent.pop(capset)
            connection.sendall(struct.pack("<2I", len(caps) + 1, capset) + caps)
        elif command == wire.BUSY_WAIT:
            handle, _ = struct.unpack("<2I", payload)
            require(handle == 0 or handle in live, f"wait for unknown handle {handle}")
            backend.finish()
            connection.sendall(struct.pack("<3I", 1, wire.BUSY_WAIT, 0))
        elif command == wire.CREATE:
            fields = dict(zip(wire.CREATE_FIELDS, (*struct.unpack("<10I", payload), 0)))
            backend.create(admit(events, packet, "create", fields))
            live.add(fields["handle"])
        elif command == wire.UNREF:
            handle, = struct.unpack("<I", payload)
            admit(events, packet, "unref", {"handle": handle})
            backend.unref(handle)
            live.remove(handle)
        elif command == wire.SUBMIT:
            admit(events, packet, "submit", {}, payload)
            backend.submit(payload)
        else:  # GET or PUT
            fields = dict(zip(wire.TRANSFER_FIELDS, struct.unpack_from("<11I", payload)))
            if command == wire.PUT:
                admit(events, packet, "put", fields, payload[44:])
                backend.transfer("write", fields, payload[44:])
            else:
                admit(events, packet, "get", fields)
                pixels = backend.transfer("read", fields, bytes(fields["size"]))
                check_image(pixels, images.pop(0))
                admit(events, packet, "get_reply", {"handle": fields["handle"]}, pixels)
                connection.sendall(pixels)

    connection.close()
    require(len(events) == len(EXPECTED) and not unsent,
            f"client stopped after {len(events)} of {len(EXPECTED)} events")
    backend.close()
    return events


# ---- recorded command streams ----

def commands(data):
    """Split a command stream into (command, operands), requiring exact framing."""
    require(data and len(data) % 4 == 0, "command stream is empty or misaligned")
    words, at, result = struct.unpack(f"<{len(data) // 4}I", data), 0, []
    while at < len(words):
        end = at + 1 + (words[at] >> 16)
        require(end <= len(words), "command runs past the end of its stream")
        result.append((words[at] & 0xFF, words[at + 1:end]))
        at = end
    return result


def check_streams(events):
    """Require draws from each upload, the second one indexed, and none in the teardown."""
    streams = {event["packet"]: commands(bytes.fromhex(event["data"]))
               for event in events if event["op"] == "submit"}
    drawing = [packet for packet, stream in streams.items()
               if any(command == DRAW_VBO for command, _ in stream)]
    require(drawing == [9, 15], f"draws are in packets {drawing}, expected 9 and 15")
    for packet, handle in ((9, 3), (15, 4)):
        # Operands are (stride, offset, handle) for each buffer.
        require(any(command == SET_VERTEX_BUFFERS and handle in operands[2::3]
                    for command, operands in streams[packet]),
                f"packet {packet} has no vertices from handle {handle}")
    index_buffer, indexed = None, 0
    for command, operands in streams[15]:
        if command == SET_INDEX_BUFFER:
            index_buffer = operands  # (handle, index size, offset), or (0,)
        elif command == DRAW_VBO:
            require(len(operands) >= 12, "short DRAW_VBO")
            count, is_indexed = operands[1], operands[3]
            if is_indexed:
                require(index_buffer and len(index_buffer) == 3 and index_buffer[:2] == (4, 2)
                        and count > 0 and index_buffer[2] + 2 * count <= 156,
                        f"bad indexed draw of {count} from {index_buffer}")
                indexed += 1
    require(indexed, "packet 15 has no indexed draw")


# ---- process control ----

@contextlib.contextmanager
def client(source, renderer, environment):
    """Run the validated source; yield (process, its output files), then kill and reap it."""
    with tempfile.TemporaryFile(dir="/tmp") as script, \
            tempfile.TemporaryFile(dir="/tmp") as output, \
            tempfile.TemporaryFile(dir="/tmp") as errors:
        script.write(source)
        script.flush()
        os.lseek(script.fileno(), 0, os.SEEK_SET)  # The child shares this offset.
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-", "--renderer", renderer], shell=False,
            stdin=script, stdout=output, stderr=errors, env=environment, cwd="/")
        try:
            yield process, (output, errors)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()


def check_client(process, files, renderer, server=None):
    """Wait for the client; require success, its renderer and both image digests."""
    deadline = time.monotonic() + wire.TIMEOUT
    while True:
        done = process.poll() is not None
        require(all(os.fstat(file.fileno()).st_size <= MAX_OUTPUT for file in files),
                f"{renderer} client printed too much")
        if done:
            break
        require(server is None or server.exitcode in (None, 0),
                "vtest server failed; see stderr above")
        require(time.monotonic() < deadline, f"{renderer} client timed out")
        time.sleep(0.02)
    output, errors = (os.pread(file.fileno(), MAX_OUTPUT, 0) for file in files)
    print(f"== {renderer} client\n{(output + errors).decode(errors='replace')}", file=sys.stderr)
    require(process.returncode == 0, f"{renderer} client exit code {process.returncode}")
    require(renderer.encode() in (output + errors).lower(), f"client did not report {renderer}")
    for digest in IMAGE_SHA256:
        require(digest.encode() in output, f"{renderer} client did not print {digest}")


def record(source, capsets):
    """Run the client on virgl, then on llvmpipe alone; return the checked events."""
    children = []

    def environment(driver, socket_path=None):
        """Return exactly the environment capture.py gives its own children."""
        return wire.finish(*wire.start(children, "client environment", driver, dict, os.environ,
                                       socket_path=socket_path))

    try:
        with tempfile.TemporaryDirectory(prefix="virgl-masked-", dir="/tmp") as directory, \
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            path = os.path.join(directory, "vtest.sock")
            listener.bind(path)
            listener.listen(1)
            # The client starts first, so the server knows which PID to accept.
            with client(source, "virgl", environment("virpipe", path)) as (process, files):
                server = wire.start(children, "vtest server", "llvmpipe", serve,
                                    listener, process.pid, capsets)
                check_client(process, files, "virgl", server[0])
                events = wire.finish(*server)
        with client(source, "llvmpipe", environment("llvmpipe")) as (process, files):
            check_client(process, files, "llvmpipe")
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
            child.join()
    check_streams(events)
    return events


def main():
    require(len(sys.argv) == 2, "usage: masked.py /path/to/rbt-os/scripts/android_stencil.py")
    require(sys.flags.isolated and sys.flags.dont_write_bytecode, "run with python3 -I -B")
    require(sys.platform == "linux" and sys.byteorder == "little", "needs little-endian Linux")
    require(not any(os.environ.get(name) for name in ("LD_PRELOAD", "LD_LIBRARY_PATH")),
            "unset LD_PRELOAD and LD_LIBRARY_PATH to use the installed libraries")
    source, capsets = read_client(sys.argv[1]), load_capsets()
    events = record(source, capsets)
    wire.write(HERE / "masked7.jsonl",
               "".join(json.dumps(event, separators=(",", ":")) + "\n" for event in events))
    print(f"wrote masked7.jsonl: {len(events)} events", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(f"masked capture failed: {error}")
