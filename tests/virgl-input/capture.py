#!/usr/bin/env python3
"""Capture unmodified Mesa virpipe into the JSON fixtures named in CASES.

Mesa's virgl driver talks to a small vtest v0 server in this file, backed by the
installed libvirglrenderer on llvmpipe. Payloads are recorded verbatim. The files
are written only if, for every case, virgl readback, the host's copy of the target
and a separate llvmpipe render all match exactly and show the expected image.

The window cases draw an opaque background texture, then a premultiplied window texture
blended over it. window-alt.json changes only the window's texels: their color channels
are rotated and alpha is kept. Every pixel must equal src + dst * (255 - src_alpha) / 255,
which the chosen texels make an exact integer, so no rounding tolerance is needed.
window-swizzle.json keeps the uploads unchanged but samples the overlay as BGRA
using GLES texture swizzles. The background keeps its default RGBA view.

uniform.json changes a uniform between two draws. stencil.json marks the triangle in a
D24S8 renderbuffer, then fills through it, so its image must equal triangle.json's.
eight.json and mixed.json add up 1x1 textures from 8 fragment, or 8 fragment and 8 vertex,
samplers into a color renderbuffer. uniform-high.json is uniform.json's scene colored by
element 255 of a 256-vec4 uniform array in each stage, multiplied through a varying.
combined.json is mixed.json with each stage's texture sum scaled by its own element 255.

Regenerate all eleven files from the repository root with:
    python3 -I -B tests/virgl-input/capture.py
Needs Python 3 on little-endian Linux, Mesa EGL/GLES2 with virpipe and llvmpipe, and
libvirglrenderer. Observed working with Mesa 25.2.8 and libvirglrenderer 1.0.0.
"""

import ctypes as C
import json
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import tempfile

WIDTH, HEIGHT = 32, 24
VERTEX_SHADER = b"attribute vec4 p; void main(){gl_Position=p;}"
BLUE = b"\0\0\xff\xff"
# Pixel corners (2,3), (26,6), (6,21), or their mirror image; no edge crosses a
# pixel center, so coverage is exactly the area, (24*18 - 4*3) / 2.
TRIANGLE_PIXELS = 210


def case(sign, red, green):
    """Return (vertices, fragment shader, RGBA8 triangle color)."""
    return (struct.pack("<12f", -0.875 * sign, -0.75, 0, 1, 0.625 * sign, -0.5, 0, 1,
                        -0.625 * sign, 0.75, 0, 1),
            b"precision highp float; void main(){gl_FragColor=vec4(%d.,%d.,0.,1.);}" % (red, green),
            bytes((255 * red, 255 * green, 0, 255)))


SAMPLED_VERTEX_SHADER = (b"attribute vec4 p; attribute vec4 uv; varying highp vec4 tc; "
                         b"void main(){gl_Position=p;tc=uv;}")
SAMPLED_FRAGMENT_SHADER = (b"precision highp float; varying highp vec4 tc; "
                           b"uniform highp sampler2D image; "
                           b"void main(){gl_FragColor=texture2D(image,tc.xy);}")
TEXELS = 4  # Sampled textures are TEXELS x TEXELS, bottom row first.


def quad(x, y, u0, u1):
    """Two CCW triangles over [-x,x] x [-y,y]: interleaved vec4 position, vec4 uv."""
    corners = [(-x, -y, u0, 0), (x, -y, u1, 0), (x, y, u1, 1), (-x, y, u0, 1)]
    return b"".join(struct.pack("<8f", px, py, 0, 1, u, v, 0, 1)
                    for px, py, u, v in (corners[i] for i in (0, 1, 2, 0, 2, 3)))


def window_case(alternate):
    """Return (vertices, fragment shader, None, (background, premultiplied window))."""
    background, window = bytearray(), bytearray()
    for y in range(TEXELS):
        for x in range(TEXELS):
            background += bytes((30 + 45 * x, 60 + 30 * y, 15 + 15 * (x + y), 255))
            a = 85 * ((x + y) % 4)
            window += bytes((a * y // 3, a, a * x // 3, a) if alternate
                            else (a, a * x // 3, a * y // 3, a))
    # Full screen, then pixels [4,28) x [6,18) with U mirrored.
    return (quad(1, 1, 0, 1) + quad(0.75, 0.5, 1, 0), SAMPLED_FRAGMENT_SHADER, None,
            (bytes(background), bytes(window)))


def composite(background, window):
    """Return the exact window image, computed with integers only."""
    image = bytearray()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            at = 4 * (y // 6 * TEXELS + x // 8)
            pixel = background[at:at + 4]
            if 4 <= x < 28 and 6 <= y < 18:
                at = 4 * ((y - 6) // 3 * TEXELS + 3 - (x - 4) // 6)
                source = window[at:at + 4]
                # Alpha is a multiple of 85 and the background of 3, so this is exact.
                pixel = bytes(s + d * (255 - source[3]) // 255 for s, d in zip(source, pixel))
            image += pixel
    return bytes(image)


# Workloads beyond the plain triangle and window: (vertex bytes, texture count).
WORKLOADS = {"uniform": (192, 0), "stencil": (96, 0), "eight": (96, 8), "mixed": (96, 16),
             "uniform-high": (192, 0), "combined": (96, 16), "window-swizzle": (384, 2)}
HALVES = ("uniform", "uniform-high")  # These draw a red left half, then a green right half.
SUMS = ("eight", "mixed", "combined")  # These add up 1x1 textures and draw to a renderbuffer.
HIGH = ("uniform-high", "combined")  # These read element 255 of a uniform array in each stage.
SAMPLERS = [f"{stage}{i}" for stage in ("fs", "vs") for i in range(8)]  # By texture unit.
RED, GREEN = b"\xff\0\0\xff", b"\0\xff\0\xff"
OVERSIZED = (-1, -1), (3, -1), (-1, 3)  # One triangle covering the whole target.


def check_workload(workload, vertices, textures):
    """Require a named workload to have exactly its own inputs; None is triangle or window."""
    if workload is not None:
        size = TEXELS * TEXELS * 4 if workload == "window-swizzle" else 4
        require(WORKLOADS.get(workload) == (len(vertices), len(textures))
                and len(set(textures)) == len(textures)
                and all(len(data) == size for data in textures), f"bad inputs for workload {workload}")


def positions(*corners):
    return b"".join(struct.pack("<4f", x, y, 0, 1) for x, y in corners)


def uniform_case():
    """Left half, then right half; render() sets the tint before each."""
    halves = [(x, y) for left in (-1, 0)
              for x, y in ((left, -1), (left + 1, -1), (left + 1, 1),
                           (left, -1), (left + 1, 1), (left, 1))]
    return (positions(*halves), b"precision highp float; uniform highp vec4 tint; "
            b"void main(){gl_FragColor=tint;}", None, (), "uniform")


# Using p.wwww, always 1, keeps v a real perspective-interpolated varying.
HIGH_VERTEX_SHADER = (b"attribute vec4 p; uniform highp vec4 vertexParams[256]; "
                      b"varying highp vec4 v; void main(){gl_Position=p+vertexParams[0];"
                      b"v=vertexParams[255]*p.wwww;}")
HIGH_FRAGMENT_SHADER = (b"precision highp float; uniform highp vec4 fragmentParams[256]; "
                        b"varying highp vec4 v; void main(){"
                        b"gl_FragColor=fragmentParams[0]+v*fragmentParams[255];}")
# Per draw: first vertex, then element 255 of vertexParams and of fragmentParams. Their
# products are red and green; the second draw is blue or yellow if either update is lost.
HIGH_DRAWS = (0, (1, 0, 1, 1), (1, 1, 0, 1)), (6, (1, 1, 0, 1), (0, 1, 1, 1))
# The same elements for combined.json's only draw: no green from the vertex textures, no red
# from the fragment ones.
COMBINED_PARAMS = (1, 0, 1, 1), (0, 1, 1, 1)


def uniform_high_case():
    """The uniform.json halves; render() sets both whole arrays before each."""
    return uniform_case()[0], HIGH_FRAGMENT_SHADER, None, (), "uniform-high"


def check_uniform_high(events):
    """Require Mesa's own shaders to read element 255 in both stages and interpolate a varying."""
    commands = b"".join(bytes.fromhex(event["data"]) for event in events if event["op"] == "submit")
    reads = commands.count(b"CONST[255]")
    require(reads >= 2, f"native shaders read CONST[255] {reads} times, expected at least 2")
    require(b"PERSPECTIVE" in commands, "native shaders have no PERSPECTIVE input")


def stencil_case():
    """The triangle.json triangle, then a full-screen one for the stencil test to cut."""
    vertices, fragment_shader, color = case(1, 1, 0)
    return vertices + positions(*OVERSIZED), fragment_shader, color, (), "stencil"


def sum_shaders(workload):
    """Return (vertex shader, fragment shader)."""
    mixed, high = workload != "eight", workload in HIGH

    def declare(names, params):
        return ("".join(f"uniform highp sampler2D {name}; " for name in names)
                + (f"uniform highp vec4 {params}[256]; " if high else ""))

    def add(names, coordinates, params):
        total = "+".join(f"texture2D({name},{coordinates})" for name in names)
        return f"({total})*{params}[255]" if high else total

    fragment = SAMPLERS[:8], "tc.xy", "fragmentParams"
    vertex = SAMPLERS[8:] if mixed else [], "uv.xy", "vertexParams"
    varyings = "varying highp vec4 tc; " + ("varying highp vec4 accum; " if mixed else "")
    accumulate = f"accum={add(*vertex)}; " if mixed else ""
    position = "p+vertexParams[0]" if high else "p"
    color = (f"fragmentParams[0]+accum+{add(*fragment)}" if high
             else add(*fragment) + ("+accum" if mixed else ""))
    return (("precision highp float; attribute highp vec4 p; attribute highp vec4 uv; "
             f"{varyings}{declare(vertex[0], vertex[2])}"
             f"void main(){{tc=uv; {accumulate}gl_Position={position};}}").encode(),
            (f"precision highp float; {varyings}{declare(fragment[0], fragment[2])}"
             f"void main(){{gl_FragColor={color};}}").encode())


def sum_case(workload, color):
    """Texture i goes to unit i. No channel's sum exceeds 255, so the result is exact."""
    vertices = b"".join(struct.pack("<8f", x, y, 0, 1, (x + 1) / 2, (y + 1) / 2, 0, 1)
                        for x, y in OVERSIZED)
    textures = tuple(bytes((i + 1, 16 - i, 1, 0 if i else 255))
                     for i in range(WORKLOADS[workload][1]))
    return vertices, sum_shaders(workload)[1], bytes.fromhex(color), textures, workload


# Arguments of capture().
CASES = {"triangle.json": case(1, 1, 0), "triangle-alt.json": case(-1, 0, 1),
         "window.json": window_case(False), "window-alt.json": window_case(True),
         "window-swizzle.json": (*window_case(False), "window-swizzle"),
         "uniform.json": uniform_case(), "stencil.json": stencil_case(),
         "eight.json": sum_case("eight", "246408ff"), "mixed.json": sum_case("mixed", "888810ff"),
         "uniform-high.json": uniform_high_case(), "combined.json": sum_case("combined", "646410ff")}

TIMEOUT = 60
MAX_PAYLOAD = 64 << 10
MAX_TOTAL = 512 << 10
MAX_PACKETS = 128
FORK = multiprocessing.get_context("fork")

# vtest command ids. Header is <length, id>; length is in dwords, except for
# CREATE_RENDERER where it is in bytes.
GET_CAPS, CREATE, UNREF, GET, PUT, SUBMIT, BUSY_WAIT, CREATE_RENDERER, GET_CAPS2, PING = range(1, 11)
NAMES = dict(enumerate(
    "GET_CAPS CREATE UNREF GET PUT SUBMIT BUSY_WAIT CREATE_RENDERER GET_CAPS2 PING".split(), 1))
# PUT is an 11-dword header plus one of the case's uploads; serve() checks its length.
FIXED_DWORDS = {GET_CAPS: 0, CREATE: 10, UNREF: 1, GET: 11, BUSY_WAIT: 2, GET_CAPS2: 0, PING: 0}
CREATE_FIELDS = ("handle target format bind width height depth array_size "
                 "last_level nr_samples flags").split()
TRANSFER_FIELDS = "handle level stride layer_stride x y z width height depth size".split()

PIPE_BUFFER, PIPE_TEXTURE_2D = 0, 2
BIND_DEPTH_STENCIL, BIND_RENDER_TARGET, BIND_SAMPLER_VIEW = 1 << 0, 1 << 1, 1 << 3
FORMAT_S8_UINT_Z24_UNORM, FORMAT_R8G8B8A8_UNORM = 20, 67
USE_EGL, USE_SURFACELESS = 1 << 0, 1 << 3
CONTEXT = 1


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


# ---- virglrenderer backend ----

WRITE_FENCE = C.CFUNCTYPE(None, C.c_void_p, C.c_uint32)


class Callbacks(C.Structure):
    # Version 1; the three GL context callbacks stay null because virglrenderer uses EGL.
    _fields_ = [("version", C.c_int), ("write_fence", WRITE_FENCE), ("unused", C.c_void_p * 3)]


class ResourceArgs(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in CREATE_FIELDS]


class Box(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ("x", "y", "z", "w", "h", "d")]


class Iovec(C.Structure):
    _fields_ = [("base", C.c_void_p), ("length", C.c_size_t)]


class Backend:
    def __init__(self):
        self.lib = C.CDLL("libvirglrenderer.so.1")
        for name in ("get_cap_set", "fill_caps", "ctx_attach_resource", "ctx_detach_resource",
                     "resource_unref", "context_destroy", "cleanup"):
            getattr(self.lib, "virgl_renderer_" + name).restype = None
        self.finish = C.CDLL("libGLESv2.so.2").glFinish
        self.finish.restype = None
        self.callbacks = Callbacks(version=1, write_fence=WRITE_FENCE(lambda cookie, fence: None))
        self.check("init", C.byref(self.callbacks), USE_EGL | USE_SURFACELESS, C.byref(self.callbacks))

    def call(self, name, *args):
        return getattr(self.lib, "virgl_renderer_" + name)(*args)

    def check(self, name, *args):
        result = self.call(name, *args)
        require(result == 0, f"virgl_renderer_{name} returned {result}")

    def caps(self, capset):
        version, size = C.c_uint32(), C.c_uint32()
        self.call("get_cap_set", capset, C.byref(version), C.byref(size))
        require(0 < size.value <= 65536, f"capset {capset} has size {size.value}")
        data = C.create_string_buffer(size.value)
        self.call("fill_caps", capset, 1, data)
        return data.raw

    def create(self, event):
        args = ResourceArgs(*(event[name] for name in CREATE_FIELDS))
        self.check("resource_create", C.byref(args), None, 0)
        self.call("ctx_attach_resource", CONTEXT, event["handle"])

    def unref(self, handle):
        self.call("ctx_detach_resource", CONTEXT, handle)
        self.call("resource_unref", handle)

    def submit(self, data):
        self.check("submit_cmd", C.create_string_buffer(data, len(data)), CONTEXT, len(data) // 4)

    def transfer(self, direction, t, data):
        """Run a "read" or "write" transfer on a copy of data; return the copy."""
        buffer = C.create_string_buffer(data, len(data))
        iov = Iovec(C.addressof(buffer), len(data))
        box = Box(t["x"], t["y"], t["z"], t["width"], t["height"], t["depth"])
        self.check(f"transfer_{direction}_iov", t["handle"], CONTEXT, t["level"], t["stride"],
                   t["layer_stride"], C.byref(box), C.c_uint64(0), C.byref(iov), 1)
        return buffer.raw

    def close(self):
        self.call("context_destroy", CONTEXT)
        self.call("cleanup", C.byref(self.callbacks))


# ---- vtest v0 server ----

def receive(connection, size, eof_ok=False):
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            require(eof_ok and not data, "connection closed inside a packet")
            return None
        data += chunk
    return bytes(data)


def serve(uploads, listener, client_pid, workload=None):
    """Serve one Mesa client; return (target handle, target pixels, events).

    uploads is the vertex data, then any sampled textures; each must be PUT exactly once.
    """
    check_workload(workload, uploads[0], uploads[1:])
    strict, pending = workload is not None or len(uploads) > 1, list(uploads)
    texels = 1 if workload in SUMS else TEXELS
    depth_buffers = int(workload == "stencil")
    put_lengths = {11 + len(data) // 4 for data in uploads}
    backend = Backend()
    listener.settimeout(TIMEOUT)
    connection, _ = listener.accept()
    listener.close()
    connection.settimeout(TIMEOUT)
    pid, uid, _ = struct.unpack("3i", connection.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
    require((pid, uid) == (client_pid, os.getuid()), "unexpected vtest peer")

    events, live = [], {}  # live maps each handle to its create event.
    target = pixels = None  # Set by the only GET; nothing after it is recorded.
    ready, total = False, 0

    for number in range(MAX_PACKETS + 1):
        header = receive(connection, 8, eof_ok=True)
        if header is None:
            break
        require(number < MAX_PACKETS, "too many packets")
        length, command = struct.unpack("<2I", header)
        name = NAMES.get(command)
        require(name, f"unsupported vtest command {command}")
        require(length in put_lengths if command == PUT
                else length == FIXED_DWORDS.get(command, length), f"bad {name} length {length}")
        require((command == CREATE_RENDERER) != ready, f"{name} out of order")
        require(pixels is None or command not in (CREATE, GET, PUT), f"{name} after readback")
        size = length if command == CREATE_RENDERER else length * 4
        total += size
        require(size <= MAX_PAYLOAD and total <= MAX_TOTAL, f"{name} is too large")
        payload = receive(connection, size)

        if command == CREATE_RENDERER:
            require(0 < length <= 64, "bad renderer name length")
            backend.check("context_create", CONTEXT, length, payload)
            ready = True

        elif command == PING:
            pass  # v0 servers do not answer; the BUSY_WAIT that follows tells Mesa so.

        elif command in (GET_CAPS, GET_CAPS2):
            capset = 2 if command == GET_CAPS2 else 1
            caps = backend.caps(capset)
            connection.sendall(struct.pack("<2I", len(caps) + 1, capset) + caps)

        elif command == BUSY_WAIT:
            backend.finish()
            connection.sendall(struct.pack("<3I", 1, BUSY_WAIT, 0))

        elif command == CREATE:
            event = {"op": "create", **dict(zip(CREATE_FIELDS, (*struct.unpack("<10I", payload), 0)))}
            handle = event["handle"]
            require(handle and handle not in live, f"bad new handle {handle}")
            backend.create(event)
            live[handle] = event
            events.append(event)

        elif command == UNREF:
            handle, = struct.unpack("<I", payload)
            require(pixels is not None and handle in live, f"unexpected unref of handle {handle}")
            backend.unref(handle)
            del live[handle]

        elif command == SUBMIT:
            backend.submit(payload)
            if pixels is None:
                require(not any(path in payload for path in (b"/home/", b"/tmp/", b"/usr/")),
                        "command stream contains a path")
                events.append({"op": "submit", "data": payload.hex()})

        else:  # GET or PUT
            fields = dict(zip(TRANSFER_FIELDS, struct.unpack_from("<11I", payload)))
            handle, data_size = fields["handle"], fields.pop("size")
            require(handle in live, f"{name} of unknown handle {handle}")
            resource = live[handle]
            shape = tuple(resource[key] for key in ("target", "width", "height", "depth"))
            if command == PUT:
                data = payload[44:]
                require(data in pending and data_size == len(data),
                        f"PUT is not an expected upload: {fields}, size {data_size}")
                pending.remove(data)
                texture = data != uploads[0]
                whole = ((PIPE_TEXTURE_2D, texels, texels, 1) if texture
                         else (PIPE_BUFFER, data_size, 1, 1))
                box = {"level": 0, "x": 0, "y": 0, "z": 0,
                       "width": whole[1], "height": whole[2], "depth": 1}
                require(shape == whole and box.items() <= fields.items(),
                        f"PUT is not a whole resource: {fields} into {resource}")
                if strict:
                    require(fields["stride"] == data_size // whole[2]
                            and fields["layer_stride"] == 0,
                            f"PUT has unexpected strides: {fields}")
                    require(not any(event["op"] == "put" and event["handle"] == handle
                                    for event in events), f"second PUT to handle {handle}")
                if texture:
                    require(resource["format"] == FORMAT_R8G8B8A8_UNORM
                            and resource["bind"] & BIND_SAMPLER_VIEW
                            and resource["last_level"] == 0,
                            f"PUT is not to a sampled RGBA8 texture: {resource}")
                backend.transfer("write", fields, data)
                events.append({"op": "put", **fields, "data": data.hex()})
            else:
                ops = [event["op"] for event in events]
                if strict:  # Creates and uploads in any order, then one submit.
                    ops[:-1] = sorted(ops[:-1])
                expected = (["create"] * (1 + depth_buffers + len(uploads))
                            + ["put"] * len(uploads) + ["submit"])
                require(ops == expected, "unexpected commands before readback: " + ", ".join(
                    f"{event['op']} {event.get('handle', '')}".strip() for event in events))
                require(shape == (PIPE_TEXTURE_2D, WIDTH, HEIGHT, 1)
                        and resource["format"] == FORMAT_R8G8B8A8_UNORM
                        and resource["bind"] & BIND_RENDER_TARGET, "GET is not of the RGBA8 target")
                require(workload not in SUMS or resource["bind"] == BIND_RENDER_TARGET,
                        f"target is not a plain renderbuffer: {resource}")
                # Whatever was neither uploaded to nor read back must be the depth buffer.
                used = {handle, *(event["handle"] for event in events if event["op"] == "put")}
                others = [live[other] for other in live if other not in used]
                depth_buffer = {"target": PIPE_TEXTURE_2D, "format": FORMAT_S8_UINT_Z24_UNORM,
                                "bind": BIND_DEPTH_STENCIL, "width": WIDTH, "height": HEIGHT,
                                "depth": 1, "last_level": 0}
                require(len(others) == depth_buffers
                        and all(depth_buffer.items() <= other.items() for other in others),
                        f"unexpected resources without transfers: {others}")
                require(data_size == WIDTH * HEIGHT * 4 and fields == {
                    "handle": handle, "level": 0, "stride": WIDTH * 4, "layer_stride": 0,
                    "x": 0, "y": 0, "z": 0, "width": WIDTH, "height": HEIGHT, "depth": 1,
                }, f"GET is not the whole target: {fields}, size {data_size}")
                target, pixels = handle, backend.transfer("read", fields, bytes(data_size))
                connection.sendall(pixels)

    connection.close()
    require(pixels is not None, "Mesa never read the target back")
    backend.close()
    return target, pixels, events


# ---- GLES2 client ----

def render(vertices, fragment_shader, textures, listener=None, workload=None):
    """Draw one case; return (RGBA8 bottom row first, GL_RENDERER, GL_VERSION)."""
    if listener:
        listener.close()
    check_workload(workload, vertices, textures)
    sums, stencil = workload in SUMS, workload == "stencil"
    egl, gl = C.CDLL("libEGL.so.1"), C.CDLL("libGLESv2.so.2")
    pointer, integer = C.c_void_p, C.c_int
    for name, result, *arguments in (
            ("eglGetPlatformDisplay", pointer, C.c_uint, pointer, pointer),
            ("eglInitialize", C.c_uint, pointer, pointer, pointer),
            ("eglBindAPI", C.c_uint, C.c_uint),
            ("eglChooseConfig", C.c_uint, pointer, pointer, pointer, integer, pointer),
            ("eglGetConfigAttrib", C.c_uint, pointer, pointer, integer, pointer),
            ("eglCreateContext", pointer, pointer, pointer, pointer, pointer),
            ("eglMakeCurrent", C.c_uint, pointer, pointer, pointer, pointer),
            ("eglDestroyContext", C.c_uint, pointer, pointer),
            ("eglTerminate", C.c_uint, pointer)):
        function = getattr(egl, name)
        function.restype, function.argtypes = result, arguments

    def egl_call(name, *args):
        result = getattr(egl, name)(*args)
        require(result, f"{name} failed: {egl.eglGetError():#x}")
        return result

    display = egl_call("eglGetPlatformDisplay", 0x31DD, None, None)  # SURFACELESS_MESA
    egl_call("eglInitialize", display, None, None)
    egl_call("eglBindAPI", 0x30A0)  # OPENGL_ES_API
    configs, count = (pointer * 256)(), integer()
    # SURFACE_TYPE=PBUFFER_BIT, RENDERABLE_TYPE=OPENGL_ES2_BIT, NONE
    egl_call("eglChooseConfig", display, (integer * 5)(0x3033, 1, 0x3040, 4, 0x3038),
             configs, len(configs), C.byref(count))

    def config_attribute(config, attribute):
        value = integer()
        egl_call("eglGetConfigAttrib", display, config, attribute, C.byref(value))
        return value.value

    # RED, GREEN, BLUE, ALPHA, DEPTH and STENCIL_SIZE. Other cases take the first config.
    sizes = {0x3024: 8, 0x3023: 8, 0x3022: 8, 0x3021: 8, 0x3025: 24, 0x3026: 8} if stencil else {}
    config = next((config for config in configs[:count.value]
                   if all(config_attribute(config, key) == size for key, size in sizes.items())), None)
    require(config, "no suitable GLES2 EGL config")
    # CONTEXT_CLIENT_VERSION=2, NONE
    context = egl_call("eglCreateContext", display, config, None,
                       (integer * 3)(0x3098, 2, 0x3038))
    egl_call("eglMakeCurrent", display, None, None, context)

    gl.glGetString.restype = C.c_char_p
    renderer = (gl.glGetString(0x1F01) or b"").decode()
    version = (gl.glGetString(0x1F02) or b"").decode()
    print(f"GL_RENDERER={renderer} GL_VERSION={version}", file=sys.stderr)

    def generate(name):
        value = C.c_uint()
        getattr(gl, name)(1, C.byref(value))
        return value.value

    status = integer()
    program = gl.glCreateProgram()
    vertex_shader = (sum_shaders(workload)[0] if sums
                     else HIGH_VERTEX_SHADER if workload == "uniform-high"
                     else SAMPLED_VERTEX_SHADER if textures else VERTEX_SHADER)
    for kind, source in ((0x8B31, vertex_shader), (0x8B30, fragment_shader)):
        shader = gl.glCreateShader(kind)
        gl.glShaderSource(shader, 1, C.byref(C.c_char_p(source)), None)
        gl.glCompileShader(shader)
        gl.glGetShaderiv(shader, 0x8B81, C.byref(status))  # COMPILE_STATUS
        require(status.value, "shader compilation failed")
        gl.glAttachShader(program, shader)
    gl.glBindAttribLocation(program, 0, b"p")
    if textures:
        gl.glBindAttribLocation(program, 1, b"uv")
    gl.glLinkProgram(program)
    gl.glGetProgramiv(program, 0x8B82, C.byref(status))  # LINK_STATUS
    require(status.value, "program link failed")
    gl.glUseProgram(program)

    def uniform(name):
        location = gl.glGetUniformLocation(program, name.encode())
        require(location >= 0, f"no active uniform {name}")
        return location

    def upload_high(*values):
        """Upload both whole arrays, zero except element 255; [0] and [255] must be active."""
        for name, value in zip(("vertexParams", "fragmentParams"), values):
            uniform(f"{name}[255]")
            gl.glUniform4fv(uniform(f"{name}[0]"), 256, (C.c_float * 1024)(*[0] * 1020, *value))

    texture_2d, framebuffer, array_buffer = 0x0DE1, 0x8D40, 0x8892
    renderbuffer, color_attachment = 0x8D41, 0x8CE0
    rgba, unsigned_byte = 0x1908, 0x1401

    def create_texture(width, height, data):
        texture = generate("glGenTextures")
        gl.glBindTexture(texture_2d, texture)
        for parameter, value in ((0x2801, 0x2600), (0x2800, 0x2600),   # MIN/MAG_FILTER=NEAREST
                                 (0x2802, 0x812F), (0x2803, 0x812F)):  # WRAP_S/T=CLAMP_TO_EDGE
            gl.glTexParameteri(texture_2d, parameter, value)
        gl.glTexImage2D(texture_2d, 0, rgba, width, height, 0, rgba, unsigned_byte, data)
        return texture

    def attach_renderbuffer(storage, *attachments):
        buffer = generate("glGenRenderbuffers")
        gl.glBindRenderbuffer(renderbuffer, buffer)
        gl.glRenderbufferStorage(renderbuffer, storage, WIDTH, HEIGHT)
        for attachment in attachments:
            gl.glFramebufferRenderbuffer(framebuffer, attachment, renderbuffer, buffer)

    target = None if sums else create_texture(WIDTH, HEIGHT, None)
    gl.glBindFramebuffer(framebuffer, generate("glGenFramebuffers"))
    if sums:
        attach_renderbuffer(0x8058, color_attachment)  # RGBA8
    else:
        gl.glFramebufferTexture2D(framebuffer, color_attachment, texture_2d, target, 0)
    if stencil:
        # DEPTH24_STENCIL8 as DEPTH_ATTACHMENT and STENCIL_ATTACHMENT
        attach_renderbuffer(0x88F0, 0x8D00, 0x8D20)
        for parameter, bits in ((0x8D54, 24), (0x8D55, 8)):  # RENDERBUFFER_DEPTH/STENCIL_SIZE
            gl.glGetRenderbufferParameteriv(renderbuffer, parameter, C.byref(status))
            require(status.value == bits, f"renderbuffer has {status.value} bits, expected {bits}")
    require(gl.glCheckFramebufferStatus(framebuffer) == 0x8CD5, "framebuffer incomplete")
    texels = 1 if sums else TEXELS
    sampled = [create_texture(texels, texels, data) for data in textures]

    gl.glViewport(0, 0, WIDTH, HEIGHT)
    gl.glDisable(0x0BD0)  # DITHER
    gl.glClearColor(*map(C.c_float, (0, 0, 1, 1)))
    if stencil:
        gl.glClearStencil(0)
    gl.glClear(0x4400 if stencil else 0x4000)  # COLOR_BUFFER_BIT=0x4000, STENCIL_BUFFER_BIT=0x400
    gl.glBindBuffer(array_buffer, generate("glGenBuffers"))
    gl.glBufferData(array_buffer, C.c_ssize_t(len(vertices)), vertices, 0x88E4)  # STATIC_DRAW
    gl.glEnableVertexAttribArray(0)
    gl.glVertexAttribPointer(0, 4, 0x1406, 0, 32 if textures else 16, None)  # FLOAT
    if textures:
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 4, 0x1406, 0, 32, pointer(16))
    if sums:
        for unit, texture in enumerate(sampled):
            gl.glUniform1i(uniform(SAMPLERS[unit]), unit)
            gl.glActiveTexture(0x84C0 + unit)  # TEXTURE0 + unit
            gl.glBindTexture(texture_2d, texture)
        if workload in HIGH:
            upload_high(*COMBINED_PARAMS)
        gl.glDrawArrays(4, 0, 3)  # TRIANGLES
    elif workload == "uniform":
        tint = uniform("tint")
        for first, color in ((0, RED), (6, GREEN)):
            gl.glUniform4f(tint, *(C.c_float(channel / 255) for channel in color))
            gl.glDrawArrays(4, first, 6)  # TRIANGLES
    elif workload == "uniform-high":
        for first, *values in HIGH_DRAWS:
            upload_high(*values)
            gl.glDrawArrays(4, first, 6)  # TRIANGLES
    elif stencil:
        never, equal, keep, replace = 0x0200, 0x0202, 0x1E00, 0x1E01
        gl.glEnable(0x0B90)  # STENCIL_TEST
        gl.glStencilMask(15)  # The first draw stores 0xA5 & 15 = 5 and no color.
        gl.glStencilFunc(never, 0xA5, 0x3F)
        gl.glStencilOp(replace, keep, keep)
        gl.glDrawArrays(4, 0, 3)  # TRIANGLES
        gl.glStencilMask(0)
        gl.glStencilFunc(equal, 5, 0xFF)
        gl.glStencilOp(keep, keep, keep)
        gl.glDrawArrays(4, 3, 3)
    elif textures:
        gl.glUniform1i(uniform("image"), 0)
        background, window = sampled
        gl.glDisable(0x0BE2)  # BLEND
        gl.glBindTexture(texture_2d, background)
        gl.glDrawArrays(4, 0, 6)  # TRIANGLES
        gl.glBindTexture(texture_2d, window)
        if workload == "window-swizzle":
            gl.glTexParameteri(texture_2d, 0x8E42, 0x1905)  # SWIZZLE_R = BLUE
            gl.glTexParameteri(texture_2d, 0x8E44, 0x1903)  # SWIZZLE_B = RED
        gl.glEnable(0x0BE2)
        gl.glBlendFunc(1, 0x0303)  # ONE, ONE_MINUS_SRC_ALPHA
        gl.glDrawArrays(4, 6, 6)
    else:
        gl.glDrawArrays(4, 0, 3)  # TRIANGLES
    pixels = C.create_string_buffer(WIDTH * HEIGHT * 4)
    gl.glReadPixels(0, 0, WIDTH, HEIGHT, rgba, unsigned_byte, pixels)
    error = gl.glGetError()
    require(error == 0, f"GL error {error:#x}")

    egl_call("eglMakeCurrent", display, None, None, None)
    egl_call("eglDestroyContext", display, context)
    egl_call("eglTerminate", display)
    return pixels.raw, renderer, version


# ---- process control ----

def child(result, driver, socket_path, function, args):
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(TIMEOUT)  # Bounds hangs inside native code too.
    os.environ.clear()
    os.environ.update({
        "LC_ALL": "C",
        "EGL_PLATFORM": "surfaceless",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "GALLIUM_DRIVER": driver,
        "MESA_SHADER_CACHE_DISABLE": "true",
        "LP_NUM_THREADS": "1",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
    })
    if socket_path:
        os.environ["VTEST_SOCKET_NAME"] = socket_path
    result.send(function(*args))


def start(children, name, driver, function, *args, socket_path=None):
    receiver, sender = FORK.Pipe(duplex=False)
    process = FORK.Process(name=name, target=child,
                           args=(sender, driver, socket_path, function, args))
    process.start()
    children.append(process)
    sender.close()
    return process, receiver


def finish(process, receiver):
    require(receiver.poll(TIMEOUT + 5), f"{process.name} timed out")
    try:
        result = receiver.recv()
    except EOFError:
        raise RuntimeError(f"{process.name} failed; see stderr above") from None
    process.join(5)
    require(process.exitcode == 0, f"{process.name} exit code {process.exitcode}")
    return result


def capture(vertices, fragment_shader, color, textures=(), workload=None):
    """Render one case in fresh processes; return its checked JSON document."""
    children = []
    try:
        with tempfile.TemporaryDirectory(prefix="virgl-capture-", dir="/tmp") as directory:
            path = os.path.join(directory, "vtest.sock")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(path)
                listener.listen(1)
                # The client starts first, so the server knows which PID to accept.
                client = start(children, "virgl client", "virpipe", render, vertices,
                               fragment_shader, textures, listener, workload, socket_path=path)
                server = start(children, "vtest server", "llvmpipe", serve,
                               (vertices, *textures), listener, client[0].pid, workload)
            rgba, renderer, version = finish(*client)
            target, host_rgba, events = finish(*server)
        baseline, baseline_renderer, baseline_version = finish(
            *start(children, "llvmpipe baseline", "llvmpipe", render, vertices, fragment_shader,
                   textures, None, workload))
    finally:
        for process in children:
            if process.is_alive():
                process.kill()
            process.join()

    require(renderer.startswith("virgl") and "llvmpipe" in renderer.lower(),
            f"client is not virgl on llvmpipe: {renderer}")
    require(baseline_renderer.startswith("llvmpipe"),
            f"baseline is not llvmpipe: {baseline_renderer}")
    # Any Mesa will do, but both renders must use the same one.
    mesa = version.partition("Mesa ")[2]
    require(mesa and mesa == baseline_version.partition("Mesa ")[2],
            f"Mesa versions missing or different: {version} / {baseline_version}")
    require(rgba == host_rgba, "glReadPixels differs from the host target")
    require(rgba == baseline, "virgl differs from llvmpipe")
    if workload in HIGH:
        check_uniform_high(events)
    pixels = [rgba[i:i + 4] for i in range(0, len(rgba), 4)]
    if textures or workload in HALVES:
        if workload == "window-swizzle":
            overlay = bytearray(textures[1])
            overlay[::4], overlay[2::4] = overlay[2::4], overlay[::4]
            textures = textures[0], bytes(overlay)
        image = (color * (WIDTH * HEIGHT) if workload in SUMS
                 else (RED * 16 + GREEN * 16) * HEIGHT if workload in HALVES
                 else composite(*textures))
        for i, pixel in enumerate(pixels):
            wanted = image[4 * i:4 * i + 4]
            require(pixel == wanted, f"pixel ({i % WIDTH},{i // WIDTH}) is {pixel.hex()}, "
                                     f"expected {wanted.hex()}")
    else:
        require(set(pixels) == {color, BLUE}, f"image is not a {color.hex()} triangle on blue")
        require(pixels.count(color) == TRIANGLE_PIXELS,
                f"triangle covers {pixels.count(color)} pixels, expected {TRIANGLE_PIXELS}")

    return {
        "width": WIDTH,
        "height": HEIGHT,
        "target": target,
        "events": events,
        "rgba": rgba.hex(),
        "provenance": {
            "generator": "tests/virgl-input/capture.py",
            "vtest_protocol": 0,
            "renderer": renderer,
            "version": version,
            "baseline_renderer": baseline_renderer,
            "baseline_version": baseline_version,
        },
    }


def check_window_pair(documents):
    """Require the window cases to differ only in the window texture's bytes and the image."""
    first, second = documents["window.json"], documents["window-alt.json"]
    old, new = (CASES[name][3][1].hex() for name in ("window.json", "window-alt.json"))
    events = [{**event, "data": new} if event["op"] == "put" and event["data"] == old else event
              for event in first["events"]]
    require(len(events) == len(second["events"]), "window cases have different event counts")
    differing = [i for i, pair in enumerate(zip(events, second["events"])) if pair[0] != pair[1]]
    require(not differing, f"window cases also differ in events {differing}")
    require({**first, "events": None, "rgba": None} == {**second, "events": None, "rgba": None},
            "window cases have different metadata")


def write(path, text):
    """Replace path atomically; a symlink there is replaced, not followed."""
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with open(descriptor, "w", encoding="utf-8") as file:
            os.fchmod(descriptor, 0o644)
            file.write(text)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def main():
    require(len(sys.argv) == 1, "this program takes no arguments")
    require(sys.platform == "linux" and sys.byteorder == "little", "needs little-endian Linux")
    require(not any(os.environ.get(name) for name in ("LD_PRELOAD", "LD_LIBRARY_PATH")),
            "unset LD_PRELOAD and LD_LIBRARY_PATH to use the installed libraries")

    documents = {}
    for name, arguments in CASES.items():
        print(f"== {name}", file=sys.stderr)
        documents[name] = capture(*arguments)
    check_window_pair(documents)
    require(documents["stencil.json"]["rgba"] == documents["triangle.json"]["rgba"],
            "stencil image differs from the triangle image")
    for name, document in documents.items():
        write(Path(__file__).resolve().with_name(name), json.dumps(document, indent=1) + "\n")
        print(f"wrote {name}: {len(document['events'])} events, target {document['target']}",
              file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        sys.exit(f"capture failed: {error}")
