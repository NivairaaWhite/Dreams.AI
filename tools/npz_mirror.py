"""Python mirror of crates/dreams-core/src/npz.rs (same byte-level steps), checked against real numpy in both directions."""
import io, struct, sys, zlib
import numpy as np

def crc32(b): return zlib.crc32(b) & 0xFFFFFFFF

def encode_npy(a):
    descr = {np.dtype("<f4"): "<f4", np.dtype("<f8"): "<f8", np.dtype("<i8"): "<i8", np.dtype("<i4"): "<i4", np.dtype("u1"): "|u1"}[a.dtype]
    shape = "()" if a.ndim == 0 else f"({a.shape[0]},)" if a.ndim == 1 else "(" + ", ".join(map(str, a.shape)) + ")"
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}"
    unpadded = 10 + len(header) + 1
    header += " " * ((64 - unpadded % 64) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode() + a.astype(a.dtype.newbyteorder("<")).tobytes()

def encode_npz(arrays):
    out, central = bytearray(), bytearray()
    for name, arr in arrays:
        fname = (name + ".npy").encode(); data = encode_npy(arr); crc = crc32(data); off = len(out)
        out += struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, 0x21, crc, len(data), len(data), len(fname), 0) + fname + data
        central += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, 0, 0, 0x21, crc, len(data), len(data), len(fname), 0, 0, 0, 0, 0, off) + fname
    cd_off, cd_len = len(out), len(central)
    out += central + struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(arrays), len(arrays), cd_len, cd_off, 0)
    return bytes(out)

def parse_npy(b):
    assert b[:6] == b"\x93NUMPY"
    major = b[6]
    hlen, start = (struct.unpack_from("<H", b, 8)[0], 10) if major == 1 else (struct.unpack_from("<I", b, 8)[0], 12)
    header = b[start:start + hlen].decode()
    i = header.index("'descr'"); rest = header[i + 7:]; q1 = rest.index("'"); rest2 = rest[q1 + 1:]; descr = rest2[:rest2.index("'")]
    assert "'fortran_order':True" not in header.replace(" ", "")
    j = header.index("'shape'"); r = header[j:]; o = r.index("("); c = r.index(")", o)
    shape = [int(p) for p in r[o + 1:c].split(",") if p.strip()]
    count = int(np.prod(shape)) if shape else 1
    d = descr.lstrip("<=|")
    dt = {"f4": "<f4", "f8": "<f8", "i8": "<i8", "i4": "<i4", "u1": "u1", "b1": "u1"}[d]
    body = b[start + hlen:]
    return np.frombuffer(body, dtype=dt, count=count).reshape(shape)

def decode_npz(buf):
    lowest = max(0, len(buf) - 22 - 65535); e = len(buf) - 22
    while buf[e:e + 4] != b"\x50\x4b\x05\x06":
        assert e != lowest; e -= 1
    entries = struct.unpack_from("<H", buf, e + 10)[0]; cd_off = struct.unpack_from("<I", buf, e + 16)[0]
    p, out = cd_off, []
    for _ in range(entries):
        assert struct.unpack_from("<I", buf, p)[0] == 0x02014B50
        method = struct.unpack_from("<H", buf, p + 10)[0]; csize, usize = struct.unpack_from("<II", buf, p + 20)
        nlen, elen, clen = struct.unpack_from("<HHH", buf, p + 28); lho = struct.unpack_from("<I", buf, p + 42)[0]
        name = buf[p + 46:p + 46 + nlen].decode()
        assert 0xFFFFFFFF not in (csize, usize, lho), "zip64 central entry (handled in Rust via the extra field)"
        p += 46 + nlen + elen + clen
        assert method == 0
        assert struct.unpack_from("<I", buf, lho)[0] == 0x04034B50
        ln, le = struct.unpack_from("<HH", buf, lho + 26); s = lho + 30 + ln + le
        out.append((name[:-4], parse_npy(buf[s:s + csize])))
    return out

if __name__ == "__main__":
    # 1. numpy -> mirror reader (includes the zip64 local-header extra numpy writes)
    for path in ("fixtures/model_tiny.npz", "fixtures/model_moe.npz", "fixtures/model_untied.npz"):
        ref = np.load(path); got = dict(decode_npz(open(path, "rb").read()))
        assert set(ref.files) == set(got), (path, set(ref.files) ^ set(got))
        for k in ref.files:
            assert ref[k].shape == got[k].shape and np.array_equal(ref[k], got[k]), k
        print("reader ok:", path, len(got), "arrays")
    # 2. mirror writer -> numpy reader
    arrays = [("p.w", np.arange(6, dtype="<f4").reshape(2, 3)), ("p.b", np.array([.1, .2, .3], dtype="<f4")), ("opt.t", np.array([42], dtype="<i8")),
              ("__meta__", np.frombuffer(b'{"a":1}', np.uint8)), ("s", np.array(2.5, dtype="<f8")), ("big", np.random.default_rng(0).standard_normal((37, 11)).astype("<f4"))]
    z = np.load(io.BytesIO(encode_npz(arrays)))
    for k, a in arrays:
        assert np.array_equal(z[k], a) and z[k].dtype == a.dtype, k
    # and back through the mirror reader
    for (k, a), (k2, b) in zip(arrays, decode_npz(encode_npz(arrays))):
        assert k == k2 and np.array_equal(a, b)
    print("writer ok: numpy.load reads what the Rust byte layout produces")
