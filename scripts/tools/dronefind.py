"""Find low-flight drone photo sets of natural ground by the photos' own metadata, without downloading them.

    python dronefind.py search [--out DIR]                       # repositories -> candidates.json
    python dronefind.py peek [--out DIR] [--minutes M] [--only KEY ...]   # photo metadata -> peeks.json
    python dronefind.py page [--out DIR]                         # index.html: world kit gallery
    python dronefind.py all [--out DIR] [--minutes M]
    python dronefind.py url URL [URL ...]                        # one zip or photo folder page, printed

DIR defaults to /mnt/d/bozkir-data/search/dronefind, or $DRONEFIND_OUT.

search    Zenodo, Dryad, Figshare, PANGAEA, Mendeley Data, OSF (SHARE index),
          B2FIND, USGS ScienceBase and the OpenDroneMap forum, queried with the
          CATALOGUE's material words x QUERY_DRONE and DOMAIN_TERMS x DRONE_TERMS;
          the OpenTopography Community Dataspace catalogue is filtered by the
          same words; the OpenDroneMap sample datasets are all kept. Sources run
          in parallel; a refusing source is reported, not retried around.
peek      Per set, only HTTP range reads: zip central directories (stored inner
          zips too), then the first 64 KB of up to 40 photos spread over the
          largest folders: EXIF (model, focal length, 35 mm focal, image size,
          exposure, time, GPS), DJI XMP (RelativeAltitude, GimbalPitchDegree)
          and the embedded preview. Six previews of the largest flight get
          SegFormer class shares and a shadow measure. Sets are read in order of
          keyword relevance until --minutes runs out; reads are cached.
page      The gates and ranking (run here, so rules change without reading again):
          a gallery by biome -> material -> light, a world kit summary of the
          materials found per biome and light class with the gaps, then near
          misses with the one rule they failed.

A flight is one folder, split where the camera, the day, or the time between
consecutive sampled photos (FLIGHT_GAP_S) changes. Gates: detail <= MAX_MM_PX;
>= MIN_PHOTOS RGB photos; >= MIN_SLANTED pitched SLANT_DEG, or nadir only at
<= NADIR_MM_PX ("mid-distance only"); SegFormer natural ground >= MIN_NATURAL,
water <= MAX_WATER, built <= MAX_BUILT. Rejected outright: machine-learning
folders (train/val/test, labels, ...), thermal or multispectral cameras, photos
without camera EXIF. Height is informational (DJI RelativeAltitude: above the
take-off point). The desert (ODM COPR, ~8.5 mm/px) tiled.

Needs numpy, Pillow; SegFormer needs torch and transformers (clipminer's model).
"""
import argparse
import concurrent.futures as cf
import hashlib
import html
import io
import json
import math
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clipminer import SEGFORMER  # noqa: E402

OUT = Path(os.environ.get("DRONEFIND_OUT", "/mnt/d/bozkir-data/search/dronefind"))
UA = "bozkir-dronefind/1.0 (dataset metadata survey; HTTP range reads only)"

# biome -> material -> keywords (title and description); the first two are also search words
CATALOGUE = {
    "arid": {"sand dunes": ["sand dune", "dune field", "aeolian"],
             "desert pavement": ["desert pavement", "gravel plain", "hamada"],
             "dry mud / playa": ["playa", "mud crack", "desiccation crack", "dry lake"],
             "badlands clay": ["badlands", "badland"],
             "slickrock": ["slickrock", "sandstone outcrop", "red rock"]},
    "grass/steppe": {"dry steppe grass": ["steppe", "dry grassland", "prairie", "rangeland", "savanna"],
                     "green meadow": ["meadow", "grassland", "pasture"],
                     "grass with stones": ["stony grassland", "rocky grassland"],
                     "heath/moorland": ["moorland", "heath", "peatland", "bog"],
                     "dune grass": ["dune grass", "foredune", "marram"]},
    "mountain": {"scree/talus": ["scree", "talus"],
                 "bare rock": ["rock outcrop", "bedrock", "rock slab", "cliff"],
                 "moraine/boulders": ["moraine", "boulder field", "blockfield", "boulder"],
                 "alpine meadow": ["alpine meadow", "alpine grassland", "tundra"],
                 "snow/firn": ["snow cover", "firn", "snow"]},
    "river/wetland": {"gravel bar": ["gravel bar", "gravel-bed", "braided river", "photosieving"],
                      "sand bar/silt": ["sandbar", "point bar", "sand bar"],
                      "mud flat": ["mudflat", "tidal flat", "mud flat"],
                      "marsh edge/reeds": ["salt marsh", "reed", "marsh", "wetland"],
                      "mossy bank": ["riverbank", "streambank", "bank erosion", "river bank"]},
    "coast": {"beach sand": ["sandy beach", "beach profile", "beach"],
              "cobble beach": ["cobble beach", "gravel beach", "shingle"],
              "rocky shore": ["rocky shore", "shore platform", "rocky coast"]},
    "volcanic": {"lava field": ["lava flow", "lava field", "lava"],
                 "cinder/ash": ["tephra", "cinder", "scoria", "volcanic ash"]},
    "forest": {"forest floor": ["forest floor", "leaf litter", "understory", "under canopy", "moss"]},
    "rural": {"dirt track": ["dirt road", "unpaved road", "dirt track"],
              "fallow/ploughed": ["ploughed", "tillage", "bare soil", "fallow"]},
}
DRONE_TERMS = ["UAV", "drone", "SfM", "photogrammetry", "DJI", "low-altitude"]
QUERY_DRONE = ["UAV", "drone"]      # material words go with these two only, to keep the search near 3 min
DOMAIN_TERMS = ["grain size", "photosieving", "microtopography", "surface roughness", "erosion plot",
                "dune migration", "rockfall", "landslide scarp", "bank erosion", "vegetation cover", "biocrust",
                "lava morphology", "beach profile", "moraine", "periglacial"]
PER_QUERY = 20

# sets already in hand
SKIP_KEYS = {"zenodo:6415047", "dryad:doi:10.5061/dryad.wh70rxwwx", "odm:odm_data_monterey_road_bend",
             "opentopo:OTDS.102020.26913.1"}
SKIP_TITLE = re.compile(r"zig ?zag|rogue river|\bskye\b|monterey road bend|poudre river", re.I)
# biome, material, light class of the captures in hand, for the world kit summary
HAVE = [("arid", "sand dunes", "BRIGHT CLOUD", "desert (ODM COPR)"),
        ("river/wetland", "gravel bar", "OVERCAST", "gravel L2 (Mair)"),
        ("river/wetland", "gravel bar", "SUN", "gravel K1 (Mair)"),
        ("river/wetland", "gravel bar", "BRIGHT CLOUD", "gravel S9 (Mair)"),
        ("river/wetland", "mossy bank", "OVERCAST", "Poudre River bank (OT)"),
        ("rural", "dirt track", "BRIGHT CLOUD", "Monterey road bend (ODM)")]

# gates
MAX_MM_PX = 10.0
NADIR_MM_PX = 6.0
MIN_PHOTOS = 60
MIN_SLANTED = 0.20
SLANT_DEG = (-75.0, -30.0)
MIN_NATURAL = 0.60
MAX_WATER = 0.25
MAX_BUILT = 0.10
LICENCE_RANK = [(re.compile(r"cc0|public domain|cc[- ]by(?![- ](sa|nc|nd))|cc-by-4|attribution 4", re.I), 0),
                (re.compile(r"sa\b|share", re.I), 1), (re.compile(r"nc|nd", re.I), 3)]

SAMPLE = 40
HEAD = 65536
FLIGHT_GAP_S = 20 * 60
THUMBS = 6
PHOTO = re.compile(r"\.(jpe?g)$", re.I)
RAW = re.compile(r"\.(tiff?|dng|cr2|nef|arw|raw)$", re.I)
ZIP = re.compile(r"\.zip$", re.I)
OTHER_ARCHIVE = re.compile(r"\.(7z|rar|tar|tgz|tar\.gz|tar\.bz2|gz)$", re.I)
ML_FOLDER = re.compile(r"(^|[/_ -])(train|training|val|valid|validation|test|labels?|annotations?|crops?|"
                       r"masks?|yolo\w*|patches|tiles)([/_ -]|$)", re.I)
NOT_RGB = re.compile(r"thermal|flir|micasense|rededge|altum|sequoia|multispec|ms600|XT2|FC6360|_T$|\bIR\b|NIR", re.I)
NOT_RGB_FILE = re.compile(r"_(T|MS|NIR|RE|G|R)\.jpe?g$|_[1-5]\.jpe?g$", re.I)   # H20T thermal, band files

# sensor width in mm by EXIF model; otherwise from the 35 mm focal length or FocalPlaneXResolution
SENSOR_MM = {"FC6310": 13.2, "FC6310S": 13.2, "FC6310R": 13.2, "FC6510": 13.2, "FC6520": 17.3, "FC6540": 23.5,
             "FC220": 6.17, "FC330": 6.17, "FC300X": 6.17, "FC300S": 6.17, "FC300C": 6.17, "FC350": 6.17,
             "FC550": 17.3, "FC1102": 6.17, "FC2103": 6.17, "FC2204": 6.17, "FC7203": 6.17, "FC2403": 6.17,
             "FC3170": 6.4, "FC3411": 13.2, "FC3582": 9.6, "FC3682": 9.6, "FC8482": 9.6, "L1D-20C": 13.2,
             "L2D-20C": 17.3, "M3E": 17.3, "M3M": 17.3, "ZENMUSEP1": 35.9, "ZH20T": 6.17}

# ADE20K class names grouped for the content gates; the natural classes also hint the material
NATURAL = {"sand": {"sand"}, "earth": {"earth", "land", "dirt track", "field"}, "rock": {"rock", "mountain", "hill"},
           "grass": {"grass", "plant"}, "snow": {"snow"}}
WATER = {"water", "sea", "river", "lake", "waterfall"}
BUILT = {"road", "building", "car", "person", "fence", "pole", "house", "sidewalk", "truck", "bus", "van",
         "skyscraper", "bridge", "railing"}
TREE = {"tree", "palm"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- HTTP

GAP = {"zenodo.org": 1.0, "api.figshare.com": 1.0, "ndownloader.figshare.com": 2.0, "datadryad.org": 1.0,
       "api.github.com": 1.0, "www.pangaea.de": 1.0, "doi.pangaea.de": 1.0, "data.mendeley.com": 1.0,
       "share.osf.io": 1.0, "api.osf.io": 0.5, "b2find.eudat.eu": 1.0, "community.opendronemap.org": 1.0,
       "www.sciencebase.gov": 1.0}


class Http:
    """Polite GETs and range reads: a gap per host, backoff on 429/5xx, JSON and ranges cached on disk.
    URLs in `redirects` are resolved to their storage URL before a read (figshare's ndownloader
    rate-limits ranges); the cache keys keep the original URL, since resolved ones expire."""

    def __init__(self, cache):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.next_at = {}
        self.resolved = {}
        self.redirects = set()

    def _wait(self, url):
        host = urllib.parse.urlparse(url).netloc
        with self.lock:
            now = time.time()
            at = max(now, self.next_at.get(host, 0.0))
            self.next_at[host] = at + GAP.get(host, 0.3)
        time.sleep(max(0.0, at - now))

    def _open(self, url, data=None, headers=None, tries=5):
        for k in range(tries):
            self._wait(url)
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, **(headers or {})})
            try:
                return urllib.request.urlopen(req, timeout=120)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                    raise
                time.sleep(int(e.headers.get("Retry-After") or 0) or 5 * 2 ** k)
            except (urllib.error.URLError, TimeoutError):
                if k == tries - 1:
                    raise
                time.sleep(5 * 2 ** k)

    def _cached(self, key, make, binary=False):
        f = self.cache / hashlib.sha1(key.encode()).hexdigest()
        if f.exists():
            return f.read_bytes() if binary else f.read_text(encoding="utf-8")
        v = make()
        if binary:
            f.write_bytes(v)
        else:
            f.write_text(v, encoding="utf-8")
        return v

    def _real(self, url):
        if url in self.redirects and url not in self.resolved:
            with self._open(url, headers={"Range": "bytes=0-0"}) as r:
                self.resolved[url] = r.geturl()
        return self.resolved.get(url, url)

    def text(self, url, data=None, headers=None):
        def make():
            with self._open(url, data, headers) as r:
                return r.read().decode("utf-8", "replace")
        return self._cached(f"GET {url} {data!r}", make)

    def json(self, url, data=None, headers=None):
        if isinstance(data, dict):
            data, headers = json.dumps(data).encode(), {"Content-Type": "application/json", **(headers or {})}
        return json.loads(self.text(url, data, {"Accept": "application/json", **(headers or {})}))

    def size(self, url):
        def make():
            with self._open(self._real(url), headers={"Range": "bytes=0-0"}) as r:
                cr = r.headers.get("Content-Range")
                if r.status != 206 or not cr:
                    raise RuntimeError("host ignores Range")
                return cr.split("/")[-1]
        return int(self._cached(f"SIZE {url}", make))

    def range(self, url, a, b):
        """Bytes a..b; never reads past b, so a host ignoring Range costs one short read, not a download."""
        def make():
            with self._open(self._real(url), headers={"Range": f"bytes={a}-{b}"}) as r:
                if r.status != 206 and a > 0:
                    raise RuntimeError("host ignores Range")
                return r.read(b - a + 1)
        return self._cached(f"RANGE {url} {a} {b}", make, binary=True)


# ---------------------------------------------------------------- remote zips

def _central(cd, base=0):
    out, p = {}, 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csize, usize, nlen, elen, clen = struct.unpack("<IIHHH", cd[p + 20:p + 34])
        off, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra, q = cd[p + 46 + nlen:p + 46 + nlen + elen], 0
        while q + 4 <= len(extra):                     # zip64 extra field: sizes and offset
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hlen // 8), extra[q + 4:q + 4 + hlen]))
                if usize == 0xFFFFFFFF:
                    usize = vals.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = vals.pop(0)
                if off == 0xFFFFFFFF:
                    off = vals.pop(0)
            q += 4 + hlen
        out[name] = (method, csize, usize, base + off)
        p += 46 + nlen + elen + clen
    return out


def zip_directory(http, url, base=0, size=None):
    """{name: (method, compressed size, size, local header offset)} of a remote zip, or of a stored zip
    inside one (`base`, `size`: its data's place in the outer file)."""
    size = http.size(url) if size is None else size
    tail = http.range(url, base + max(0, size - 65536 - 22), base + size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("no zip end record")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    j = tail.rfind(b"PK\x06\x06")
    if cd_off == 0xFFFFFFFF and j >= 0:
        cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
    return _central(http.range(url, base + cd_off, base + cd_off + cd_size - 1), base)


def member_data(http, url, entry):
    """Where a member's data starts in the remote file."""
    off = entry[3]
    h = http.range(url, off, off + 29)
    nlen, elen = struct.unpack("<HH", h[26:30])
    return off + 30 + nlen + elen


def member_head(http, url, entry, n):
    method, csize = entry[0], entry[1]
    if method not in (0, 8):
        raise RuntimeError(f"zip method {method}")    # 9 = Deflate64
    start = member_data(http, url, entry)
    raw = http.range(url, start, start + min(csize, n) - 1)
    return raw if method == 0 else zlib.decompressobj(-15).decompress(raw)


# ---------------------------------------------------------------- photo metadata

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _xmp(text, key):
    m = re.search(key + r'(?:="|>|=)\s*([-+]?\d+(?:\.\d+)?)', text)
    return float(m.group(1)) if m else None


def jpeg_meta(b):
    """EXIF, DJI XMP, image size and the largest embedded preview from the first bytes of a JPEG."""
    if b[:2] != b"\xff\xd8":
        return None
    m, p, exif, xmp = {}, 2, None, ""
    while p + 4 <= len(b) and b[p] == 0xFF:
        mk = b[p + 1]
        if mk == 0xD8 or 0xD0 <= mk <= 0xD7 or mk == 0x01:
            p += 2
            continue
        ln, = struct.unpack(">H", b[p + 2:p + 4])
        seg = b[p + 4:p + 2 + ln]
        if mk == 0xE1 and seg[:6] == b"Exif\0\0":
            exif = seg[6:]
        elif mk == 0xE1 and seg.startswith(b"http://ns.adobe.com/xap/1.0/"):
            xmp += seg.decode("latin-1")
        elif mk in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            m["h"], m["w"] = struct.unpack(">HH", seg[1:5])
        elif mk == 0xDA:
            break
        p += 2 + ln
    if not xmp:                                        # XMP outside APP1 (or past a long EXIF)
        xmp = b.decode("latin-1")
    if exif:
        e = Image.Exif()
        e.load(exif)
        x, g = e.get_ifd(0x8769), e.get_ifd(0x8825)
        m.update(make=str(e.get(271) or "").strip("\0 "), model=str(e.get(272) or "").strip("\0 "),
                 focal=_num(x.get(37386)), f35=_num(x.get(41989)), fnum=_num(x.get(33437)),
                 exposure=_num(x.get(33434)), iso=_num(x.get(34855)), time=x.get(36867) or e.get(306),
                 fpx=_num(x.get(41486)), fpu=x.get(41488))
        m.setdefault("w", x.get(40962))
        m.setdefault("h", x.get(40963))
        if g.get(2) and g.get(4):
            dms = lambda v: sum(_num(c) / 60 ** i for i, c in enumerate(v))
            m["lat"] = dms(g[2]) * (-1 if g.get(1) == "S" else 1)
            m["lon"] = dms(g[4]) * (-1 if g.get(3) == "W" else 1)
    m["rel_alt"] = _xmp(xmp, "RelativeAltitude")
    m["pitch"] = _xmp(xmp, "GimbalPitchDegree")
    best = None
    for s in [k.start() for k in re.finditer(b"\xff\xd8\xff", b) if k.start() > 0]:
        e = b.find(b"\xff\xd9", s + 2)
        if e < 0:
            continue
        try:
            im = Image.open(io.BytesIO(b[s:e + 2]))
            im.load()
        except Exception:
            continue
        if best is None or im.width > best.width:
            best = im.convert("RGB")
    m["preview"] = best
    return m


def sensor_mm(m):
    model = re.sub(r"[\s_]", "", (m.get("model") or "")).upper()
    if model in SENSOR_MM:
        return SENSOR_MM[model]
    w, h = m.get("w"), m.get("h")
    if m.get("f35") and m.get("focal") and w and h:   # by the diagonal, as the 35 mm equivalent is defined
        return 43.27 * m["focal"] / m["f35"] * w / math.hypot(w, h)
    unit = {2: 25.4, 3: 10.0, 4: 1.0}.get(m.get("fpu"))
    if m.get("fpx") and unit and w:
        return w / m["fpx"] * unit
    return None


def mm_per_px(m, height):
    s = sensor_mm(m)
    if not (s and m.get("focal") and m.get("w") and height):
        return None
    return height * 1000.0 * s / (m["focal"] * m["w"])


def ev100(m):
    if not (m.get("fnum") and m.get("exposure") and m.get("iso")):
        return None
    return math.log2(m["fnum"] ** 2 / m["exposure"]) - math.log2(m["iso"] / 100.0)


def light_class(ev, dark):
    """SUN / BRIGHT CLOUD / OVERCAST from the exposure value and the share of shadow pixels in the
    previews (luminance under 0.4 x the median). On the Mair captures: K1 sunny EV 15.0, L2 overcast 14.3."""
    if ev is None and dark is None:
        return "?"
    if (dark is not None and dark >= 0.08 and (ev or 13.0) >= 13.0) or (ev or 0) >= 14.8:
        return "SUN"
    if (ev is not None and ev < 12.0) or (dark is not None and dark < 0.03):
        return "OVERCAST"
    return "BRIGHT CLOUD"


def seconds(t):
    try:
        return time.mktime(time.strptime(str(t).strip("\0 "), "%Y:%m:%d %H:%M:%S"))
    except ValueError:
        return None


# ---------------------------------------------------------------- sources

def material_words():
    return [w for mats in CATALOGUE.values() for kws in mats.values() for w in kws[:2]]


SEARCH_S = 240.0               # per source; queries left when it runs out are counted in the report
LEFT = {}


def timed(name, items):
    """`items` until the source's SEARCH_S is spent; how many were left goes to LEFT[name]."""
    t0 = time.time()
    items = list(items)
    for i, x in enumerate(items):
        if time.time() - t0 > SEARCH_S:
            LEFT[name] = (len(items) - i, len(items))
            return
        yield x


def queries():
    """(words, drone term) pairs: material words with QUERY_DRONE, domain terms with every DRONE_TERM."""
    return ([(w, d) for w in material_words() for d in QUERY_DRONE]
            + [(w, d) for w in DOMAIN_TERMS for d in DRONE_TERMS])


def _strip(t):
    return html.unescape(re.sub(r"<[^>]+>", " ", t or "")).strip()


def src_zenodo(http):
    out = {}
    for w, d in timed("zenodo", queries()):                             # Zenodo drops quoted phrases inside AND
        q = " AND ".join(w.replace("-", " ").split() + [d.replace("-", " ")])
        res = http.json(f"https://zenodo.org/api/records?q={urllib.parse.quote(q)}&size={PER_QUERY}")
        for h in res["hits"]["hits"]:
            md = h["metadata"]
            out[f"zenodo:{h['id']}"] = {
                "source": "Zenodo", "title": md.get("title", ""), "url": f"https://zenodo.org/records/{h['id']}",
                "licence": (md.get("license") or {}).get("id", ""), "id": h["id"],
                "desc": _strip(md.get("description"))[:1500],
                "files": [{"name": f["key"], "size": f.get("size"), "url": f["links"]["self"]}
                          for f in h.get("files", [])]}
    return out


def files_zenodo(http, c):
    if c["files"]:
        return c["files"]
    d = http.json(f"https://zenodo.org/api/records/{c['id']}/files")
    return [{"name": f["key"], "size": f.get("size"), "url": f["links"]["content"]} for f in d.get("entries", [])]


def src_dryad(http):
    out = {}
    for w, d in timed("dryad", queries()):
        res = http.json(f"https://datadryad.org/api/v2/search?q={urllib.parse.quote(f'{w} {d}')}&per_page={PER_QUERY}")
        for x in res.get("_embedded", {}).get("stash:datasets", []):
            out[f"dryad:{x['identifier']}"] = {
                "source": "Dryad", "title": x.get("title", ""), "licence": x.get("license", ""),
                "url": f"https://datadryad.org/dataset/{x['identifier']}", "desc": _strip(x.get("abstract"))[:1500],
                "version": (x.get("_links", {}).get("stash:version") or {}).get("href"), "size": x.get("storageSize")}
    return out


def files_dryad(http, c):
    if not c.get("version"):
        return []
    out, nxt = [], f"https://datadryad.org{c['version']}/files?per_page=100"
    while nxt:
        d = http.json(nxt)
        for f in d.get("_embedded", {}).get("stash:files", []):
            out.append({"name": f["path"], "size": f.get("size"),
                        "url": "https://datadryad.org" + f["_links"]["stash:download"]["href"]})
        n = d.get("_links", {}).get("next")
        nxt = "https://datadryad.org" + n["href"] if n else None
    return out


def src_figshare(http):
    out = {}
    for w, d in timed("figshare", queries()):
        res = http.json("https://api.figshare.com/v2/articles/search", {"search_for": f"{w} {d}", "page_size": PER_QUERY})
        for x in res:
            out[f"figshare:{x['id']}"] = {"source": "Figshare", "title": x.get("title", ""), "id": x["id"],
                                          "url": x.get("url_public_html", "")}
    return out


def files_figshare(http, c):
    a = http.json(f"https://api.figshare.com/v2/articles/{c['id']}")
    c["licence"] = (a.get("license") or {}).get("name", "")
    c["desc"] = _strip(a.get("description"))[:1500]
    fs = http.json(f"https://api.figshare.com/v2/articles/{c['id']}/files?page_size=1000")
    return [{"name": f["name"], "size": f.get("size"), "url": f["download_url"], "redirect": True} for f in fs]


def src_pangaea(http):
    out = {}
    for w, d in timed("pangaea", queries()):
        res = http.json(f"https://www.pangaea.de/advanced/search.php?q={urllib.parse.quote(f'{w} {d}')}&count={PER_QUERY}")
        for x in res.get("results", []):
            doi = x["URI"].replace("doi:", "")
            out[f"pangaea:{doi}"] = {"source": "PANGAEA", "title": _strip(x.get("html"))[:300],
                                     "url": f"https://doi.org/{doi}", "doi": doi}
    return out


def files_pangaea(http, c):
    t = http.text(f"https://doi.org/{c['doi']}?format=textfile")
    lic = re.search(r"^License:\s*(.+)$", t, re.M)
    c["licence"] = lic.group(1).strip() if lic else ""
    urls = sorted(set(re.findall(r"https?://(?:download|hs)\.pangaea\.de/[^\s\t\"]+", t)))
    return [{"name": u.rsplit("/", 1)[-1], "size": None, "url": u} for u in urls]


def src_mendeley(http):
    out = {}
    for w, d in timed("mendeley", queries()):
        res = http.json("https://data.mendeley.com/api/research-data/search?query="
                        f"{urllib.parse.quote(f'{w} {d}')}&type=DATASET&page_size={PER_QUERY}")
        for x in res.get("records", [])[:PER_QUERY]:
            if (x.get("source") or {}).get("external"):
                continue
            out[f"mendeley:{x['id']}"] = {"source": "Mendeley Data", "title": x.get("title", ""), "id": x["id"],
                                          "url": x.get("url", ""), "desc": _strip(x.get("description"))[:1500]}
    return out


def files_mendeley(http, c):
    d = http.json(f"https://data.mendeley.com/public-api/datasets/{c['id']}")
    lic = d.get("data_licence") or {}
    c["licence"] = lic.get("short_name") or lic.get("full_name") or "" if isinstance(lic, dict) else str(lic)
    return [{"name": f["filename"], "size": f["content_details"].get("size"),
             "url": f["content_details"]["download_url"]} for f in d.get("files", [])]


def _value(v):
    return v[0].get("@value", "") if isinstance(v, list) and v and isinstance(v[0], dict) else ""


def src_osf(http):
    out = {}
    # the SHARE index matches every word and most pairs find nothing: single words as well
    for q in timed("osf", [f"{w} {d}" for w, d in queries()] + material_words() + DOMAIN_TERMS):
        res = http.json("https://share.osf.io/api/v3/index-card-search?cardSearchText="
                        f"{urllib.parse.quote(q)}&page%5Bsize%5D={PER_QUERY}")
        for x in res.get("data", []):
            m = re.match(r"https://osf\.io/(\w{5})$", str(x.get("@id", "")))
            kinds = {k.get("@id") for k in x.get("resourceType", []) if isinstance(k, dict)}
            if m and kinds & {"Project", "ProjectComponent", "Registration", "RegistrationComponent"}:
                out[f"osf:{m.group(1)}"] = {"source": "OSF", "title": _value(x.get("title")), "id": m.group(1),
                                            "url": x["@id"], "desc": _value(x.get("description"))[:1500]}
    return out


def files_osf(http, c, limit=3000):
    root = None
    for kind in ("nodes", "registrations"):
        try:
            n = http.json(f"https://api.osf.io/v2/{kind}/{c['id']}/?embed=license")
            lic = n["data"].get("embeds", {}).get("license", {}).get("data", {})
            c["licence"] = lic.get("attributes", {}).get("name", "")
            root = f"https://api.osf.io/v2/{kind}/{c['id']}/files/osfstorage/?page%5Bsize%5D=100"
            break
        except urllib.error.HTTPError:
            continue
    out, todo = [], [(root, 0)] if root else []
    while todo and len(out) < limit:
        url, depth = todo.pop()
        while url:
            d = http.json(url)
            for f in d["data"]:
                a = f["attributes"]
                if a["kind"] == "file":
                    out.append({"name": a["materialized_path"].lstrip("/"), "size": a.get("size"),
                                "url": f["links"]["download"], "redirect": True})
                elif depth < 4:
                    todo.append((f["relationships"]["files"]["links"]["related"]["href"] + "?page%5Bsize%5D=100",
                                 depth + 1))
            url = d["links"].get("next")
    return out


def src_b2find(http):
    out = {}
    for w, d in timed("b2find", queries()):
        res = http.json("https://b2find.eudat.eu/api/3/action/package_search?rows="
                        f"{PER_QUERY}&q={urllib.parse.quote(f'{w} {d}')}")
        for x in res.get("result", {}).get("results", []):
            files = [{"name": r.get("name") or r["url"].rsplit("/", 1)[-1], "size": r.get("size"), "url": r["url"]}
                     for r in x.get("resources", []) if r.get("url")]
            out[f"b2find:{x['name']}"] = {"source": "B2FIND", "title": x.get("title", ""), "files": files,
                                          "url": x.get("url") or f"https://b2find.eudat.eu/dataset/{x['name']}",
                                          "licence": x.get("license_id") or "", "desc": _strip(x.get("notes"))[:1500]}
    return out


def src_opentopo(http):
    d = http.json("https://portal.opentopography.org/API/otCatalog?productFormat=PointCloud&minx=-180&miny=-90"
                  "&maxx=180&maxy=90&detail=true&outputFormat=json&include_federated=false")
    drone = re.compile("|".join(DRONE_TERMS + ["sUAS", "UAS", "structure from motion"]), re.I)
    words = re.compile("|".join(re.escape(w) for w in material_words() + DOMAIN_TERMS), re.I)
    out = {}
    for x in (y["Dataset"] for y in d["Datasets"]):
        oid = x["identifier"]["value"]
        text = f"{x.get('name', '')} {x.get('description', '')}"
        if oid.startswith("OTDS") and drone.search(text) and words.search(text):
            out[f"opentopo:{oid}"] = {"source": "OpenTopography", "title": x.get("name", ""), "id": oid,
                                      "url": f"https://portal.opentopography.org/dataspace/dataset?opentopoID={oid}",
                                      "licence": str(x.get("license", "")), "desc": _strip(x.get("description"))[:1500]}
    return out


def files_opentopo(http, c):
    t = http.text(c["url"])
    if not c.get("licence"):
        lic = re.search(r"(CC[ -]BY[^<\"]{0,20}|CC0[^<\"]{0,10}|Public Domain)", t)
        c["licence"] = lic.group(1).strip() if lic else ""
    urls = sorted(set(re.findall(r"https://opentopography\.s3\.sdsc\.edu/dataspace/[^\s\"'<>]+", t)))
    return [{"name": u.split(f"{c['id']}/", 1)[-1], "size": None, "url": u}
            for u in urls if PHOTO.search(u) or RAW.search(u) or ZIP.search(u) or OTHER_ARCHIVE.search(u)]


def src_odm(http):
    out = {}
    for x in http.json("https://api.github.com/orgs/OpenDroneMap/repos?per_page=100"):
        if x["name"].startswith("odm_data"):
            out[f"odm:{x['name']}"] = {"source": "OpenDroneMap", "title": x["name"], "url": x["html_url"],
                                       "repo": x["full_name"], "branch": x["default_branch"],
                                       "licence": (x.get("license") or {}).get("spdx_id", ""),
                                       "desc": x.get("description") or ""}
    return out


def files_odm(http, c):
    t = http.json(f"https://api.github.com/repos/{c['repo']}/git/trees/{c['branch']}?recursive=1")
    return [{"name": f["path"], "size": f.get("size"),
             "url": f"https://raw.githubusercontent.com/{c['repo']}/{c['branch']}/{urllib.parse.quote(f['path'])}"}
            for f in t.get("tree", []) if f["type"] == "blob"]


def src_odm_forum(http):
    """Forum topics sharing datasets: zip links in their posts."""
    out = {}
    for q in ["dataset download", "sample dataset", "test dataset", "images dataset zip"]:
        res = http.json(f"https://community.opendronemap.org/search.json?q={urllib.parse.quote(q)}")
        for t in res.get("topics", []):
            out[f"odmforum:{t['id']}"] = {"source": "ODM forum", "title": t.get("title", ""), "id": t["id"],
                                          "url": f"https://community.opendronemap.org/t/{t.get('slug', '')}/{t['id']}"}
    return out


def files_odm_forum(http, c):
    d = http.json(f"https://community.opendronemap.org/t/{c['id']}.json")
    links = set()
    for p in d.get("post_stream", {}).get("posts", []):
        links |= set(re.findall(r'href="(https?://[^"]+)"', p.get("cooked", "")))
    return [{"name": urllib.parse.urlparse(u).path.rsplit("/", 1)[-1], "size": None, "url": u}
            for u in sorted(links) if ZIP.search(urllib.parse.urlparse(u).path)]


def src_sciencebase(http):
    out = {}
    for w, d in timed("sciencebase", queries()):
        res = http.json("https://www.sciencebase.gov/catalog/items?format=json&fields=title,summary,files&max="
                        f"{PER_QUERY}&q={urllib.parse.quote(f'{w} {d}')}")
        for x in res.get("items", []):
            out[f"sciencebase:{x['id']}"] = {"source": "ScienceBase", "title": x.get("title", ""),
                                             "url": f"https://www.sciencebase.gov/catalog/item/{x['id']}",
                                             "desc": _strip(x.get("summary"))[:1500],
                                             "files": [{"name": f["name"], "size": f.get("size"), "url": f["url"]}
                                                       for f in x.get("files", [])]}
    return out


SOURCES = {"zenodo": (src_zenodo, files_zenodo), "dryad": (src_dryad, files_dryad),
           "figshare": (src_figshare, files_figshare), "pangaea": (src_pangaea, files_pangaea),
           "mendeley": (src_mendeley, files_mendeley), "osf": (src_osf, files_osf),
           "b2find": (src_b2find, lambda http, c: c["files"]),
           "opentopo": (src_opentopo, files_opentopo), "odm": (src_odm, files_odm),
           "odmforum": (src_odm_forum, files_odm_forum),
           "sciencebase": (src_sciencebase, lambda http, c: c["files"])}


def search(out, http):
    found, status = {}, {}

    def one(name):
        t0 = time.time()
        try:
            got = SOURCES[name][0](http)
            status[name] = f"{len(got)} sets" + (f" ({LEFT[name][0]} of {LEFT[name][1]} queries left at "
                                                 f"{SEARCH_S / 60:g} min)" if name in LEFT else "")
        except Exception as e:
            got, status[name] = {}, f"failed: {e}"
        log(f"{name}: {status[name]} ({time.time() - t0:.0f} s)")
        return got

    with cf.ThreadPoolExecutor(len(SOURCES)) as ex:     # hosts differ, so the per-host gaps still hold
        results = list(ex.map(one, SOURCES))
    for got in results:
        for k, v in got.items():
            if k not in SKIP_KEYS and not SKIP_TITLE.search(v.get("title", "")):
                found.setdefault(k, v)
    (out / "candidates.json").write_text(json.dumps({"sources": status, "sets": found}, indent=1))
    log(f"{len(found)} candidate sets")


# ---------------------------------------------------------------- materials

def keyword_materials(text):
    """[(biome, material, hits)] whose keywords appear in the text, most hits first."""
    t = text.lower()
    out = []
    for biome, mats in CATALOGUE.items():
        for mat, kws in mats.items():
            n = sum(len(re.findall(r"\b" + re.escape(k.lower()) + r"\b", t)) for k in kws)
            if n:
                out.append((biome, mat, n))
    return sorted(out, key=lambda x: -x[2])


def class_material(mix):
    """A catalogue material from the SegFormer natural classes alone, when the text names none."""
    nat = {k: mix.get(k, 0.0) for k in NATURAL}
    top = max(nat, key=nat.get)
    if nat[top] < 0.15:
        return None
    return {"sand": ("coast", "beach sand") if mix.get("water", 0) > 0.05 else ("arid", "sand dunes"),
            "earth": ("rural", "fallow/ploughed"), "rock": ("mountain", "bare rock"),
            "grass": ("grass/steppe", "green meadow"), "snow": ("mountain", "snow/firn")}[top]


def relevance(c):
    t = f"{c.get('title', '')} {c.get('desc', '')}"
    return 2 * sum(h for _, _, h in keyword_materials(t)) + len(re.findall("|".join(DRONE_TERMS), t, re.I))


# ---------------------------------------------------------------- peek

def photo_list(http, c):
    """[(folder, name, size, reader)] for every JPEG of a set, `reader(n)` giving its first n bytes; plus notes."""
    files = SOURCES[c["key"].split(":")[0]][1](http, c)
    photos, notes, archives = [], [], []
    for f in files:
        if f.get("redirect"):
            http.redirects.add(f["url"])
    raw = sum(1 for f in files if RAW.search(f["name"]))
    for f in files:
        if PHOTO.search(f["name"]):
            folder = f["name"].rsplit("/", 1)[0] if "/" in f["name"] else "."
            photos.append((folder, f["name"], f.get("size"), lambda n, f=f: http.range(f["url"], 0, n - 1)))
        elif ZIP.search(f["name"]):
            archives.append(f)
        elif OTHER_ARCHIVE.search(f["name"]):
            notes.append(f"{f['name']}: {f['name'].rsplit('.', 1)[-1]} archive, not readable by range")
    for f in sorted(archives, key=lambda f: -(f.get("size") or 0))[:12]:
        url = f["url"]
        try:
            d = zip_directory(http, url)
        except Exception as e:
            notes.append(f"{f['name']}: {e}")
            continue
        for n, e in [(n, e) for n, e in d.items() if ZIP.search(n)][:12]:
            if e[0] != 0:
                notes.append(f"{f['name']}/{n}: compressed inner zip")
                continue
            try:
                d.update({f"{n}/{k}": v for k, v in zip_directory(http, url, member_data(http, url, e), e[1]).items()})
            except Exception as ex:
                notes.append(f"{f['name']}/{n}: {ex}")
        raw += sum(1 for n in d if RAW.search(n))
        for n, e in d.items():
            if PHOTO.search(n) and e[1] > 0:
                folder = f"{f['name']}/{n.rsplit('/', 1)[0] if '/' in n else '.'}"
                photos.append((folder, n, e[1], lambda k, url=url, e=e: member_head(http, url, e, k)))
    if raw and not photos:
        notes.append(f"{raw} raw/TIFF photos only, not read")
    return photos, notes, sum(f.get("size") or 0 for f in files)


def flights(samples, counts):
    """Split each folder's sampled photos where the camera, the day or a long gap changes; a flight's
    photo count is its share of the folder, by the sampled indices."""
    out = []
    for folder, rows in samples.items():
        rows = sorted(rows, key=lambda r: r["index"])
        cut = [0]
        for i in range(1, len(rows)):
            p, q = rows[i - 1], rows[i]
            a, b = seconds(p.get("time")), seconds(q.get("time"))
            if (p.get("model") != q.get("model") or str(p.get("time"))[:10] != str(q.get("time"))[:10]
                    or (a and b and abs(b - a) > FLIGHT_GAP_S)):
                cut.append(i)
        cut.append(len(rows))
        for a, b in zip(cut, cut[1:]):
            lo = 0 if a == 0 else (rows[a - 1]["index"] + rows[a]["index"]) // 2
            hi = counts[folder] if b == len(rows) else (rows[b - 1]["index"] + rows[b]["index"]) // 2
            out.append({"folder": folder, "photos": hi - lo, "rows": rows[a:b]})
    return out


def _metres(a, b):
    k = math.cos(math.radians((a["lat"] + b["lat"]) / 2))
    return 6371000.0 * math.hypot(math.radians(b["lat"] - a["lat"]), k * math.radians(b["lon"] - a["lon"]))


def flight_stats(f):
    """Measured facts of one flight; the gates and ranking use only these."""
    rows = f["rows"]
    hs = [r["rel_alt"] for r in rows if r.get("rel_alt") is not None]
    ps = [r["pitch"] for r in rows if r.get("pitch") is not None]
    h = float(np.median(hs)) if hs else None
    mm = [v for v in (mm_per_px(r, r["rel_alt"]) for r in rows if r.get("rel_alt")) if v]
    evs = [v for v in (ev100(r) for r in rows) if v is not None]
    model = max({r.get("model") for r in rows}, key=lambda m: sum(r.get("model") == m for r in rows))
    r0 = next((r for r in rows if r.get("w") and r.get("focal")), None)
    s = sensor_mm(r0) if r0 else None
    foot = [h * s / r0["focal"], h * s / r0["focal"] * r0["h"] / r0["w"]] if (h and s and r0 and r0.get("h")) else None
    gps = [r for r in rows if r.get("lat") is not None]
    steps = [_metres(a, b) / (b["index"] - a["index"]) for a, b in zip(gps, gps[1:]) if b["index"] > a["index"]]
    rejects = []
    if ML_FOLDER.search(f["folder"]):
        rejects.append("machine-learning folder")
    if NOT_RGB.search(f"{model or ''}") or sum(bool(NOT_RGB_FILE.search(r["name"])) for r in rows) > len(rows) / 2:
        rejects.append("thermal or multispectral camera")
    if r0 and r0["w"] < 1600:
        rejects.append(f"{r0['w']} px wide: not a survey RGB camera")
    if not any(r.get("model") or r.get("focal") for r in rows):
        rejects.append("no camera EXIF (render or stripped)")
    return {"folder": f["folder"], "photos": f["photos"], "height": h,
            "mm_px": float(np.median(mm)) if mm else None,
            "slanted": sum(SLANT_DEG[0] <= p <= SLANT_DEG[1] for p in ps) / len(ps) if ps else None,
            "nadir": sum(p < -80 for p in ps) / len(ps) if ps else None,
            "ev": float(np.median(evs)) if evs else None, "model": model,
            "size": [r0["w"], r0["h"]] if r0 else None, "footprint_m": foot,
            "spacing_m": float(np.median(steps)) if steps else None, "rejects": rejects}


def peek_set(http, c):
    photos, notes, total = photo_list(http, c)
    res = {"key": c["key"], "notes": notes, "total_bytes": total, "jpegs": len(photos)}
    if not photos:
        res["state"] = "no readable photos"
        return res
    folders = {}
    for p in photos:
        folders.setdefault(p[0], []).append(p)
    for v in folders.values():
        v.sort(key=lambda p: p[1])
    top = sorted(folders, key=lambda k: -len(folders[k]))[:4]
    share = max(SAMPLE // len(top), 6)
    picks = []
    for k in top:
        n = len(folders[k])
        for i in sorted({round(j * (n - 1) / max(share - 1, 1)) for j in range(min(share, n))}):
            picks.append((k, i, folders[k][i]))

    def read(pick):
        k, i, (_, name, _, reader) = pick
        try:
            m = jpeg_meta(reader(HEAD))
        except Exception as e:
            return k, {"index": i, "name": name, "error": str(e)}
        return k, dict(m, index=i, name=name) if m else {"index": i, "name": name, "error": "not a JPEG"}

    with cf.ThreadPoolExecutor(3) as ex:
        got = list(ex.map(read, picks))
    errors = [r["error"] for _, r in got if "error" in r]
    samples = {}
    for k, r in got:
        if "error" not in r:
            samples.setdefault(k, []).append(r)
    if not samples:
        res["state"] = f"photos unreadable: {errors[0] if errors else '?'}"
        return res
    fl = flights(samples, {k: len(v) for k, v in folders.items()})
    fl.sort(key=lambda f: -f["photos"])
    stats = [flight_stats(f) for f in fl[:8]]
    main = next((i for i, s in enumerate(stats) if not s["rejects"]), 0)
    rows = [r for r in fl[main]["rows"] if r.get("preview") is not None]
    thumbs = [rows[round(j * (len(rows) - 1) / max(THUMBS - 1, 1))]["preview"] for j in range(min(THUMBS, len(rows)))]
    lat = [r["lat"] for r in fl[main]["rows"] if r.get("lat")]
    lon = [r["lon"] for r in fl[main]["rows"] if r.get("lon")]
    res.update(state="read", read_errors=len(errors), flights=stats, main=main,
               where=[float(np.median(lat)), float(np.median(lon))] if lat and lon else None,
               time=next((str(r["time"]) for r in fl[main]["rows"] if r.get("time")), None), thumbs=thumbs)
    return res


class Segmenter:
    def __init__(self):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = SegformerImageProcessor.from_pretrained(SEGFORMER)
        self.model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER).to(self.dev).eval()
        names = {i: n.lower() for i, n in self.model.config.id2label.items()}
        ids = lambda g: [i for i, n in names.items() if n in g or n.split(",")[0].strip() in g]
        self.ids = {**{k: ids(v) for k, v in NATURAL.items()}, "water": ids(WATER), "built": ids(BUILT),
                    "tree": ids(TREE)}
        self.lock = threading.Lock()

    def __call__(self, images):
        with self.lock:
            x = self.proc(images=list(images), return_tensors="pt")["pixel_values"].to(self.dev)
            with self.torch.no_grad():
                lab = self.model(pixel_values=x).logits.argmax(1).cpu().numpy()
        mix = {k: float(np.isin(lab, v).mean()) for k, v in self.ids.items()}
        mix["natural"] = sum(mix[k] for k in NATURAL)
        return mix


def shadow_share(images):
    """Share of pixels darker than 0.4 x the median luminance: hard shadows mean direct sun."""
    out = []
    for im in images:
        a = np.asarray(im.convert("L"), float)
        out.append(float((a < 0.4 * max(np.median(a), 1.0)).mean()))
    return float(np.median(out)) if out else None


def peek(out, http, only=None, seg=True, minutes=10.0):
    cands = json.loads((out / "candidates.json").read_text())["sets"]
    path = out / "peeks.json"
    done = json.loads(path.read_text()) if path.exists() and not only else {}
    (out / "thumbs").mkdir(exist_ok=True)
    segm = Segmenter() if seg else None
    keys = [k for k in cands if (k in only if only else k not in done)]
    keys.sort(key=lambda k: -relevance(cands[k]))
    stop_at = time.time() + minutes * 60
    lock = threading.Lock()
    count = [0]

    def one(k):
        if time.time() > stop_at:
            return
        c = dict(cands[k], key=k)
        t0 = time.time()
        try:
            r = peek_set(http, c)
        except Exception as e:
            r = {"key": k, "state": f"failed: {e}"}
        r["licence"], r["desc"] = c.get("licence", ""), c.get("desc", "")
        thumbs = r.pop("thumbs", [])
        names = []
        for i, im in enumerate(thumbs):
            f = f"thumbs/{re.sub(r'[^A-Za-z0-9]+', '_', k)}_{i}.jpg"
            im.save(out / f, quality=90)
            names.append(f)
        r["thumbs"] = names
        if thumbs:
            r["dark"] = shadow_share(thumbs)
            if segm:
                r["mix"] = segm(thumbs)
        with lock:
            done[k] = r
            count[0] += 1
            if count[0] % 20 == 0:
                path.write_text(json.dumps(done, indent=1))
        f = (r.get("flights") or [{}])[r.get("main", 0)] if r.get("flights") else {}
        log(f"[{count[0]}/{len(keys)}] {k}: {r['state']} ({time.time() - t0:.0f} s)"
            + (f" h {f.get('height')} mm/px {f.get('mm_px')} n {f.get('photos')}" if f else ""))

    with cf.ThreadPoolExecutor(6) as ex:                # sets on different hosts read in parallel
        list(ex.map(one, keys))
    path.write_text(json.dumps(done, indent=1))
    log(f"{count[0]} of {len(keys)} sets read in the time given")


# ---------------------------------------------------------------- gates, ranking, page

def gate(f, mix):
    """The rules a flight fails (empty = pass), and its flags."""
    fails, flags = [], []
    mm = f["mm_px"]
    if mm is None:
        fails.append("detail unknown (no height, sensor or focal)")
    elif mm > MAX_MM_PX:
        fails.append(f"detail {mm:.1f} mm/px over {MAX_MM_PX:g}")
    if f["photos"] < MIN_PHOTOS:
        fails.append(f"{f['photos']} photos under {MIN_PHOTOS}")
    if (f["slanted"] or 0) < MIN_SLANTED:
        if mm is not None and mm <= NADIR_MM_PX:
            flags.append("mid-distance only")
        else:
            fails.append("nadir only at over 6 mm/px" if f["slanted"] is not None else "no pitch in metadata")
    if mix is None:
        fails.append("no previews for the content check")
    else:
        if mix["natural"] < MIN_NATURAL:
            fails.append(f"natural ground {mix['natural']:.0%} under {MIN_NATURAL:.0%}")
        if mix["water"] > MAX_WATER:
            fails.append(f"water {mix['water']:.0%} over {MAX_WATER:.0%}")
        if mix["built"] > MAX_BUILT:
            fails.append(f"built {mix['built']:.0%} over {MAX_BUILT:.0%}")
    return fails, flags


def licence_rank(lic):
    for rx, rank in LICENCE_RANK:
        if rx.search(lic or ""):
            return rank
    return 2


def assess(k, c, r):
    """A read set as one record: the main flight, its gates, material, light and ranking numbers."""
    f = r["flights"][r.get("main", 0)]
    mix = r.get("mix")
    fails, flags = gate(f, mix)
    mats = keyword_materials(f"{c.get('title', '')} {c.get('desc', '')}")
    guess = class_material(mix) if mix else None
    material = (mats[0][0], mats[0][1]) if mats else guess
    share = mix["natural"] if mix else 0.0
    area = f["footprint_m"][0] * f["footprint_m"][1] * f["photos"] * share if f.get("footprint_m") else None
    overlap = (max(0.0, 1.0 - f["spacing_m"] / min(f["footprint_m"])) if f.get("spacing_m") and f.get("footprint_m")
               else None)
    return {"key": k, "c": c, "r": r, "f": f, "mix": mix, "fails": fails, "flags": flags, "rejects": f["rejects"],
            "material": material, "keywords": [m for _, m, _ in mats[:3]], "guess": guess,
            "light": light_class(f["ev"], r.get("dark")), "area": area, "overlap": overlap,
            "block_m": 3.0 * f["mm_px"] if f["mm_px"] else None, "licence_rank": licence_rank(r.get("licence"))}


def rank_key(a):
    f = a["f"]
    return (-round(f["slanted"] or 0, 1), round(f["mm_px"] or 99), -(a["area"] or 0), -(a["overlap"] or 0),
            a["licence_rank"])


def _gb(b):
    return f"{b / 1e9:.1f} GB" if b and b >= 1e8 else f"{b / 1e6:.0f} MB" if b else "?"


def _f(v, fmt, none="?"):
    return none if v is None else fmt.format(v)


def page(out):
    cands = json.loads((out / "candidates.json").read_text())
    peeks = json.loads((out / "peeks.json").read_text())
    esc = html.escape
    sets = [assess(k, cands["sets"][k], r) for k, r in peeks.items() if r.get("flights") and k in cands["sets"]]
    passes = [a for a in sets if not a["fails"] and not a["rejects"]]
    near = [a for a in sets if len(a["fails"]) == 1 and not a["rejects"]]
    rejected = [a for a in sets if a["rejects"]]

    def card(a):
        c, r, f, mix = a["c"], a["r"], a["f"], a["mix"] or {}
        shares = " · ".join(f"{n} {mix[n]:.0%}" for n in NATURAL if mix.get(n, 0) >= 0.02) or "?"
        where = (f' · <a href="https://www.openstreetmap.org/?mlat={r["where"][0]:.5f}&mlon={r["where"][1]:.5f}'
                 f'#map=14/{r["where"][0]:.5f}/{r["where"][1]:.5f}">map</a>') if r.get("where") else ""
        mat = (f"{a['material'][1]}" if a["material"] else "?") + (
            f" (text: {', '.join(a['keywords'])})" if a["keywords"] else " (from classes)")
        rows = [("detail", _f(f["mm_px"], "{:.1f} mm/px") + (f" · {', '.join(a['flags'])}" if a["flags"] else "")),
                ("height", _f(f["height"], "{:.0f} m") + " above take-off · judge from about the same distance"),
                ("slanted", f"{_f(f['slanted'], '{:.0%}')} (nadir {_f(f['nadir'], '{:.0%}')})"),
                ("photos", f"{f['photos']} in this flight · {r['jpegs']} JPEGs in all"),
                ("material", esc(mat)), ("ground", shares),
                ("water / built", f"{_f(mix.get('water'), '{:.0%}')} / {_f(mix.get('built'), '{:.0%}')}"),
                ("light", f"{a['light']} (EV {_f(f['ev'], '{:.1f}')}, shadow {_f(r.get('dark'), '{:.0%}')})"
                 + (f" · {esc(r['time'])}" if r.get("time") else "")),
                ("area", _f(a["area"], "{:,.0f} m²") + f" · overlap {_f(a['overlap'], '{:.0%}')}"),
                ("block", _f(a["block_m"], "~{:.0f} m side") + " for 1M splats"),
                ("camera", esc(f"{f.get('model') or '?'} {f.get('size') or ''}")),
                ("licence", esc(r.get("licence") or "?")), ("size", _gb(r.get("total_bytes")))]
        fails = "".join(f"<li>{esc(x)}</li>" for x in a["fails"])
        imgs = "".join(f'<img src="{t}" loading="lazy" alt="">' for t in r.get("thumbs", []))
        return (f'<div class="card"><h4><a href="{esc(c["url"])}">{esc(c["title"][:140])}</a></h4>'
                f'<div class="src">{esc(c["source"])} · {esc(a["key"])}{where}</div><div class="imgs">{imgs}</div>'
                f'<table>{"".join(f"<tr><th>{x}</th><td>{y}</td></tr>" for x, y in rows)}</table>'
                + (f'<ul class="fails">{fails}</ul>' if fails else "") + "</div>")

    gallery = []
    for biome, mats in CATALOGUE.items():
        here = [a for a in passes if a["material"] and a["material"][0] == biome]
        if not here:
            continue
        gallery.append(f"<h2>{esc(biome)}</h2>")
        for mat in list(mats) + sorted({a["material"][1] for a in here} - set(mats)):
            m = [a for a in here if a["material"][1] == mat]
            for lc in ("SUN", "BRIGHT CLOUD", "OVERCAST", "?"):
                g = sorted((a for a in m if a["light"] == lc), key=rank_key)
                if g:
                    gallery.append(f'<h3>{esc(mat)} · {lc}</h3><div class="grid">{"".join(card(a) for a in g)}</div>')
    unsorted = [a for a in passes if not a["material"]]
    if unsorted:
        gallery.append(f'<h2>no material assigned</h2><div class="grid">{"".join(card(a) for a in unsorted)}</div>')

    kit = []
    for biome, mats in CATALOGUE.items():
        lines, seen = [], set()
        for lc in ("SUN", "BRIGHT CLOUD", "OVERCAST"):
            items = [(m, name) for b, m, l, name in HAVE if b == biome and l == lc]
            items += [(a["material"][1], a["c"]["title"][:50]) for a in passes
                      if a["material"] and a["material"][0] == biome and a["light"] == lc]
            seen |= {m for m, _ in items}
            if items:
                lines.append(f"<li><b>{lc}</b>: " + "; ".join(f"{esc(m)} — {esc(n)}" for m, n in items) + "</li>")
        gaps = [m for m in mats if m not in seen]
        kit.append(f"<tr><th>{esc(biome)}</th><td><ul>{''.join(lines) or '<li>nothing yet</li>'}</ul>"
                   f"<span class='mute'>gaps: {esc(', '.join(gaps)) or 'none'}</span></td></tr>")

    near_rows = "".join(
        f'<tr><td><a href="{esc(a["c"]["url"])}">{esc(a["c"]["title"][:90])}</a><br><span class="mute">'
        f'{esc(a["c"]["source"])} · {_f(a["f"]["mm_px"], "{:.1f} mm/px")} · {a["f"]["photos"]} photos · '
        f'{_f(a["f"]["slanted"], "{:.0%}")} slanted · {esc(a["material"][1] if a["material"] else "?")} · '
        f'{a["light"]} · {esc(a["r"].get("licence") or "?")}</span></td><td>{esc(a["fails"][0])}</td></tr>'
        for a in sorted(near, key=rank_key))
    src = " · ".join(f"{esc(k)}: {esc(v)}" for k, v in cands["sources"].items())
    rule = (f"≤ {MAX_MM_PX:g} mm/px; ≥ {MIN_PHOTOS} photos in one flight; ≥ {MIN_SLANTED:.0%} pitched "
            f"{SLANT_DEG[0]:g}° to {SLANT_DEG[1]:g}° or nadir at ≤ {NADIR_MM_PX:g} mm/px (mid-distance only); "
            f"natural ground ≥ {MIN_NATURAL:.0%}, water ≤ {MAX_WATER:.0%}, built ≤ {MAX_BUILT:.0%}")
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>World kit finder</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mute:#6b6b66;--card:#fff;--line:#e3e2dc;--bad:#a33}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#e8e7e2;--mute:#9a9992;--card:#1f1f1d;--line:#33332f;--bad:#e77}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:16px}}
a{{color:inherit}} h1{{font-size:20px}} h2{{font-size:17px;margin-top:28px;text-transform:capitalize}} h3{{font-size:14px;margin:16px 0 6px}}
.mute,.src{{color:var(--mute);font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}} .card h4{{font-size:14px;margin:0 0 4px}}
.imgs{{display:grid;grid-template-columns:repeat(3,1fr);gap:3px;margin:8px 0}} .imgs img{{width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:3px}}
table{{border-collapse:collapse;width:100%}} th{{text-align:left;color:var(--mute);font-weight:400;padding:1px 8px 1px 0;white-space:nowrap;vertical-align:top}}
td{{padding:1px 0;overflow-wrap:anywhere}} .fails{{color:var(--bad);margin:6px 0 0;padding-left:18px}}
.list td,.list th{{border-top:1px solid var(--line);padding:5px 8px 5px 0;vertical-align:top}} ul{{margin:0;padding-left:18px}}
</style></head><body><h1>World kit finder</h1>
<p class="mute">Gates: {esc(rule)}. Values from EXIF/XMP of up to {SAMPLE} photos a set, read by range; height is DJI RelativeAltitude; ground shares are SegFormer-B0 on the 160 px previews inside the photos (rough). Ranked within a material by slanted share, detail, area of natural ground, overlap, licence. Materials pair only within one light class.</p>
<p class="mute">Sources: {src}. Read: {len(peeks)} sets, {len(sets)} with drone photos, {len(rejected)} rejected (ML folders, thermal/multispectral, no camera EXIF).</p>
<h2>World kit</h2><table class="list">{"".join(kit)}</table>
<h2 style="text-transform:none">Passes ({len(passes)})</h2>{"".join(gallery) or "<p>none</p>"}
<h2 style="text-transform:none">Near misses: one rule failed ({len(near)})</h2><table class="list"><tr><th>set</th><th>rule failed</th></tr>{near_rows}</table>
</body></html>"""
    (out / "index.html").write_text(doc, encoding="utf-8")
    log(f"{len(passes)} passes, {len(near)} near misses, {len(rejected)} rejected -> {out / 'index.html'}")


# ---------------------------------------------------------------- one URL

def one_url(http, url):
    """A zip or a photo folder page, read as a set; for checking the rules on a known capture."""
    c = {"key": f"url:{url}", "url": url, "title": url, "source": "url"}
    if ZIP.search(urllib.parse.urlparse(url).path):
        SOURCES["url"] = (None, lambda h, c: [{"name": url.rsplit("/", 1)[-1].split("?")[0], "url": url}])
    else:
        SOURCES["url"] = (None, lambda h, c: [{"name": u.rsplit("/", 1)[-1], "url": u} for u in sorted(set(
            urllib.parse.urljoin(url, m) for m in re.findall(r'href="([^"]+\.jpe?g)"', h.text(url), re.I)))])
    r = peek_set(http, c)
    r.pop("thumbs", None)
    print(json.dumps(r, indent=1, default=str))


def main():
    global SEARCH_S
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["search", "peek", "page", "all", "url"])
    ap.add_argument("urls", nargs="*")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--only", nargs="*", help="peek these keys again")
    ap.add_argument("--minutes", type=float, default=10.0, help="time for reading sets, most relevant first")
    ap.add_argument("--no-seg", action="store_true", help="skip the SegFormer content check")
    ap.add_argument("--search-minutes", type=float, default=SEARCH_S / 60, help="search time per source")
    a = ap.parse_args()
    SEARCH_S = a.search_minutes * 60
    a.out.mkdir(parents=True, exist_ok=True)
    http = Http(a.out / "cache")
    if a.cmd == "url":
        for u in a.urls:
            one_url(http, u)
        return
    if a.cmd in ("search", "all"):
        search(a.out, http)
    if a.cmd in ("peek", "all"):
        peek(a.out, http, a.only, seg=not a.no_seg, minutes=a.minutes)
    if a.cmd in ("page", "all"):
        page(a.out)


if __name__ == "__main__":
    main()
