"""Offline catalogue: hand-made list plus OpenNGC galaxies, clusters and nebulae (see engine/data/README.md).

Each row: name, other names, type, size (arc minutes), RA, Dec (degrees)."""
import csv
import math
import os
import re

ROWS = """
M1|NGC1952,Crab|nebula|7|83.63|22.01
M8|NGC6523,Lagoon|nebula|60|270.92|-24.38
M13|NGC6205|globular|20|250.42|36.46
M16|NGC6611,Eagle|nebula|30|274.70|-13.81
M17|NGC6618,Omega|nebula|25|275.20|-16.17
M20|NGC6514,Trifid|nebula|28|270.60|-23.03
M27|NGC6853,Dumbbell|planetary|13|299.90|22.72
M31|NGC224,Andromeda|galaxy|178|10.68|41.27
M33|NGC598,Triangulum|galaxy|65|23.46|30.66
M42|NGC1976,Orion|nebula|75|83.82|-5.39
M45|Pleiades|open|110|56.75|24.12
M51|NGC5194,Whirlpool|galaxy|14|202.47|47.20
M57|NGC6720,Ring|planetary|2.5|283.40|33.03
M63|NGC5055,Sunflower|galaxy|12.6|198.96|42.03
M64|NGC4826,BlackEye|galaxy|10|194.18|21.68
M66|NGC3627|galaxy|9|170.06|12.99
M74|NGC628|galaxy|10.5|24.17|15.78
M76|NGC650|planetary|3|25.58|51.58
M81|NGC3031,Bode|galaxy|26|148.89|69.07
M82|NGC3034,Cigar|galaxy|11|148.97|69.68
M84|NGC4374|galaxy|6.5|186.27|12.89
M86|NGC4406,Markarian,Marcarian|galaxy|9|186.55|12.95
M87|NGC4486|galaxy|8|187.71|12.39
M92|NGC6341|globular|14|259.28|43.14
M97|NGC3587,Owl|planetary|3.5|168.70|55.02
M101|NGC5457,Pinwheel|galaxy|28|210.80|54.35
M104|NGC4594,Sombrero|galaxy|9|190.00|-11.62
M106|NGC4258|galaxy|18|184.74|47.30
NGC253|Sculptor|galaxy|27|11.89|-25.29
NGC281|Pacman|nebula|35|13.00|56.62
NGC869|NGC884,DoubleCluster|open|60|35.00|57.13
NGC891||galaxy|13.5|35.64|42.35
NGC1499|California|nebula|145|60.80|36.42
NGC2237|NGC2244,Rosette|nebula|80|97.98|4.94
NGC2392|Eskimo|planetary|1|112.29|20.91
NGC2403||galaxy|22|114.21|65.60
NGC4565|Needle|galaxy|16|189.09|25.99
NGC4631|Whale|galaxy|15|190.53|32.54
NGC6543|CatsEye|planetary|6|269.64|66.63
NGC6820|NGC6823,Sh2-86|nebula|40|295.79|23.30
NGC6888|Crescent|nebula|18|303.03|38.35
NGC6946|Fireworks|galaxy|11.5|308.72|60.15
NGC6960|Veil|nebula|70|312.80|30.72
NGC7000|NorthAmerica|nebula|120|314.70|44.33
NGC7023|Iris|nebula|18|315.40|68.17
NGC7293|Helix|nebula|25|337.41|-20.84
NGC7331||galaxy|10.5|339.27|34.42
NGC7380|Wizard|nebula|25|341.75|58.13
NGC7635|Bubble|nebula|15|350.20|61.20
IC405|FlamingStar|nebula|35|79.10|34.27
IC410|NGC1893,Tadpole|nebula|40|80.65|33.37
IC434|Horsehead|nebula|60|85.25|-2.46
IC1396|ElephantTrunk|nebula|170|324.75|57.50
IC1805|Heart|nebula|150|38.20|61.45
IC5070|Pelican|nebula|60|312.75|44.37
IC5146|Cocoon|nebula|12|328.40|47.27
"""


def _key(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


CATALOG = []
for row in ROWS.strip().splitlines():
    n, other, kind, size, ra, dec = row.split("|")
    CATALOG.append(dict(name=n, keys=[_key(n)] + [_key(x) for x in other.split(",") if x], type=kind,
                        size=float(size), ra=float(ra), dec=float(dec)))

# Wide list: about 12,000 galaxies, clusters and nebulae from OpenNGC (CC-BY-SA-4.0, see engine/data/README.md).
# Used only to recognise names. The position fallback keeps to CATALOG, where a wrong nearby match is unlikely.
WIDE = []
_WIDE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ngc_ic.csv")
if os.path.exists(_WIDE_FILE):
    with open(_WIDE_FILE, encoding="utf-8") as _f:
        for _r in csv.DictReader(_f, delimiter=";"):
            _keys = [_key(_r["name"])] + [_key(x) for x in _r["names"].split(",") if x]
            if _r["messier"]:
                _keys.append(_key("M" + _r["messier"]))
            WIDE.append(dict(name=_r["name"], keys=_keys, type=_r["type"], size=float(_r["size"] or 10),
                             ra=float(_r["ra"]), dec=float(_r["dec"])))


def identify(names, ra=None, dec=None):
    """Match by name first (a full catalogue number, so M1 never matches M101), then by position."""
    for text in names:                                    # comets are recognised by their name: they have no fixed place
        m = re.search(r"(?<![A-Z])[CPXI][/_ -]?(1[89]|20)\d\d[_ -]?[A-Z]{1,2}\d*|\b\d{1,3}P/|\bCOMET\b", (text or "").upper())
        if m:
            return dict(name=text.strip() or m.group(0), keys=[], type="comet", size=20., ra=ra or 0., dec=dec or 0.), "name"
    by_name = None
    for text in names:
        ids = [_key(a + b) for a, b in re.findall(r"\b(NGC|IC|M|SH2)[ _-]*0*(\d+)", (text or "").upper())]
        for o in CATALOG + WIDE:                          # hand-made list first, so its names and types win
            if set(ids) & set(o["keys"]) or any(len(k) > 5 and not k[-1].isdigit() and k in _key(text or "")
                                                for k in o["keys"]):
                by_name = by_name or o
    def dist(o):
        c = math.cos(math.radians(dec))
        return math.hypot(((o["ra"] - ra + 180) % 360 - 180) * c, o["dec"] - dec)
    if by_name:
        far = ra is not None and dist(by_name) > 3
        return by_name, "name" + (" (WARNING: the telescope pointed elsewhere)" if far else "")
    if ra is not None:
        o = min(CATALOG, key=dist)
        if dist(o) < max(.6, o["size"] / 90):
            return o, "position"
    return None, "not found"
