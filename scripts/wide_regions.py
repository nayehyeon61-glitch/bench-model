"""Rasterize public-domain Natural Earth physical regions, with explicit gap rules."""
import argparse
import hashlib
import io
from pathlib import Path
import struct
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

NAMES = ['Asia', 'Europe', 'Africa', 'North America', 'South America', 'Oceania',
         'Antarctica', 'Pacific', 'Atlantic', 'Indian', 'Arctic', 'Southern']
LAT = np.arange(721, dtype=np.float32) / 4 - 90
LON = np.arange(1440, dtype=np.float32) / 4
ARCHIVES = {
    'regions': 'a6e7ac257f6f0847ed80e6dc6e776441456652c093cfe90c7bf26dc8069f0d03',
    'marine': '9e460b9fe2566d3f466d69096348953f5348bab63ce1328c94c3072b9f48eef1',
}
# Physical features left outside the broad Natural Earth continent/ocean polygons.
MARGINS = {
    0: 'Japan|Philippines|Greater Sunda Islands|Lesser Sunda Islands|Taiwan|Borneo|'
       'Sri Lanka|Sakhalin|Kuril Islands|Java|Arabian Peninsula|Cyprus|Timor',
    1: 'British Isles|Iceland|Svalbard|Açores|Novaya Zemlya',
    2: 'Madagascar|Seychelles|Mascarene Islands|Islas Canarias',
    3: 'Greenland|Central America|West Indies|Aleutian Islands|Arctic Archipelago',
    4: 'Tierra Del Fuego|Falkland Is.',
    5: 'New Zealand|New Guinea|Hawaiian Islands|Fiji|Tasmania|Caroline Islands',
    7: 'Gulf Of Alaska|Bering Sea|Sea Of Okhotsk|Golfo De California|Golfo De Panamá|'
       'East China Sea|South China Sea|Java Sea|Yellow Sea|Gulf Of Thailand|Banda Sea|'
       'Sea Of Japan|Philippine Sea|Coral Sea|Tasman Sea|Gulf Of Carpentaria|Arafura Sea',
    8: 'Black Sea|Mediterranean Sea|Gulf Of Mexico|Caribbean Sea|Baltic Sea|Hudson Bay|'
       'North Sea|Labrador Sea|Norwegian Sea|Caspian Sea|Gulf Of Guinea|Bay Of Biscay',
    9: 'Bay Of Bengal|Arabian Sea|Persian Gulf|Red Sea|Andaman Sea|Timor Sea|'
       'Great Australian Bight|Gulf Of Aden|Gulf Of Oman|Mozambique Channel',
    10: 'Beaufort Sea|Chukchi Sea|Baffin Bay|Barents Sea|Greenland Sea|Kara Sea|'
        'White Sea|Laptev Sea|The North Western Passages',
}


def polygons(kind):
    """Read just the polygon and name records of the two pinned shapefiles."""
    stem = f'ne_50m_geography_{kind}_polys'
    url = f'https://naturalearth.s3.amazonaws.com/50m_physical/{stem}.zip'
    with urlopen(url, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != ARCHIVES[kind]:
        raise ValueError(f'Unexpected archive version for {stem}')
    with ZipFile(io.BytesIO(content)) as z:
        db, shp = z.read(stem+'.dbf'), z.read(stem+'.shp')
    count, start, size = struct.unpack_from('<IHH', db, 4)
    margins = {name: k for k, names in MARGINS.items() if (k >= 7) == (kind == 'marine')
               for name in names.split('|')}
    pos = 100
    for j in range(count):
        record = db[start+j*size:start+(j+1)*size]
        begin = pos + 8
        pos = begin + 2*struct.unpack_from('>i', shp, pos+4)[0]
        name = record[33:287].strip().decode().title()
        if record[1:33].strip().lower() in (b'continent', b'ocean'):
            name = name.replace('Australia', 'Oceania').replace(' Ocean', '')
            number = NAMES.index(name.split()[-1] if kind == 'marine' else name)
        elif name in margins:
            number = margins[name]
        else:
            continue
        if struct.unpack_from('<i', shp, begin)[0] != 5:
            raise ValueError('Expected Polygon')
        parts, n = struct.unpack_from('<ii', shp, begin+36)
        offsets = np.frombuffer(shp, '<i4', parts, begin+44)
        xy = np.frombuffer(shp, '<f8', n*2, begin+44+4*parts).reshape(n, 2)
        yield number, np.split(xy, offsets[1:])


def contains(rings):
    """Even-odd scanline filling, including holes and split antimeridian polygons."""
    crossings = np.zeros((721, 1441), np.int32)
    for ring in rings:
        (x, y), (xx, yy) = ring[:-1].T, ring[1:].T
        lo = np.searchsorted(LAT, np.minimum(y, yy))
        hi = np.searchsorted(LAT, np.maximum(y, yy))
        edges = np.repeat(np.arange(len(lo)), hi-lo)
        if not len(edges):
            continue
        starts = np.cumsum(hi-lo)-(hi-lo)
        rows = lo[edges] + np.arange(len(edges)) - starts[edges]
        t = (LAT[rows]-y[edges]) / (yy[edges]-y[edges])
        cols = np.ceil(4*(x[edges]+t*(xx[edges]-x[edges])+180)).astype(int)
        np.add.at(crossings, (rows, cols.clip(0, 1440)), 1)
    return np.roll((crossings[:, :1440].cumsum(1) % 2).astype(bool), 720, axis=1)


def regions():
    y, x = np.broadcast_arrays(LAT[:, None], ((LON+180) % 360-180)[None, :])
    # First give every gap and offshore island a sector; mainland polygons take precedence.
    land = np.zeros(x.shape, dtype=np.uint8)
    land[(x < 60) & (x >= -26) & (y >= 35)] = 1
    land[(x >= -32) & (x < 59) & (y < 35)] = 2
    land[(x >= -169) & (x < -26)] = 3
    land[(x >= -92) & (x < -32) & (y < 11)] = 4
    land[(x >= -95) & (x <= -77.5) & (y >= 7)] = 3
    land[(x >= 34.5) & (x < 60) & (y >= 13)] = 0
    land[((x >= 130) | (x < -95)) & (y < 28)] = 5
    land[(x >= 105) & (y < -11)] = 5
    land[((x >= 165) | (x < -165)) & (y > 49) & (y < 55)] = 3
    land[y <= -60] = 6

    # Ocean sector extensions across marginal seas and gaps between polygons.
    divide = np.interp(y, [-60,-54,-20,0,8,18,32,45,66], [-67,-68,-70,-78,-80,-96,-110,-120,-145])
    sea = np.full(x.shape, 7, dtype=np.uint8)
    sea[(x >= divide) & (x < 20)] = 8
    sea[(x >= 20) & (x < np.where(y < -10, 147, 101))] = 9
    sea[(x >= 20) & (x < 60) & (y > 30)] = 8
    sea[y >= 66.5] = 10
    sea[y <= -60] = 11
    for kind, target in [('regions', land), ('marine', sea)]:
        for number, rings in polygons(kind):
            target[contains(rings)] = number
    # Suez separates Sinai from the African mainland.
    land[(x >= 32.5) & (x < 35) & (y > 27.5) & (y <= 31.5)] = 0
    sea[y <= -60] = 11
    return land, sea


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('examples/quarter/regions.npz'))
    args = p.parse_args()
    land, sea = regions()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, lat=LAT, lon=LON, land_id=land, sea_id=sea, names=NAMES)
    print(args.out, np.unique(land), np.unique(sea))
