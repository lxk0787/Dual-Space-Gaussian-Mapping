"""ROS2 image CDR decoding without ROS, and source integrity gates.

Never opens an original database in writable mode or updates source metadata.
Neither message order nor SQLite receive time is used for RGB-D association.
"""
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np

RGB = '/camera/color/image_raw'
DEPTH = '/camera/depth/image_raw'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def stamp_ns(blob):
    if len(blob) < 12 or blob[:2] not in (b'\x00\x01', b'\x00\x00'):
        raise ValueError('Unsupported or truncated CDR encapsulation')
    sec, ns = struct.unpack_from(('<' if blob[1] else '>') + 'iI', blob, 4)
    if not 0 <= ns < 10**9: raise ValueError('Invalid timestamp')
    return sec * 10**9 + ns


def decode_image(blob):
    endian = '<' if blob[1] else '>'; offset = 12
    def align(n):
        nonlocal offset
        offset += (-(offset - 4)) % n
    def u32():
        nonlocal offset
        align(4); result = struct.unpack_from(endian+'I', blob, offset)[0]; offset += 4
        return result
    def string():
        nonlocal offset
        length = u32()
        if length < 1 or offset + length > len(blob): raise ValueError('Truncated CDR string')
        value = blob[offset:offset+length]
        if value[-1] != 0: raise ValueError('CDR string not null terminated')
        offset += length; return value[:-1].decode()
    timestamp = stamp_ns(blob); frame = string(); h = u32(); w = u32(); encoding = string()
    big = blob[offset]; offset += 1; step = u32(); size = u32()
    if h <= 0 or w <= 0 or size != h*step or offset+size != len(blob):
        raise ValueError('Image payload dimensions/length mismatch')
    raw = np.frombuffer(blob, np.uint8, count=size, offset=offset).reshape(h, step)
    if encoding in ('rgb8', 'bgr8'):
        if step < w*3: raise ValueError('Short RGB stride')
        image = raw[:, :w*3].reshape(h, w, 3).copy()
        if encoding == 'bgr8': image = image[:, :, ::-1].copy()
    elif encoding == '16UC1':
        if step < w*2: raise ValueError('Short depth stride')
        image = raw[:, :w*2].copy().reshape(-1).view('>u2' if big else '<u2').reshape(h, w).astype(np.uint16)
    else: raise ValueError('Unsupported image encoding: '+encoding)
    return timestamp, image, dict(frame=frame, encoding=encoding, step=step)


def readonly_db(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro&immutable=1', uri=True)


def audit(source, output, *, hash_files=True):
    import yaml
    source = Path(source).resolve(); output = Path(output).resolve()
    if output == source or source in output.parents: raise ValueError('Output must not be inside source')
    metadata = yaml.safe_load((source/'bag/metadata.yaml').read_text())['rosbag2_bagfile_information']
    expected = metadata['relative_file_paths']; records = []; errors = []
    recorded_hashes = {}
    for filename in ['SOURCE_SHA256SUMS', 'RETAINED_SHA256SUMS']:
        p = source/'analysis'/filename
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    h, name = line.split(maxsplit=1); recorded_hashes[name.lstrip('* ')] = h
    for filename in expected:
        path = source/'bag'/filename; row = dict(file=filename, exists=path.is_file())
        if not path.is_file(): errors.append(dict(file=filename, error='missing')); records.append(row); continue
        stat = path.stat(); row['bytes'] = stat.st_size
        try:
            with readonly_db(path) as db:
                row['quick_check'] = db.execute('PRAGMA quick_check').fetchone()[0]
                if row['quick_check'] != 'ok': raise ValueError(row['quick_check'])
                row['messages'] = db.execute('SELECT count(*) FROM messages').fetchone()[0]
            if hash_files:
                row['sha256'] = sha256(path)
                reference = recorded_hashes.get('bag/'+filename)
                row['reference_matches'] = None if reference is None else reference == row['sha256']
                if reference is not None and reference != row['sha256']: raise ValueError('SHA256 mismatch')
            after = path.stat()
            if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('Source changed while auditing, probably still uploading')
        except (sqlite3.Error, ValueError, OSError) as e:
            errors.append(dict(file=filename, error=str(e)))
        records.append(row)
    result = dict(schema='go2w_source_audit_v1', source=str(source), expected_parts=len(expected),
        present_parts=sum(r['exists'] for r in records), records=records, errors=errors,
        valid=not errors, source_modified=False, depth_unit_m=.001, synchronization='header stamp, unique nearest <=20ms')
    atomic_json(output/'source_audit.json', result)
    return result


def image_index(source):
    rows = []
    for path in sorted((Path(source)/'bag').glob('*.db3'), key=lambda p:int(p.stem.split('_')[-1])):
        with readonly_db(path) as db:
            topics = {i:n for i,n in db.execute('SELECT id,name FROM topics') if n in (RGB, DEPTH)}
            for tid in topics:
                for mid, prefix in db.execute('SELECT id,substr(data,1,12) FROM messages WHERE topic_id=? ORDER BY id', (tid,)):
                    rows.append(dict(topic=topics[tid], stamp_ns=stamp_ns(prefix), bag=path.name, message_id=mid))
    return rows


def pair_images(index, tolerance_ns=20_000_000):
    rgb = sorted((r for r in index if r['topic']==RGB), key=lambda r:r['stamp_ns'])
    depth = sorted((r for r in index if r['topic']==DEPTH), key=lambda r:r['stamp_ns'])
    stamps = np.asarray([r['stamp_ns'] for r in depth], np.int64); used = set(); paired = []; rejected = []
    for i,r in enumerate(rgb):
        j = int(np.searchsorted(stamps, r['stamp_ns'])); candidates=[k for k in (j-1,j) if 0<=k<len(depth)]
        if not candidates: rejected.append(dict(index=i, reason='no depth')); continue
        k = min(candidates, key=lambda k:(abs(int(stamps[k])-r['stamp_ns']), k))
        delta = int(stamps[k])-r['stamp_ns']
        if abs(delta)>tolerance_ns or k in used:
            rejected.append(dict(index=i, reason='outside tolerance or reused depth')); continue
        used.add(k); paired.append(dict(index=i, rgb=r, depth=depth[k], delta_ns=delta))
    return paired, rejected


def read_message(source, record):
    with readonly_db(Path(source)/'bag'/record['bag']) as db:
        return db.execute('SELECT data FROM messages WHERE id=?', (record['message_id'],)).fetchone()[0]


def export(source, output):
    import cv2
    source = Path(source).resolve(); output = Path(output).resolve()
    receipt = json.loads((output/'source_audit.json').read_text())
    if not receipt['valid']: raise ValueError('Complete source audit required before export')
    if (output/'export_manifest.json').exists(): raise FileExistsError('Preserve completed export; use new output')
    pairs, rejected = pair_images(image_index(source))
    for name in ['rgb','depth']: (output/name).mkdir(parents=True, exist_ok=True)
    start = pairs[0]['rgb']['stamp_ns']; frames=[]
    for row in pairs:
        i = row['index']; paths=[]
        for name in ['rgb','depth']:
            timestamp, image, meta = decode_image(read_message(source, row[name]))
            if timestamp != row[name]['stamp_ns']: raise ValueError('Header/index mismatch')
            path=output/name/f'{i:06d}.png'
            image = image[:,:,::-1] if name=='rgb' else image
            if not cv2.imwrite(str(path), image): raise OSError(path)
            paths.append(dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size))
        frames.append(dict(frame_id=i, stamp_ns=row['rgb']['stamp_ns'], elapsed_s=(row['rgb']['stamp_ns']-start)/1e9,
                           delta_ns=row['delta_ns'], rgb=paths[0], depth=paths[1]))
        if (i+1)%200==0:
            atomic_json(output/'export_progress.json',dict(frames=i+1,total=len(pairs)))
            print('exported', source.name, i+1, '/', len(pairs), flush=True)
    calibration=json.loads((source/'calibration.json').read_text())
    result=dict(schema='go2w_lossless_rgbd_v1',source=str(source),source_audit_sha256=sha256(output/'source_audit.json'),
        calibration=calibration,frames=frames,rejected=rejected,depth_scale_m=.001,source_images_modified=False,
        lens_policy='Original registered pixels preserved; no unverified RGB-only distortion remap')
    atomic_json(output/'export_manifest.json',result)
    return result
