#!/usr/bin/env python3
"""Bounded public-dataset download; never retrieves the whole repository.

First --stage metadata inspects official label names and archive structure.
--stage download fetches only the six predeclared archives per environment.
--stage extract verifies download hashes and safely extracts without overwrite.
No stage rewrites labels or claims that semantic labels are instance ground truth.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import shutil
import stat
from pathlib import PurePosixPath


def plan(config, catalog):
    sizes = {}
    for line in Path(catalog).read_text().splitlines():
        name, size, unit = line.split()
        if unit != 'G':
            raise ValueError('unsupported catalog size unit')
        sizes[name] = float(size) * 1e9
    result = []
    for env in config['new_heldout_environments']:
        prefix = f'{env}/{config["sequence"]}'
        names = [f'{prefix}/{modality}_lcam_front.zip' for modality in ['image', 'depth', 'seg']]
        names += [f'{prefix}/metadata.zip', f'{env}/seg_labels.zip', f'{env}/{env}_sem_pcd.zip']
        for name in names:
            result.append(dict(environment=env, filename=name, approximate_bytes=sizes[name]))
    return result


def safe_extract(archive, destination):
    """Never trust archive member paths or overwrite an existing extraction."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        entries = []
        for member in z.infolist():
            relative = PurePosixPath(member.filename)
            if (relative.is_absolute() or '..' in relative.parts or '\\' in member.filename
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError('unsafe archive member: '+member.filename)
            target = destination.joinpath(*relative.parts)
            if destination not in target.resolve().parents:
                raise ValueError('archive member escapes destination')
            if target.exists() and not member.is_dir():
                raise FileExistsError('refuse to overwrite: '+str(target))
            entries.append((member,target))
        for member,target in entries:
            if member.is_dir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src,dst,1<<20)
    return len(entries)


def extract_downloaded(out):
    download = json.loads((out/'download_manifest.json').read_text())
    result = dict(dataset_revision=download['dataset_revision'], files=[], failures=[], evaluation_complete=False)
    if download['failures'] or any(r.get('status') != 'downloaded' for r in download['files']):
        raise ValueError('all bounded archives must download successfully before extraction')
    manifest = out/'extract_manifest.json'
    for r in download['files']:
        archive = Path(r['path'])
        digest = hashlib.sha256()
        with archive.open('rb') as stream:
            for block in iter(lambda: stream.read(4<<20),b''): digest.update(block)
        if digest.hexdigest() != r['sha256']: raise ValueError('archive hash changed: '+str(archive))
        destination = out/'extracted'/Path(r['filename']).parent
        try:
            count = safe_extract(archive,destination)
            result['files'].append(dict(filename=r['filename'],destination=str(destination),members=count,status='extracted'))
        except Exception as e:
            result['failures'].append(dict(filename=r['filename'],error=str(e)))
        manifest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(manifest=str(manifest),failures=len(result['failures']))))
    if result['failures']: raise SystemExit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=Path('configs/benchmark/tartanground_expansion_v1.json'))
    p.add_argument('--catalog', type=Path, default=Path('/data/external/tartanairpy/tartanair/download_ground_files.txt'))
    p.add_argument('--stage', choices=['plan', 'metadata', 'download', 'extract'], default='plan')
    p.add_argument('--revision', help='Pinned dataset commit; metadata stage resolves and records it if omitted')
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    files = plan(config, a.catalog)
    out = Path(config['destination'])
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'extract':
        extract_downloaded(out)
        return
    result = dict(stage=a.stage, files=files, failures=[],
                  config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
                  catalog_sha256=hashlib.sha256(a.catalog.read_bytes()).hexdigest(),
                  estimated_bytes=sum(r['approximate_bytes'] for r in files),
                  evaluation_complete=False)
    manifest = out / f'{a.stage}_manifest.json'
    if a.stage != 'plan':
        from huggingface_hub import HfApi, hf_hub_download
        if a.stage == 'download' and not a.revision:
            raise ValueError('download requires the previously audited --revision')
        revision = a.revision or next(x.target_commit for x in HfApi().list_repo_refs(
            config['source'], repo_type='dataset').branches if x.name == 'main')
        result['dataset_revision'] = revision
        for r in files:
            if a.stage == 'metadata' and not r['filename'].endswith(('metadata.zip', 'seg_labels.zip')):
                continue
            try:
                f = Path(hf_hub_download(repo_id=config['source'], repo_type='dataset', revision=revision,
                                        filename=r['filename'], local_dir=out/'archives'))
                h = hashlib.sha256()
                with f.open('rb') as stream:
                    for block in iter(lambda: stream.read(4 << 20), b''):
                        h.update(block)
                r.update(path=str(f), bytes=f.stat().st_size, sha256=h.hexdigest(), status='downloaded')
                if r['filename'].endswith(('metadata.zip', 'seg_labels.zip')):
                    with zipfile.ZipFile(f) as z:
                        r['archive_members'] = [dict(name=n.filename, bytes=n.file_size) for n in z.infolist()]
                        r['label_documents'] = {n.filename: json.loads(z.read(n)) for n in z.infolist()
                                                if n.filename.endswith('.json') and 'label' in n.filename
                                                and n.file_size <= 2_000_000}
            except Exception as e:
                r['status'] = 'failed'
                result['failures'].append(dict(filename=r['filename'], error=str(e)))
            manifest.write_text(json.dumps(result, indent=2) + '\n')
    manifest.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(manifest=str(manifest), estimated_bytes=result['estimated_bytes'],
                         revision=result.get('dataset_revision'), failures=len(result['failures']))))
    if result['failures']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
