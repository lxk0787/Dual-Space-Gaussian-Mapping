"""Reconstruct the correct text space of a saved object bank; never mix CLIPs."""
import hashlib
from pathlib import Path
import subprocess
import sys


def encoder_kind(provenance):
    provider=provenance.get('provider')
    if provider=='official_san_b16_single_frontend':return 'san'
    if provider in ('native_shared_naclip_region_and_pixel','pinned_naclip_encoder_local_completion'):
        return 'native_naclip'
    if provenance.get('model_name') and provenance.get('pretrained'):return 'open_clip'
    raise ValueError('unsupported or incomplete object-language encoder provenance')


def verify_sources(root,commit,sources):
    root=Path(root)
    if subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()!=commit:
        raise ValueError('text encoder upstream commit differs from saved bank')
    for relative,digest in sources.items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=digest:
            raise ValueError('text encoder source differs: '+relative)


def encode_queries(provenance,texts,*,device='cpu',cache_dir='/checkpoints/open_clip',prompt_template='a photo of a {text}'):
    import torch
    import torch.nn.functional as F
    kind=encoder_kind(provenance)
    if not texts or any(not isinstance(t,str) or not t.strip() for t in texts):
        raise ValueError('nonempty text queries required')
    if kind=='san':
        from .san_frontend import SAN_COMMIT,SAN_CHECKPOINT_SHA
        import importlib.metadata
        if importlib.metadata.version('open_clip_torch')!='2.16.0':
            raise RuntimeError('SAN query requires its isolated OpenCLIP 2.16.0 overlay')
        root=Path('/data/external/SAN')
        verify_sources(root,SAN_COMMIT,provenance['source_sha256'])
        checkpoint=provenance['checkpoint']
        if checkpoint['sha256']!=SAN_CHECKPOINT_SHA or hashlib.sha256(Path(checkpoint['path']).read_bytes()).hexdigest()!=SAN_CHECKPOINT_SHA:
            raise ValueError('SAN text weights differ from bank')
        sys.path.insert(0,str(root))
        import open_clip
        from san.model.clip_utils import LearnableBgOvClassifier,get_predefined_templates
        model=open_clip.create_model('ViT-B/16',pretrained='')
        classifier=LearnableBgOvClassifier(model,templates=get_predefined_templates('vild'))
        state=torch.load(checkpoint['path'],map_location='cpu')['model'];prefix='ov_classifier.'
        classifier.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
        del model,state
        classifier=classifier.to(device)
        # Official PredefinedOvClassifier.train intentionally returns None.
        # Calling eval is valid, chaining/assigning its result is not.
        classifier.eval()
        with torch.inference_mode():features=classifier(list(texts)).float().cpu().numpy()
        prompts=['official SAN vild ensemble: '+t for t in texts]
    elif kind=='native_naclip':
        root=Path('/data/external/RayFronts')
        verify_sources(root,provenance['upstream_commit'],provenance['source_sha256'])
        path=Path(provenance['checkpoint'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=provenance['checkpoint_sha256']:
            raise ValueError('NACLIP text weights differ from bank')
        from .native_local_clip import NativeNACLIPLocalEncoder
        encoder=NativeNACLIPLocalEncoder(texts,checkpoint=path,device=device,
                                        gaussian_sigma=provenance.get('gaussian_sigma',5.))
        features=F.normalize(encoder.text.float(),dim=-1).cpu().numpy()
        prompts=['official NACLIP template ensemble: '+t for t in texts]
    else:
        import open_clip
        model,_,_=open_clip.create_model_and_transforms(str(provenance['model_name']),
            pretrained=str(provenance['pretrained']),device=device,
            precision='fp16' if device.startswith('cuda') else 'fp32',cache_dir=str(cache_dir))
        tokenizer=open_clip.get_tokenizer(str(provenance['model_name']),cache_dir=str(cache_dir))
        prompts=[prompt_template.format(text=t) for t in texts]
        with torch.inference_mode():features=F.normalize(model.eval().encode_text(tokenizer(prompts).to(device)).float(),dim=-1).cpu().numpy()
    return features,prompts,dict(encoder_kind=kind,visual_forward_performed=False,
        prompt_policy='saved official ensemble' if kind!='open_clip' else prompt_template)
