#!/usr/bin/env python3
"""Caption-only +EventWeaver generation: the event condition is replaced by the time plan of the event span planner; everything else is byte for byte the Oracle version.

No existing generation tool is changed (their sha256 is locked by the 20-seed plans): before calling the original tool's run, this tool replaces the
event dataset class of the arm with a subclass -- the parent is constructed as usual (caption pool, text rows, batch layout and seeds unchanged); afterwards `.events`
is replaced as a whole by the events of the plan (all in-vocabulary parser events + planner windows), and the new event texts are added to the row table of the same frozen text cache.
startup.json / DONE.json additionally get a caption_only block and a changed condition_origin.

  derive --src <existing +EventWeaver plan directory> --out <new directory> --event-plan <planner run>/plans/test_seed<K>.jsonl
  run --plan <new directory>/plan.json [--device cuda|cpu]
Supported source plans: cmdm_event (scripts/generate_cmdm_event.py), motionlab_event (scripts/generate_motionlab_event.py),
part-latent +EventWeaver (scripts/generate_part_latent.py, schema eventweaver.d1.generation.v1, e1 arm only).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from eventweaver import paths as _paths  # noqa: E402

ORIGIN = 'Caption + Caption-only planned Event (event span planner; no test motion read)'
TARGETS = {'eventweaver.d1.cmdm_event_generation.v1': ('generate_cmdm_event', 'cmdm_event'),
           'eventweaver.d1.motionlab_event_generation.v1': ('generate_motionlab_event', 'motionlab_event'),
           'eventweaver.d1.generation.v1': ('generate_part_latent', 'e1')}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_plan_rows(path):
    rows = [json.loads(s) for s in open(path)]
    by = {r['sample_id']: r for r in rows}
    if len(by) != len(rows):
        raise ValueError('duplicate sample_id in the plan')
    return by


def check_plan_against_test(by):
    idx = [json.loads(s) for s in open(_paths.data_root() / 'datasets/long_sequence/test/index.jsonl')]
    if set(by) != {r['sample_id'] for r in idx}:
        raise ValueError('the time plan and the test pool have different sample_id sets')
    for r in idx:
        p = by[r['sample_id']]
        if p['T'] != r['length']:
            raise ValueError(f'{r["sample_id"]}: plan T {p["T"]} != length {r["length"]}')
        for e in p['events']:
            if not (isinstance(e['start'], int) and isinstance(e['end'], int) and 0 <= e['start'] < e['end'] <= p['T']):
                raise ValueError(f'{r["sample_id"]}: invalid window {e}')
    return dict(rows=len(idx), events=sum(len(p['events']) for p in by.values()),
                rows_with_events=sum(bool(p['events']) for p in by.values()))


def planned_events(by, key, length):
    from eventweaver.fusion.conditions import EventCondition, map_parts
    p = by[key]
    if p['T'] != length:
        raise ValueError(f'{key}: plan length mismatch')
    out = []
    for e in p['events']:
        parts, unsupported = map_parts(e['parts_hint'], space='judge_internal')
        if unsupported:
            raise ValueError(f'{key}: unsupported parts {unsupported}')
        out.append(EventCondition(f'{key}#plan{e["event_idx"]:03d}',   # zero-padded: compile_conditions sums in event_id string order
                                   int(e['start']), int(e['end']), parts, e['local_text'],
                                  dict(condition_origin=ORIGIN, head=e['head'], parts_hint=e['parts_hint'],
                                       part_space='judge_internal', window_source='event_span_planner')))
    return out


def install(parent, by):
    """Returns a subclass of parent: after construction, .events is replaced by the plan and event_text_rows is extended."""
    class Planned(parent):
        def __init__(self, unit, split, cache, *a, **k):
            super().__init__(unit, split, cache, *a, **k)
            if split != 'test':
                raise ValueError('caption-only plans are for test only')
            lengths = {r['key']: r['length'] for r in self.rows}
            if set(lengths) != set(self.events) or set(lengths) != set(by):
                raise ValueError('plan rows do not match the dataset rows')
            self.oracle_coverage = dict(self.coverage)
            self.events = {k: planned_events(by, k, n) for k, n in lengths.items()}
            texts = sorted({e.text for v in self.events.values() for e in v} - set(self.event_text_rows))
            self.event_text_rows.update(zip(texts, cache.rows_for(texts)))   # same frozen cache; a missing text raises
            self.coverage = dict(samples=len(lengths), events=sum(map(len, self.events.values())),
                                 samples_without_events=sum(not v for v in self.events.values()),
                                 condition_origin=ORIGIN)
    Planned.__name__ = parent.__name__
    return Planned


def derive(a):
    src = a.src.resolve(); out = a.out.resolve()
    if out.exists():
        raise ValueError('The output directory must not exist yet')
    p = json.loads((src / 'plan.json').read_text())
    if p['schema'] not in TARGETS:
        raise ValueError(f'unsupported source plan {p["schema"]}')
    by = load_plan_rows(a.event_plan)
    stats = check_plan_against_test(by)
    seeds = {r['plan_seed'] for r in by.values()}
    if seeds != {p['seed']}:
        raise ValueError(f'time-plan seeds {seeds} differ from the generation seed {p["seed"]} (seed K uses planner seed K)')
    man = Path(a.event_plan).resolve().parent / 'MANIFEST.json'
    m = json.loads(man.read_text())
    if m['files'][Path(a.event_plan).name] != sha(a.event_plan):
        raise ValueError('time-plan file does not match MANIFEST')
    _, arm = TARGETS[p['schema']]
    if arm == 'e1':
        p['arms'] = {'e1': dict(p['arms']['e1'])}
    p['created_utc'] = utc()
    p['derived_from'] = dict(plan=str(src / 'plan.json'), plan_sha256=sha(src / 'plan.json'))
    p['condition_origin'] = ORIGIN
    ep_abs = Path(a.event_plan).resolve()
    p['event_plan'] = dict(path=str(ep_abs), sha256=sha(a.event_plan), plan_seed=p['seed'],
                           manifest_sha256=sha(man), planner_checkpoint_sha256=m['checkpoint_sha256'], **stats)
    out.mkdir(parents=True)
    for name in ('samples.json', 'batches.json'):
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    (out / 'plan.json').write_text(json.dumps(p, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(out=str(out), arm=arm, seed=p['seed'], **stats), ensure_ascii=False))


def run(a):
    plan_path = a.plan.resolve()
    p = json.loads(plan_path.read_text())
    ep = p.get('event_plan')
    if p.get('condition_origin') != ORIGIN or not ep or sha(ep['path']) != ep['sha256']:
        raise ValueError('not a caption-only plan, or the time-plan file has changed')
    by = load_plan_rows(ep['path'])
    modname, arm = TARGETS[p['schema']]
    mod = importlib.import_module(modname)
    if arm == 'cmdm_event':
        import eventweaver.backbones.part_latent.event_fusion.data as FD
        FD.FusionDataset = install(FD.FusionDataset, by)
    elif arm == 'motionlab_event':
        M = mod.ml_event()
        M.EventFrameDataset = install(M.EventFrameDataset, by)
    else:
        import eventweaver.backbones.part_latent.event_fusion.baseline as BL
        BL.BaselineDataset = install(BL.BaselineDataset, by)
    orig_write = mod.write_json

    def write_json(path, obj):
        if Path(path).name in ('startup.json', 'DONE.json') and isinstance(obj, dict):
            obj = dict(obj, condition_origin=ORIGIN, caption_only=dict(event_plan=ep, wrapper_sha256=sha(__file__)))
        return orig_write(path, obj)
    mod.write_json = write_json
    if arm == 'e1':
        return mod.run(plan_path, 'e1', a.device)
    return mod.run(plan_path, a.device)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    d = sp.add_parser('derive'); d.add_argument('--src', type=Path, required=True); d.add_argument('--out', type=Path, required=True)
    d.add_argument('--event-plan', type=Path, required=True)
    r = sp.add_parser('run'); r.add_argument('--plan', type=Path, required=True); r.add_argument('--device', default='cuda')
    a = ap.parse_args()
    sys.exit(derive(a) if a.cmd == 'derive' else (run(a) or 0))
