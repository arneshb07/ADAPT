"""Virtual replay of the consolidated engine. No physical actuator I/O."""
from dataclasses import dataclass, field
from pathlib import Path
from hybrid_inspection import decode_upload
from accuracy_audit import read_image

@dataclass(frozen=True)
class ReplayItem:
    label: str
    path: Path | None = None
    payload: bytes | None = None

    def __post_init__(self):
        if (self.path is None) == (self.payload is None):
            raise ValueError('Exactly one image source is required')

    @property
    def external(self):
        return self.path is None

    def capture(self):
        return decode_upload(self.payload) if self.external else read_image(self.path)

@dataclass
class HybridCell:
    queue: list[ReplayItem]
    index: int = 0
    state: str = 'READY'
    sample: object = None
    result: dict | None = None
    records: list[dict] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    @property
    def current_item(self):
        return self.queue[self.index] if self.index < len(self.queue) else None

    @property
    def current_path(self):
        # Compatibility with ConveyorRunner; only a display label, not an I/O path.
        return Path(self.current_item.label) if self.current_item else None

    def advance(self, detector=None, *, alignment=False):
        item = self.current_item
        if self.state == 'COMPLETE': return
        if item is None:
            self.state = 'COMPLETE'; return
        if self.state == 'READY':
            self.sample = self.result = None
            self.state = 'TRIGGERED'
            self.events.append(f'Part {self.index + 1}: virtual sensor ON; belt stopped.')
        elif self.state == 'TRIGGERED':
            try:
                self.sample = item.capture()
                self.events.append('Virtual camera: image loaded.')
            except Exception as exc:
                self.sample = None
                self.events.append(f'Virtual capture unavailable: {exc}')
            self.state = 'CAPTURED'
        elif self.state == 'CAPTURED':
            if detector is None: raise RuntimeError('Calibrated hybrid model required')
            try:
                r = detector.inspect(self.sample, external=item.external, alignment=alignment)
                if r.get('decision') not in {'PASS','REVIEW'}:
                    raise ValueError('Unsupported screening decision')
                # Independent defense: unvalidated external acquisition must not route to PASS.
                if item.external:
                    r = dict(r, decision='REVIEW', reason='External acquisition unvalidated; manual review required')
                self.result = r
            except Exception as exc:
                self.result = dict(decision='REVIEW',candidate_decision='REVIEW',reason='Inspection unavailable; manual review required',errors=[str(exc)])
            self.state = 'INSPECTED'
            self.events.append('Actual inspection: ' + self.result['decision'] + '.')
        elif self.state == 'INSPECTED':
            r = self.result
            route = 'Development accept bin' if r['decision']=='PASS' and not item.external else 'Manual review hold'
            decision = 'PASS' if route=='Development accept bin' else 'REVIEW'
            self.records.append(dict(part=self.index+1,image=item.label,source='external' if item.external else 'dataset',decision=decision,virtual_route=route,
                **{k:r.get(k) for k in ('candidate_decision','ai_score','shape_score','color_score','joint_score','inspection_ms','reason')}, errors='; '.join(r.get('errors',[]))))
            self.state = 'ROUTED'
            self.events.append('Virtual routing: '+route+'.')
        elif self.state == 'ROUTED':
            self.index += 1
            self.sample = self.result = None
            self.state = 'READY' if self.current_item else 'COMPLETE'
            self.events.append('Next part ready.' if self.current_item else 'Batch complete.')
