"""Step-driven, single-part software-in-the-loop controller."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from src.inspection_pipeline import inspect_part

ROUTES = {'PASS': 'Accept bin', 'REVIEW': 'Manual review hold', 'FAIL': 'Reject bin'}


@dataclass
class VirtualCell:
    reference_path: Path
    queue: list[Path]
    index: int = 0
    state: str = 'READY'
    sample: object = None
    result: object = None
    records: list[dict] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    @property
    def current_path(self):
        return self.queue[self.index] if self.index < len(self.queue) else None

    def advance(self, detector, **settings):
        """Advance exactly one event; route only after a completed decision."""
        if self.state == 'COMPLETE':
            return
        if self.current_path is None:
            self.state = 'COMPLETE'
            return
        if self.state == 'READY':
            self.sample = None
            self.result = None
            self.state = 'TRIGGERED'
            self.events.append(f'Part {self.index + 1}: virtual sensor ON; belt stopped.')
        elif self.state == 'TRIGGERED':
            self.sample = cv2.imread(str(self.current_path), cv2.IMREAD_COLOR)
            self.state = 'CAPTURED'
            self.events.append('Virtual camera: image loaded.' if self.sample is not None
                               else 'Virtual camera: image unavailable.')
        elif self.state == 'CAPTURED':
            reference = cv2.imread(str(self.reference_path), cv2.IMREAD_COLOR)
            self.result = inspect_part(reference, self.sample, detector, **settings)
            self.state = 'INSPECTED'
            self.events.append(f'Actual inspection: {self.result.decision}.')
        elif self.state == 'INSPECTED':
            decision = self.result.decision
            route = ROUTES[decision]
            self.records.append({'part': self.index + 1,
                'image': self.current_path.parent.name + '/' + self.current_path.name,
                'decision': decision, 'virtual_route': route,
                'anomaly_score': self.result.anomaly_score,
                'inspection_ms': self.result.elapsed_ms,
                'reason': self.result.reason})
            self.state = 'ROUTED'
            self.events.append(f'Virtual routing: {route}.')
        elif self.state == 'ROUTED':
            self.index += 1
            self.sample = self.result = None
            self.state = 'READY' if self.current_path is not None else 'COMPLETE'
            self.events.append('Next part ready.' if self.state == 'READY' else 'Batch complete.')
