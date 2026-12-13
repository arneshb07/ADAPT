"""Cooperative automatic replay; retain the latest inspection for display."""
from dataclasses import dataclass
from simulation.virtual_cell import VirtualCell


@dataclass
class ConveyorRunner:
    cell: VirtualCell
    running: bool = False
    last_sample: object = None
    last_result: object = None
    last_path: object = None

    def start(self):
        self.running = self.cell.state != 'COMPLETE' and bool(self.cell.queue)

    def pause(self):
        self.running = False

    def advance(self, detector=None, **settings):
        if self.cell.state == 'CAPTURED' and detector is None:
            raise RuntimeError('Detector required before inspection')
        self.cell.advance(detector, **settings)
        if self.cell.state == 'INSPECTED':
            self.last_sample = self.cell.sample
            self.last_result = self.cell.result
            self.last_path = self.cell.current_path
        if self.cell.state == 'COMPLETE':
            self.pause()

    def tick(self, detector=None, **settings):
        if self.running:
            self.advance(detector, **settings)
