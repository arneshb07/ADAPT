"""Virtual event-boundary interlocks. No physical safety functionality."""
from dataclasses import dataclass
from simulation.conveyor_runner import ConveyorRunner


@dataclass
class SafetyRunner(ConveyorRunner):
    fault: str | None = None
    camera_fault_armed: bool = False

    def trip(self, fault='OPERATOR_STOP'):
        if fault not in {'OPERATOR_STOP', 'CONVEYOR_JAM', 'CAMERA_UNAVAILABLE'}:
            raise ValueError('Unknown virtual fault')
        if self.cell.state == 'COMPLETE' or self.fault is not None:
            return
        self.pause()
        self.fault = fault
        self.cell.events.append(f'VIRTUAL INTERLOCK: {fault}; progression and routing inhibited.')

    def arm_camera_fault(self):
        if not self.fault and self.cell.state in {'READY', 'TRIGGERED'}:
            self.camera_fault_armed = True
            self.cell.events.append('Injected camera fault armed for next capture.')

    def reset_interlock(self):
        if self.fault is None:
            return
        previous = self.fault
        self.fault = None
        self.camera_fault_armed = False
        self.pause()
        self.cell.events.append(f'Virtual interlock reset ({previous}); paused; explicit restart required.')

    def start(self):
        if not self.fault:
            super().start()

    def advance(self, detector=None, **settings):
        if self.fault:
            return
        if self.cell.state == 'TRIGGERED' and self.camera_fault_armed:
            self.camera_fault_armed = False
            self.trip('CAMERA_UNAVAILABLE')
            return
        super().advance(detector, **settings)
        if self.cell.state == 'CAPTURED' and self.cell.sample is None:
            # Retry capture, never route an unreadable image after resetting.
            self.cell.state = 'TRIGGERED'
            self.trip('CAMERA_UNAVAILABLE')
