"""Simulated time. Stored in the sim_state row so it survives restarts; nothing ever sleeps.

Time moves only when asked (POST /simulation/advance, or a trace replay), and only forward.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app.broker.tables import SimState


class SimulatedClock:
    def __init__(self, session: Session, start: datetime) -> None:
        self.session = session
        # A restored database keeps its own time; `start` only seeds a fresh one.
        self.state = session.get(SimState, 1)
        if self.state is None:
            self.state = SimState(id=1, current_time=start, launch_attempts=0)
            session.add(self.state)
            session.flush()

    def now(self) -> datetime:
        return self.state.current_time

    def set_time(self, moment: datetime) -> None:
        if moment < self.state.current_time:
            raise ValueError(f"Simulated time cannot move backwards ({moment} < {self.state.current_time})")
        self.state.current_time = moment

    def advance_time(self, seconds: float = 0, minutes: float = 0) -> datetime:
        self.set_time(self.state.current_time + timedelta(seconds=seconds, minutes=minutes))
        return self.state.current_time
