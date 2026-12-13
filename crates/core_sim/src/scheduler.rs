use std::cmp::Reverse;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rng::AgentId;
use crate::time::SimTimeNs;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DomainChannel {
    Physics1000Hz,
    Estimation100Hz,
    Perception20Hz,
    Comms50Hz,
}

impl DomainChannel {
    pub const fn period_ns(self) -> u64 {
        match self {
            Self::Physics1000Hz => 1_000_000,    // 1 ms
            Self::Estimation100Hz => 10_000_000, // 10 ms
            Self::Perception20Hz => 50_000_000,  // 50 ms
            Self::Comms50Hz => 20_000_000,       // 20 ms
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimEventKind {
    PeriodicTick {
        channel: DomainChannel,
    },
    AgentWake {
        agent_id: AgentId,
        channel: DomainChannel,
    },
    BarrierCheck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledEvent {
    pub due_time: SimTimeNs,
    pub seq_id: u64,
    pub kind: SimEventKind,
}

impl Ord for ScheduledEvent {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.due_time
            .cmp(&other.due_time)
            .then_with(|| self.seq_id.cmp(&other.seq_id))
    }
}

impl PartialOrd for ScheduledEvent {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SchedulerError {
    #[error("event due_time {due_ns} is earlier than current sim time {now_ns}")]
    EventInPast { due_ns: u64, now_ns: u64 },
    #[error("scheduler sequence counter overflowed u64::MAX")]
    SequenceOverflow,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct EventScheduler {
    now: SimTimeNs,
    next_seq_id: u64,
    heap: BinaryHeap<Reverse<ScheduledEvent>>,
    dispatched_count: u64,
}

impl EventScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn now(&self) -> SimTimeNs {
        self.now
    }

    pub const fn dispatched_count(&self) -> u64 {
        self.dispatched_count
    }

    pub fn pending_len(&self) -> usize {
        self.heap.len()
    }

    pub fn schedule_at(
        &mut self,
        due_time: SimTimeNs,
        kind: SimEventKind,
    ) -> Result<u64, SchedulerError> {
        if due_time < self.now {
            return Err(SchedulerError::EventInPast {
                due_ns: due_time.0,
                now_ns: self.now.0,
            });
        }
        let seq_id = self.next_seq_id;
        self.next_seq_id = self
            .next_seq_id
            .checked_add(1)
            .ok_or(SchedulerError::SequenceOverflow)?;

        self.heap.push(Reverse(ScheduledEvent {
            due_time,
            seq_id,
            kind,
        }));
        Ok(seq_id)
    }

    pub fn schedule_after(
        &mut self,
        delay_ns: u64,
        kind: SimEventKind,
    ) -> Result<u64, SchedulerError> {
        let due_time = SimTimeNs(self.now.0.saturating_add(delay_ns));
        self.schedule_at(due_time, kind)
    }

    /// Registers recurring periodic ticks in `[start_time, end_time)`.
    pub fn schedule_periodic(
        &mut self,
        channel: DomainChannel,
        start_time: SimTimeNs,
        end_time: SimTimeNs,
    ) -> Result<usize, SchedulerError> {
        let period = channel.period_ns();
        let mut t = start_time.0;
        let mut count = 0_usize;
        while t < end_time.0 {
            let _ = self.schedule_at(SimTimeNs(t), SimEventKind::PeriodicTick { channel })?;
            count += 1;
            match t.checked_add(period) {
                Some(next_t) => t = next_t,
                None => break,
            }
        }
        Ok(count)
    }

    /// Pops the next event with `due_time <= max_time`, advancing `self.now` to `event.due_time`.
    pub fn pop_next_until(&mut self, max_time: SimTimeNs) -> Option<ScheduledEvent> {
        let top_due = self.heap.peek()?.0.due_time;
        if top_due > max_time {
            return None;
        }
        let Reverse(ev) = self.heap.pop()?;
        if ev.due_time > self.now {
            self.now = ev.due_time;
        }
        self.dispatched_count = self.dispatched_count.saturating_add(1);
        Some(ev)
    }

    /// Advances `now` to `target_time` without popping future events beyond `target_time`.
    pub fn advance_clock_to(&mut self, target_time: SimTimeNs) {
        if target_time > self.now {
            self.now = target_time;
        }
    }
}
