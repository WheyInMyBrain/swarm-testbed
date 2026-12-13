use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::time::SimTimeNs;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DelayBufferError {
    #[error("delay buffer capacity must be greater than zero")]
    ZeroCapacity,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DelayedEntry<T> {
    delivery_time: SimTimeNs,
    seq_id: u64,
    payload: T,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimestampedDelayBuffer<T> {
    capacity: usize,
    next_seq_id: u64,
    dropped_overflow: u64,
    entries: VecDeque<DelayedEntry<T>>,
}

impl<T> TimestampedDelayBuffer<T> {
    pub fn new(capacity: usize) -> Result<Self, DelayBufferError> {
        if capacity == 0 {
            return Err(DelayBufferError::ZeroCapacity);
        }
        Ok(Self {
            capacity,
            next_seq_id: 0,
            dropped_overflow: 0,
            entries: VecDeque::with_capacity(capacity),
        })
    }

    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub const fn dropped_overflow(&self) -> u64 {
        self.dropped_overflow
    }

    /// Enqueues a payload to become available at `delivery_time`.
    /// If full, drops the oldest pending entry deterministically and increments `dropped_overflow`.
    pub fn push_at(&mut self, delivery_time: SimTimeNs, payload: T) -> u64 {
        if self.entries.len() >= self.capacity {
            let _ = self.entries.pop_front();
            self.dropped_overflow = self.dropped_overflow.saturating_add(1);
        }
        let seq_id = self.next_seq_id;
        self.next_seq_id = self.next_seq_id.wrapping_add(1);

        self.entries.push_back(DelayedEntry {
            delivery_time,
            seq_id,
            payload,
        });
        seq_id
    }

    /// Drains all entries with `delivery_time <= now`, sorted deterministically by
    /// `(delivery_time, seq_id)`. Undelivered future entries stay in the buffer.
    pub fn drain_ready(&mut self, now: SimTimeNs) -> Vec<T> {
        let mut ready: Vec<DelayedEntry<T>> = Vec::new();
        let mut remaining: VecDeque<DelayedEntry<T>> = VecDeque::with_capacity(self.entries.len());

        while let Some(entry) = self.entries.pop_front() {
            if entry.delivery_time <= now {
                ready.push(entry);
            } else {
                remaining.push_back(entry);
            }
        }

        self.entries = remaining;
        ready.sort_by(|a, b| {
            a.delivery_time
                .cmp(&b.delivery_time)
                .then_with(|| a.seq_id.cmp(&b.seq_id))
        });

        ready.into_iter().map(|e| e.payload).collect()
    }
}
