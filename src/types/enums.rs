#![allow(non_camel_case_types)]
use serde::{Deserialize, Serialize};
use std::convert::TryFrom;
use std::fmt;

/// Memory importance levels (0-10). Higher = slower decay / higher retrieval priority.
///
/// Values intentionally match the Python constants:
/// - CRITICAL = 10
/// - VERY_HIGH = 8
/// - HIGH = 6
/// - MEDIUM = 5
/// - LOW = 3
/// - VERY_LOW = 1
/// - EPHEMERAL = 0
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub enum MemoryImportance {
    /// Never decay, always retrieve first.
    CRITICAL = 10,
    /// Extremely slow decay, high priority.
    VERY_HIGH = 8,
    /// Slow decay, above average priority.
    HIGH = 6,
    /// Normal decay rate, average priority.
    MEDIUM = 5,
    /// Faster decay, below average priority.
    LOW = 3,
    /// Fast decay, low priority.
    VERY_LOW = 1,
    /// Immediate decay candidate.
    EPHEMERAL = 0,
}

impl MemoryImportance {
    /// Convert a 0..=10 score to an importance level using defined thresholds.
    pub fn from_score(score: f64) -> Self {
        if score >= 9.0 {
            MemoryImportance::CRITICAL
        } else if score >= 7.0 {
            MemoryImportance::VERY_HIGH
        } else if score >= 5.5 {
            MemoryImportance::HIGH
        } else if score >= 4.0 {
            MemoryImportance::MEDIUM
        } else if score >= 2.0 {
            MemoryImportance::LOW
        } else if score >= 0.5 {
            MemoryImportance::VERY_LOW
        } else {
            MemoryImportance::EPHEMERAL
        }
    }

    /// Numeric value (0-10) matching the Python `.value`.
    pub fn value(self) -> u8 {
        self as u8
    }
}

impl From<MemoryImportance> for u8 {
    fn from(m: MemoryImportance) -> Self {
        m as u8
    }
}

impl TryFrom<u8> for MemoryImportance {
    type Error = &'static str;

    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            10 => Ok(MemoryImportance::CRITICAL),
            8 => Ok(MemoryImportance::VERY_HIGH),
            6 => Ok(MemoryImportance::HIGH),
            5 => Ok(MemoryImportance::MEDIUM),
            3 => Ok(MemoryImportance::LOW),
            1 => Ok(MemoryImportance::VERY_LOW),
            0 => Ok(MemoryImportance::EPHEMERAL),
            _ => Err("invalid MemoryImportance value"),
        }
    }
}

impl fmt::Display for MemoryImportance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            MemoryImportance::CRITICAL => "CRITICAL",
            MemoryImportance::VERY_HIGH => "VERY_HIGH",
            MemoryImportance::HIGH => "HIGH",
            MemoryImportance::MEDIUM => "MEDIUM",
            MemoryImportance::LOW => "LOW",
            MemoryImportance::VERY_LOW => "VERY_LOW",
            MemoryImportance::EPHEMERAL => "EPHEMERAL",
        };
        write!(f, "{}", s)
    }
}

/// Lifecycle states for a memory item.
///
/// Serialized as the variant name (e.g., `"ACTIVE"`) for interoperability with the
/// existing Python serialization which uses `Enum.name`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryState {
    /// Normal, accessible memory.
    ACTIVE,
    /// Being merged with other memories.
    CONSOLIDATING,
    /// Marked for decay, still accessible.
    DECAYING,
    /// Moved to long-term storage.
    ARCHIVED,
    /// Soft-deleted, pending cleanup.
    DELETED,
}

/// Types of memory evolution events.
///
/// Serialized as the variant name (e.g., `"CONSOLIDATION"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvolutionType {
    /// Multiple memories merged.
    CONSOLIDATION,
    /// Memory strengthened by access.
    REINFORCEMENT,
    /// Memory weakened over time.
    DECAY,
    /// Memory restored from archive.
    REHYDRATION,
    /// Memory updated with new information.
    CORRECTION,
    /// New memory created from existing memories.
    SYNTHESIS,
    /// Low-value memory removed.
    PRUNING,
}
