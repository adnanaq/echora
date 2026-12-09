//! The number of copies JetStream keeps of each event stream.

use std::fmt;
use std::ops::RangeInclusive;

use crate::InvalidStreamReplicasError;

/// Replica counts JetStream accepts for a stream.
///
/// The NATS stream API refuses fewer than one copy and more than five.
pub(crate) const ALLOWED_STREAM_REPLICAS: RangeInclusive<usize> = 1..=5;

/// Number of copies JetStream keeps of each event stream, from 1 to 5.
///
/// A single server, such as the dev compose NATS, accepts only one copy, and a production
/// cluster of three servers uses three. A count outside 1 to 5 cannot be built, so stream
/// setup never sends JetStream a count it refuses for being out of range.
///
/// # Examples
///
/// ```
/// let replicas = event_bus::StreamReplicas::new(3)?;
/// assert_eq!(replicas.get(), 3);
/// assert!(event_bus::StreamReplicas::new(0).is_err());
/// # Ok::<(), event_bus::InvalidStreamReplicasError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamReplicas(usize);

impl StreamReplicas {
    /// One copy, the only count a single NATS server accepts.
    pub const SINGLE_SERVER: Self = Self(1);

    /// Checks that JetStream accepts `count` copies of a stream.
    ///
    /// # Errors
    ///
    /// Returns an error naming `count` when it is below 1 or above 5.
    ///
    /// # Examples
    ///
    /// ```
    /// let invalid_replicas = event_bus::StreamReplicas::new(6).expect_err("six is above five");
    /// assert_eq!(invalid_replicas.count(), 6);
    /// ```
    pub fn new(count: usize) -> Result<Self, InvalidStreamReplicasError> {
        if ALLOWED_STREAM_REPLICAS.contains(&count) {
            Ok(Self(count))
        } else {
            Err(InvalidStreamReplicasError::new(count))
        }
    }

    /// Returns the number of copies.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(event_bus::StreamReplicas::SINGLE_SERVER.get(), 1);
    /// ```
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl fmt::Display for StreamReplicas {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_accepts_every_count_jetstream_allows() {
        for count in 1..=5 {
            assert_eq!(
                StreamReplicas::new(count).ok().map(StreamReplicas::get),
                Some(count)
            );
        }
    }

    #[test]
    fn new_count_outside_range_returns_error_naming_count() {
        for count in [0, 6, usize::MAX] {
            let invalid_replicas = StreamReplicas::new(count).expect_err("outside 1 to 5");
            assert_eq!(invalid_replicas.count(), count);
            assert!(
                invalid_replicas.to_string().starts_with(&format!(
                    "a JetStream stream keeps 1 to 5 copies, got {count}"
                )),
                "{invalid_replicas}"
            );
        }
    }

    #[test]
    fn display_writes_count() {
        assert_eq!(StreamReplicas::SINGLE_SERVER.to_string(), "1");
    }
}
