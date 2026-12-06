//! OpenAI `stop` strings: generation ends when the text contains one, which is cut off.

use super::text::partial_match_len;

pub struct StopStrings {
    stops: Vec<String>,
    /// Text that may be the start of a stop string.
    pending: String,
    stopped: bool,
}

/// Text that is safe to emit, and whether a stop string was found.
pub struct Scanned {
    pub text: String,
    pub stopped: bool,
}

impl StopStrings {
    pub fn new(stops: Vec<String>) -> Self {
        Self { stops, pending: String::new(), stopped: false }
    }

    pub fn push(&mut self, text: &str) -> Scanned {
        if self.stopped {
            return Scanned { text: String::new(), stopped: true };
        }
        self.pending.push_str(text);
        let first_stop = self.stops.iter().filter_map(|stop| self.pending.find(stop.as_str())).min();
        if let Some(at) = first_stop {
            self.stopped = true;
            self.pending.truncate(at);
            return Scanned { text: std::mem::take(&mut self.pending), stopped: true };
        }
        let held = self.stops.iter().map(|stop| partial_match_len(&self.pending, stop)).max().unwrap_or(0);
        let tail = self.pending.split_off(self.pending.len() - held);
        Scanned { text: std::mem::replace(&mut self.pending, tail), stopped: false }
    }

    /// Text held back when generation ends without a stop string.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], chunks: &[&str]) -> (String, bool) {
        let mut scanner = StopStrings::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for chunk in chunks {
            let scanned = scanner.push(chunk);
            out.push_str(&scanned.text);
            if scanned.stopped {
                return (out, true);
            }
        }
        out.push_str(&scanner.finish());
        (out, false)
    }

    #[test]
    fn cuts_at_a_stop_string_split_across_chunks() {
        assert_eq!(run(&["END"], &["hello E", "N", "D more"]), ("hello ".to_string(), true));
        assert_eq!(run(&["\n\n", "STOP"], &["a\n", "b STO", "P"]), ("a\nb ".to_string(), true));
    }

    #[test]
    fn releases_held_text_without_a_stop() {
        assert_eq!(run(&["END"], &["the E", "nd is E"]), ("the End is E".to_string(), false));
        assert_eq!(run(&[], &["plain"]), ("plain".to_string(), false));
    }
}
