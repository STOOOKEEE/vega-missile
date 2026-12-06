//! One generation on a blocking thread, its output sent to the HTTP side through a channel.
//! The client going away (receiver dropped) cancels the generation at once, even while it waits
//! for a slot or reads its prompt.

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use missile_model::generate::{FinishReason, GenerationRequest, Generator};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use super::auth::Caller;
use super::reply::{Event, ReplyDecoder};

/// OpenAI `finish_reason`, plus `Cancelled` when the client left.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

impl Finish {
    pub fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
            Finish::Cancelled => "cancelled",
        }
    }
}

impl fmt::Display for Finish {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Usage {
    pub prompt_tokens: usize,
    /// Leading prompt tokens restored from the prefix cache (not prefilled).
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

pub enum Update {
    Events(Vec<Event>),
    Done { finish: Finish, usage: Usage },
    Failed,
}

pub struct Job {
    pub generator: Arc<dyn Generator>,
    pub request: GenerationRequest,
    pub decoder: ReplyDecoder,
    pub caller: Caller,
}

/// Starts `job` on tokio's blocking pool.
pub fn spawn(job: Job) -> UnboundedReceiver<Update> {
    let (tx, rx) = unbounded_channel();
    let cancel = job.request.cancel.clone();
    let watched = tx.clone();
    // Resolves when the HTTP side drops `rx`: the client left (or the reply is fully sent, when
    // cancelling is a no-op).
    tokio::spawn(async move {
        watched.closed().await;
        cancel.cancel();
    });
    tokio::task::spawn_blocking(move || run(job, &tx));
    rx
}

fn run(mut job: Job, tx: &UnboundedSender<Update>) {
    let start = Instant::now();
    let mut generated = 0;
    let mut stopped = false;
    let mut called_tools = false;
    let result = job.generator.generate(&job.request, &mut |token| {
        generated += 1;
        let decoded = job.decoder.push(token);
        stopped = decoded.stopped;
        called_tools |= decoded.events.iter().any(|e| matches!(e, Event::ToolCall(_)));
        if !decoded.events.is_empty() && tx.send(Update::Events(decoded.events)).is_err() {
            return false;
        }
        !stopped && !tx.is_closed()
    });
    let prompt = job.request.prompt.len();
    let secs = start.elapsed().as_secs_f32();
    let name = &job.caller.name;
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => {
            eprintln!("request key={name} prompt={prompt} completion={generated} duration={secs:.1}s error: {error:#}");
            send(tx, Update::Failed);
            return;
        }
    };
    let usage = Usage { prompt_tokens: prompt, cached_tokens: outcome.cached_tokens, completion_tokens: generated };
    let events = job.decoder.finish();
    called_tools |= events.iter().any(|e| matches!(e, Event::ToolCall(_)));
    if !events.is_empty() {
        send(tx, Update::Events(events));
    }
    let finish = match outcome.reason {
        _ if stopped => Finish::Stop,
        FinishReason::Stop if called_tools => Finish::ToolCalls,
        FinishReason::Stop => Finish::Stop,
        FinishReason::Length => Finish::Length,
        FinishReason::Cancelled => Finish::Cancelled,
    };
    eprintln!("request key={name} prompt={prompt} cached={} completion={generated} duration={secs:.1}s finish={finish}", usage.cached_tokens);
    if finish != Finish::Cancelled {
        send(tx, Update::Done { finish, usage });
    }
}

/// A closed channel means the client left right as its reply ended: nothing is lost but the log.
fn send(tx: &UnboundedSender<Update>, update: Update) {
    if tx.send(update).is_err() {
        eprintln!("client disconnected before the end of its reply");
    }
}
