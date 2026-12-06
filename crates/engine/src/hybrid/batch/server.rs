//! The engine behind a [`Generator`]: one step loop owns the engine and its [`Batch`]; any
//! number of threads call [`BatchGenerator::generate`], which queues the request and streams
//! its tokens back. A request waits in the queue until a sequence slot is free.
//!
//! ```text
//! let (generator, step_loop) = batch_generator(engine, options)?;
//! std::thread::scope(|s| {
//!     s.spawn(move || serve(generator));   // threads calling generator.generate(..)
//!     step_loop.run()                      // returns once every generator handle is dropped
//! })
//! ```

use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, Sender};

use anyhow::{anyhow, bail, Result};
use missile_model::generate::{CancelFlag, FinishReason, GenerationOutcome, GenerationRequest, Generator};

use super::{Batch, BatchOptions};
use crate::hybrid::engine::HybridEngine;

/// What the step loop sends back to one request.
enum Event {
    Token(u32),
    Done(FinishReason),
    Failed(String),
}

/// A queued request with its event channel (its cancellation flag travels in the request).
struct Submission {
    request: GenerationRequest,
    events: Sender<Event>,
}

/// A running request: where its end goes and whether its caller gave up.
struct Running {
    events: Sender<Event>,
    cancel: CancelFlag,
}

/// Handle given to the request threads (cheap to share; `Send + Sync`).
pub struct BatchGenerator {
    submit: Sender<Submission>,
}

/// Owns the engine and serves the queued requests in batched steps.
pub struct StepLoop<'g> {
    engine: HybridEngine<'g>,
    batch: Batch<'static>,
    requests: Receiver<Submission>,
    queue: VecDeque<Submission>,
    running: Vec<Option<Running>>,
}

/// Splits `engine` into a request handle and the step loop that serves it.
pub fn batch_generator(engine: HybridEngine<'_>, options: BatchOptions) -> Result<(BatchGenerator, StepLoop<'_>)> {
    let batch = Batch::new(&engine, options)?;
    let (submit, requests) = channel();
    let running = (0..engine.slots().sequences).map(|_| None).collect();
    Ok((BatchGenerator { submit }, StepLoop { engine, batch, requests, queue: VecDeque::new(), running }))
}

impl Generator for BatchGenerator {
    /// The engine has no prefix cache yet: every prompt token is prefilled.
    fn generate(&self, request: &GenerationRequest, on_token: &mut dyn FnMut(u32) -> bool) -> Result<GenerationOutcome> {
        let reason = self.run(request, on_token)?;
        Ok(GenerationOutcome { reason, cached_tokens: 0 })
    }
}

impl BatchGenerator {
    /// Queues `request` and streams its tokens until it ends.
    fn run(&self, request: &GenerationRequest, on_token: &mut dyn FnMut(u32) -> bool) -> Result<FinishReason> {
        if request.max_new == 0 {
            return Ok(FinishReason::Length);
        }
        let (events, received) = channel();
        let cancel = request.cancel.clone();
        self.submit.send(Submission { request: request.clone(), events }).map_err(|_| anyhow!("the engine step loop has stopped"))?;
        for event in received {
            match event {
                Event::Token(token) => {
                    if !on_token(token) {
                        cancel.cancel();
                        return Ok(FinishReason::Cancelled);
                    }
                }
                Event::Done(reason) => return Ok(reason),
                Event::Failed(message) => bail!(message),
            }
        }
        bail!("the engine step loop stopped during the request")
    }
}

impl StepLoop<'_> {
    /// Serves requests until every [`BatchGenerator`] is dropped and no request is left. An
    /// engine error fails every pending request and ends the loop with that error.
    pub fn run(mut self) -> Result<()> {
        loop {
            if !self.receive() {
                return Ok(());
            }
            self.drop_cancelled();
            self.admit();
            let finished = match self.batch.step(&mut self.engine) {
                Ok(finished) => finished,
                Err(e) => {
                    self.fail_all(&format!("{e:#}"));
                    return Err(e);
                }
            };
            for f in finished {
                if let Some(running) = self.running[f.slot].take() {
                    send(&running.events, Event::Done(f.reason));
                }
            }
        }
    }

    /// Moves new requests to the queue, waiting for one when there is nothing to do; false once
    /// every handle is dropped and nothing is left.
    fn receive(&mut self) -> bool {
        if self.batch.is_idle() && self.queue.is_empty() {
            match self.requests.recv() {
                Ok(s) => self.queue.push_back(s),
                Err(_) => return false,
            }
        }
        self.queue.extend(self.requests.try_iter());
        true
    }

    /// Ends queued and running requests whose caller gave up (callback or cancel flag), freeing
    /// their slots, and tells a caller still waiting (cancelled from outside) that it is over.
    fn drop_cancelled(&mut self) {
        self.queue.retain(|s| {
            let cancelled = s.request.cancel.is_cancelled();
            if cancelled {
                send(&s.events, Event::Done(FinishReason::Cancelled));
            }
            !cancelled
        });
        for slot in 0..self.running.len() {
            if let Some(running) = self.running[slot].take_if(|r| r.cancel.is_cancelled()) {
                self.batch.cancel(slot);
                send(&running.events, Event::Done(FinishReason::Cancelled));
            }
        }
    }

    /// Starts queued requests in the free slots (first come, first served).
    fn admit(&mut self) {
        while let Some(slot) = self.batch.free_slot() {
            let Some(s) = self.queue.pop_front() else { return };
            let tokens = s.events.clone();
            let cancel = s.request.cancel.clone();
            let sink_cancel = cancel.clone();
            let sink = Box::new(move |token| !sink_cancel.is_cancelled() && tokens.send(Event::Token(token)).is_ok());
            match self.batch.admit(&mut self.engine, slot, s.request, sink) {
                Ok(()) => self.running[slot] = Some(Running { events: s.events, cancel }),
                Err(e) => send(&s.events, Event::Failed(format!("{e:#}"))),
            }
        }
    }

    fn fail_all(&mut self, message: &str) {
        let running = self.running.iter_mut().filter_map(Option::take).map(|r| r.events);
        let queued = self.queue.drain(..).map(|s| s.events);
        for events in running.chain(queued).collect::<Vec<_>>() {
            send(&events, Event::Failed(message.to_string()));
        }
    }
}

/// Sends `event` to a request. A closed channel means its caller already returned after
/// cancelling: nothing waits for the event (its slot is freed through its cancellation flag).
fn send(events: &Sender<Event>, event: Event) {
    events.send(event).unwrap_or_default();
}
