//! Streaming ring buffers, text streams, and sliding-window language model context.

use dreams_core::model::Model;
use dreams_core::tokenizer::Tokenizer;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct Ring<T> {
    buf: VecDeque<T>,
    cap: usize,
    pub total_pushed: usize,
}

impl<T: Clone> Ring<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            buf: VecDeque::with_capacity(cap.max(1)),
            cap: cap.max(1),
            total_pushed: 0,
        }
    }

    pub fn push(&mut self, item: T) {
        if self.buf.len() == self.cap {
            self.buf.pop_front();
        }
        self.buf.push_back(item);
        self.total_pushed += 1;
    }

    pub fn extend_slice(&mut self, items: &[T]) {
        for x in items {
            self.push(x.clone());
        }
    }

    pub fn items(&self) -> Vec<T> {
        self.buf.iter().cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

pub struct WindowStream {
    ring: Ring<u32>,
    stride: usize,
}

impl WindowStream {
    pub fn new(ctx: usize) -> Self {
        Self {
            ring: Ring::new(ctx.max(4)),
            stride: (ctx / 2).max(1),
        }
    }

    pub fn feed_text(&mut self, tok: &Tokenizer, text: &str) {
        let ids = tok.encode(text);
        self.ring.extend_slice(&ids);
    }

    pub fn context(&self) -> Vec<u32> {
        self.ring.items()
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn next_logits(&self, model: &Model) -> anyhow::Result<Vec<f32>> {
        let mut ctx = self.ring.items();
        if ctx.is_empty() {
            ctx.push(0);
        }
        let max_ctx = model.cfg.ctx;
        if ctx.len() > max_ctx {
            ctx = ctx[ctx.len() - max_ctx..].to_vec();
        }
        let mut cache = dreams_core::generate::KvCache::new(&model.cfg);
        let mut logits = dreams_core::generate::forward_cached(model, &mut cache, &ctx)?;
        if logits.len() > model.cfg.vocab {
            logits.truncate(model.cfg.vocab);
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_keeps_latest_items() {
        let mut r = Ring::new(3);
        for i in 1..=5 {
            r.push(i);
        }
        assert_eq!(r.items(), vec![3, 4, 5]);
        assert_eq!(r.total_pushed, 5);
    }
}
