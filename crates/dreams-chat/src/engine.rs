//! The inference side: load the live model, keep it fresh, and turn conversations into replies.
//!
//! * [`Engine::reload_if_changed`] watches `models/current.json`; when training promotes a new model the engine swaps it in between requests.
//!   A model that fails to load never replaces the one that works.
//! * [`Engine::reply`] streams text as it is generated (never half a character), honours stop strings, and role tags can never be emitted
//!   (special tokens are banned during sampling).
//! * One generation runs at a time (the CPU is the shared resource); each [`ChatSession`] keeps its own KV cache, so a conversation only pays for
//!   its newest message.
//! * [`Engine`] implements [`LocalLm`], which is how the agent's `LocalBrain` uses it under grammar-constrained decoding.

use crate::config::Config;
use crate::layout::Layout;
use anyhow::{anyhow, bail, Result};
use dreams_agent::brain::LocalLm;
use dreams_core::generate::{Constraint, GenOpts, Generator, SampleParams};
use dreams_core::model::Model;
use dreams_core::rng::Rng;
use dreams_core::tokenizer::{ChatTemplate, Msg, StreamDecoder, Tokenizer};
use dreams_core::turboquant::{kv_bytes, KeyMode, TqConfig};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

pub struct Loaded {
    pub tok: Arc<Tokenizer>,
    pub tpl: ChatTemplate,
    pub model: Arc<Model>,
    pub meta: Value,
    pub weights: PathBuf,
    /// changes whenever the weights do (keys the KV caches)
    pub key: u64,
    stamp: String,
}

#[derive(Clone, Debug, Default)]
pub struct ReplyOpts {
    pub max_new: Option<usize>,
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub min_p: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub typical_p: Option<f64>,
    pub mirostat: Option<u8>,
    pub mirostat_tau: Option<f64>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ReplyInfo {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// "stop" (the model ended its turn or a stop string matched) or "length"
    pub finish: &'static str,
}

pub struct Engine {
    pub cfg: Config,
    pub layout: Layout,
    pub cactus: Arc<dreams_cactus::CactusRuntime>,
    backend: RwLock<String>,
    kv_override: RwLock<Option<(usize, String)>>,
    loaded: RwLock<Option<Arc<Loaded>>>,
    next_key: AtomicU64,
    gen_lock: Mutex<()>,
}

impl Engine {
    pub fn new(cfg: Config) -> Engine {
        let layout = Layout::new(&cfg);
        let backend = cfg.backend();
        let cactus = Arc::new(dreams_cactus::CactusRuntime::open());
        Engine {
            cfg,
            layout,
            cactus,
            backend: RwLock::new(backend),
            kv_override: RwLock::new(None),
            loaded: RwLock::new(None),
            next_key: AtomicU64::new(1),
            gen_lock: Mutex::new(()),
        }
    }

    pub fn set_kv_override(&self, bits: usize, strategy: &str) {
        *self.kv_override.write().unwrap_or_else(|e| e.into_inner()) =
            Some((bits, strategy.trim().to_string()));
    }

    pub fn backend(&self) -> String {
        self.backend
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_backend(&self, b: &str) {
        let norm = match b.trim().to_ascii_lowercase().as_str() {
            "needle" | "cactus" => "needle",
            "local" => "local",
            _ => "auto",
        };
        *self.backend.write().unwrap_or_else(|e| e.into_inner()) = norm.to_string();
    }

    /// Force unconditional reload of `current.json` (used after live weight surgery).
    pub fn reload_force(&self) -> Result<bool> {
        *self.loaded.write().unwrap_or_else(|e| e.into_inner()) = None;
        self.reload_if_changed()
    }

    pub fn loaded(&self) -> Option<Arc<Loaded>> {
        self.loaded
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Load the live model if it is new or changed. Ok(true) = a (new) model is now active; Ok(false) = nothing changed or nothing to load.
    pub fn reload_if_changed(&self) -> Result<bool> {
        let Some(cur) = self.layout.current() else {
            return Ok(false);
        };
        let stamp = format!("{}@{}", cur["file"].as_str().unwrap_or(""), cur["updated"]);
        if self.loaded().is_some_and(|l| l.stamp == stamp) {
            return Ok(false);
        }
        let Some(path) = self.layout.current_weights() else {
            bail!("current.json points at a weights file that does not exist")
        };
        let (model, meta) = Model::load(&path)?;
        let tok = Tokenizer::load(&self.layout.tokenizer_path())?;
        if tok.vocab_size() != model.cfg.vocab {
            bail!(
                "the tokenizer has {} tokens but the model expects {}",
                tok.vocab_size(),
                model.cfg.vocab
            );
        }
        let tok = Arc::new(tok);
        let tpl = ChatTemplate::new(tok.clone(), &self.cfg.template())?;
        let key = self.next_key.fetch_add(1, Ordering::Relaxed);
        *self.loaded.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(Loaded {
            tok,
            tpl,
            model: Arc::new(model),
            meta,
            weights: path,
            key,
            stamp,
        }));
        Ok(true)
    }

    pub fn status(&self) -> Value {
        let cx = self.cactus.status_json();
        let needle_ready =
            cx["native_loaded"].as_bool().unwrap_or(false) && cx["needle_weights"].is_string();
        let backend = self.backend();
        match self.loaded() {
            None => json!({
                "ready": needle_ready && backend != "local",
                "local_ready": false,
                "needle_ready": needle_ready,
                "backend": backend,
                "active_backend": if needle_ready && backend != "local" { "needle" } else { "none" },
                "cactus": cx,
                "message": if needle_ready { "Cactus Needle active (no local weights trained yet)" } else { "no trained model yet: run `dreams chat train`" }
            }),
            Some(l) => {
                let c = &l.model.cfg;
                let tq = self.kv_quant();
                let key_strategy = tq.map(|t| t.key_mode.as_str()).unwrap_or("none");
                let kv = json!({
                    "mode": if tq.is_some() { "turboquant" } else { "f32" },
                    "key_bits": tq.map(|t| t.key_bits),
                    "value_bits": tq.map(|t| t.value_bits),
                    "key_mode": key_strategy,
                    "kv_strategy": key_strategy,
                    "bytes_per_session": kv_bytes(c.n_layer, c.kv_head(), c.ctx, c.head_dim(), tq.as_ref()),
                });
                let val_loss = if l.meta["val_loss"].is_null() {
                    l.meta["val_nll"].clone()
                } else {
                    l.meta["val_loss"].clone()
                };
                json!({
                    "ready": true,
                    "local_ready": true,
                    "needle_ready": needle_ready,
                    "backend": backend,
                    "active_backend": if backend == "needle" && needle_ready { "needle" } else { "local" },
                    "cactus": cx,
                    "weights": l.weights.file_name().map(|f| f.to_string_lossy().into_owned()),
                    "params": l.model.num_params(),
                    "vocab": c.vocab, "d_model": c.d_model, "n_layer": c.n_layer, "n_head": c.n_head, "n_kv_head": c.kv_head(), "ctx": c.ctx,
                    "rope_scale_type": c.rope_scale_type, "rope_scale_factor": c.rope_scale_factor,
                    "kv_cache": kv,
                    "step": l.meta["step"], "val_loss": val_loss,
                })
            }
        }
    }

    /// Compression for the KV cache of new conversations (`turboquant 0.1.1`).
    /// Driven by `generation.kv_bits` and `generation.kv_strategy` (`"prod"` or `"mse"`).
    pub fn kv_quant(&self) -> Option<TqConfig> {
        let ov = self
            .kv_override
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let has_ov = ov.is_some();
        let (both, strat_str) = match ov {
            Some((b, s)) => (b, s),
            None => (self.cfg.kv_bits(), self.cfg.kv_strategy()),
        };
        let key_bits = self.cfg.usize("generation.kv_key_bits", both);
        let value_bits = self.cfg.usize("generation.kv_value_bits", both);
        let (kb, vb) = if has_ov {
            (both, both)
        } else {
            (key_bits, value_bits)
        };
        if kb == 0 || vb == 0 {
            return None;
        }
        let key_mode = KeyMode::parse(&strat_str);
        let seed = self.cfg.usize("generation.kv_seed", 42) as u64;
        Some(
            TqConfig {
                key_bits: kb.min(255) as u8,
                value_bits: vb.min(255) as u8,
                key_mode,
                seed,
            }
            .clamped(),
        )
    }

    fn sample_params(&self, o: &ReplyOpts) -> SampleParams {
        SampleParams {
            temperature: o.temperature.unwrap_or_else(|| self.cfg.temperature()),
            top_k: o.top_k.unwrap_or_else(|| self.cfg.top_k()),
            top_p: o.top_p.unwrap_or_else(|| self.cfg.top_p()),
            rep_penalty: o
                .repetition_penalty
                .unwrap_or_else(|| self.cfg.repetition_penalty()),
            rep_window: self.cfg.repetition_window(),
            min_p: o
                .min_p
                .unwrap_or_else(|| self.cfg.f64("generation.min_p", 0.0)),
            freq_penalty: o
                .frequency_penalty
                .unwrap_or_else(|| self.cfg.f64("generation.frequency_penalty", 0.0)),
            typical_p: o
                .typical_p
                .unwrap_or_else(|| self.cfg.f64("generation.typical_p", 1.0)),
            mirostat: o
                .mirostat
                .unwrap_or_else(|| self.cfg.usize("generation.mirostat", 0) as u8),
            mirostat_tau: o
                .mirostat_tau
                .unwrap_or_else(|| self.cfg.f64("generation.mirostat_tau", 5.0)),
            mirostat_eta: self.cfg.f64("generation.mirostat_eta", 0.1),
        }
    }

    fn max_new(&self, ld: &Loaded, requested: Option<usize>) -> usize {
        let ctx = ld.model.cfg.ctx;
        requested
            .or_else(|| self.cfg.opt_usize("generation.max_new_tokens"))
            .unwrap_or(ctx / 2)
            .clamp(1, ctx.saturating_sub(8).max(1))
    }

    /// Generate one reply across unified `local` (dreams-core) or `needle` (Cactus Needle) intelligence.
    pub fn reply(
        &self,
        gen: &mut Generator,
        system: Option<&str>,
        turns: &[Msg],
        o: &ReplyOpts,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ReplyInfo> {
        let backend = self.backend();
        let ld_opt = self.loaded();
        let cx = self.cactus.status_json();
        let needle_ready =
            cx["native_loaded"].as_bool().unwrap_or(false) && cx["needle_weights"].is_string();
        if backend == "needle" || (backend == "auto" && ld_opt.is_none() && needle_ready) {
            let prompt = turns
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content))
                .collect::<Vec<_>>()
                .join("\n");
            let max_tokens = o.max_new.unwrap_or(256);
            let res =
                self.cactus
                    .complete(system.unwrap_or(""), "[]", &prompt, None, max_tokens)?;
            let txt = res["response"]
                .as_str()
                .or_else(|| res["text"].as_str())
                .or_else(|| {
                    res["function_calls"]
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|c| {
                            c["arguments"]["response"]
                                .as_str()
                                .or_else(|| c["arguments"]["answer"].as_str())
                        })
                })
                .or_else(|| res["reasoning"].as_str())
                .map(str::to_string)
                .unwrap_or_else(|| res.to_string());
            let _ = on_text(&txt);
            return Ok(ReplyInfo {
                text: txt.trim().to_string(),
                prompt_tokens: prompt.split_whitespace().count(),
                completion_tokens: txt.split_whitespace().count(),
                finish: "stop",
            });
        }
        let ld = ld_opt.ok_or_else(|| anyhow!("no trained model yet: run `dreams chat train`"))?;
        let ctx = ld.model.cfg.ctx;
        let max_new = self.max_new(&ld, o.max_new);
        let prompt = ld
            .tpl
            .prompt_ids(system, turns, ctx.saturating_sub(max_new).max(8));
        let banned = [ld.tpl.pad_id, ld.tpl.sys_id, ld.tpl.user_id, ld.tpl.asst_id];
        let opts = GenOpts {
            max_new,
            end_id: ld.tpl.end_id,
            banned: &banned,
            sample: self.sample_params(o),
        };
        let mut rng = o
            .seed
            .or_else(|| self.cfg.opt_usize("generation.seed").map(|s| s as u64))
            .map(Rng::new)
            .unwrap_or_else(Rng::from_entropy);
        let mut stops = self.cfg.stop_strings();
        stops.extend(o.stop.iter().cloned());
        stops.retain(|s| !s.is_empty());
        let hold = stops
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1)
            .saturating_sub(1);

        let mut dec = StreamDecoder::new();
        let mut text = String::new();
        let mut emitted = 0usize; // bytes of `text` already passed to on_text
        let mut count = 0usize;
        let mut finish: &'static str = "length";
        let mut stopped = false;
        let _one_at_a_time = self.gen_lock.lock().unwrap_or_else(|e| e.into_inner());
        let tok = ld.tok.clone();
        let end_id = ld.tpl.end_id;
        gen.stream_ids(
            &ld.model,
            ld.key,
            &prompt,
            &opts,
            &mut rng,
            None,
            &mut |t| {
                if t == end_id {
                    finish = "stop";
                    return false;
                }
                count += 1;
                text.push_str(&dec.feed(&tok, &[t]));
                if let Some(at) = stops.iter().filter_map(|s| text.find(s.as_str())).min() {
                    text.truncate(at);
                    finish = "stop";
                    stopped = true;
                    return false;
                }
                // hold back the last few characters: they might be the start of a stop string
                let mut upto = text.len();
                for _ in 0..hold {
                    if upto == 0 {
                        break;
                    }
                    upto -= 1;
                    while upto > 0 && !text.is_char_boundary(upto) {
                        upto -= 1;
                    }
                }
                if upto > emitted {
                    let ok = on_text(&text[emitted..upto]);
                    emitted = upto;
                    return ok;
                }
                true
            },
        )?;
        if !stopped {
            text.push_str(&dec.flush());
            if let Some(at) = stops.iter().filter_map(|s| text.find(s.as_str())).min() {
                text.truncate(at);
                finish = "stop";
            }
        }
        if text.len() > emitted {
            on_text(&text[emitted..]);
        }
        Ok(ReplyInfo {
            text: text.trim().to_string(),
            prompt_tokens: prompt.len(),
            completion_tokens: count,
            finish,
        })
    }
}

impl LocalLm for Engine {
    fn ready(&self) -> bool {
        self.loaded().is_some()
    }

    fn ctx(&self) -> usize {
        self.loaded().map_or(0, |l| l.model.cfg.ctx)
    }

    fn template(&self) -> Option<ChatTemplate> {
        self.loaded().map(|l| l.tpl.clone())
    }

    fn reply_constrained(
        &self,
        gen: &mut Generator,
        system: Option<&str>,
        turns: &[Msg],
        constraint: &mut dyn Constraint,
        sample: &SampleParams,
        max_new: usize,
        seed: Option<u64>,
    ) -> Result<()> {
        let ld = self
            .loaded()
            .ok_or_else(|| anyhow!("no trained model yet"))?;
        let ctx = ld.model.cfg.ctx;
        let prompt = ld
            .tpl
            .prompt_ids(system, turns, ctx.saturating_sub(max_new).max(8));
        let banned = [ld.tpl.pad_id, ld.tpl.sys_id, ld.tpl.user_id, ld.tpl.asst_id];
        let opts = GenOpts {
            max_new,
            end_id: ld.tpl.end_id,
            banned: &banned,
            sample: sample.clone(),
        };
        let mut rng = seed.map(Rng::new).unwrap_or_else(Rng::from_entropy);
        let _one_at_a_time = self.gen_lock.lock().unwrap_or_else(|e| e.into_inner());
        gen.stream_ids(
            &ld.model,
            ld.key,
            &prompt,
            &opts,
            &mut rng,
            Some(constraint),
            &mut |_| true,
        )
    }
}

/// One conversation: its turns and its KV cache.
pub struct ChatSession {
    pub id: String,
    pub system: Option<String>,
    pub turns: Vec<Msg>,
    gen: Generator,
    history_turns: usize,
}

impl ChatSession {
    pub fn new(id: &str, engine: &Engine) -> ChatSession {
        ChatSession {
            id: id.to_string(),
            system: engine.cfg.system_prompt(),
            turns: Vec::new(),
            gen: Generator::with_kv_quant(engine.kv_quant()),
            history_turns: engine.cfg.usize("generation.history_turns", 48).max(1),
        }
    }

    /// Add the user's message, stream the reply, remember it.
    pub fn say(
        &mut self,
        engine: &Engine,
        user: &str,
        o: &ReplyOpts,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ReplyInfo> {
        self.turns.push(Msg::new("user", user));
        let from = self.turns.len().saturating_sub(self.history_turns);
        let window: Vec<Msg> = self.turns[from..].to_vec();
        match engine.reply(&mut self.gen, self.system.as_deref(), &window, o, on_text) {
            Ok(info) => {
                self.turns.push(Msg::new("assistant", &info.text));
                Ok(info)
            }
            Err(e) => {
                self.turns.pop();
                Err(e)
            }
        }
    }

    pub fn reset(&mut self) {
        self.turns.clear();
        self.gen.reset();
    }
}
