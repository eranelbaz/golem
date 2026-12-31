//! Chat rendering and output parsing through llama.cpp's chat layer
//! (`common/chat.h`, via `golem-llama-sys/shim/golem_chat.h`): every prompt —
//! tools or not — renders here, so one transcript always yields one prefix.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char};
use std::rc::Rc;

use golem_llama_sys::raw;

use crate::error::EngineError;

/// Owned `golem_chat`; `Drop` calls `golem_chat_free`.
struct Handle(*mut raw::golem_chat);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the pointer came from golem_chat_init and is freed exactly once here.
        unsafe { raw::golem_chat_free(self.0) };
    }
}

/// Takes ownership of a shim-malloc'd string.
///
/// # Safety
/// `p` is NULL or a NUL-terminated string from the shim, not yet freed.
unsafe fn take(p: *mut c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: per the contract above.
    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    // SAFETY: shim-allocated, freed exactly once.
    unsafe { raw::golem_chat_str_free(p) };
    s
}

fn cstr(s: &str, what: &str) -> Result<CString, EngineError> {
    CString::new(s).map_err(|_| EngineError::ChatTemplate(format!("{what} contains NUL")))
}

/// The session's chat templates. `!Send`: the shim's request table is
/// unsynchronized and only the decode thread touches it.
#[derive(Clone)]
pub struct ChatTemplates(Rc<Handle>);

/// A rendered request: the prompt plus the parser (and grammar) kept for it.
pub struct Rendered {
    /// Template output to tokenize.
    pub prompt: String,
    /// Parser for this request's generated text.
    pub parser: OutputParser,
    /// Tool-call grammar (GBNF); empty when the request has none.
    pub(crate) grammar: String,
}

/// A tool-call grammar for a sampler outside llama.cpp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolGrammar {
    /// GBNF source.
    pub grammar: String,
    /// The text that activates the grammar and is part of it; empty when the
    /// grammar holds from the start.
    pub trigger: String,
    /// The end of the prompt a grammar without a trigger is advanced past.
    pub prefix: String,
}

impl Rendered {
    /// The request's tool-call grammar, `None` without one.
    pub fn tool_grammar(&self) -> Result<Option<ToolGrammar>, EngineError> {
        if self.grammar.is_empty() {
            return Ok(None);
        }
        let (mut trigger, mut prefix) = (std::ptr::null_mut(), std::ptr::null_mut());
        let p = &self.parser;
        // SAFETY: handle and request are live; outputs are written only on success.
        let rc =
            unsafe { raw::golem_chat_grammar_start(p.chat.0, p.handle, &mut trigger, &mut prefix) };
        if rc != 0 {
            return Err(EngineError::ChatTemplate(format!(
                "golem_chat_grammar_start failed with code {rc}"
            )));
        }
        // SAFETY: success → both are shim-allocated strings.
        let (trigger, prefix) = unsafe { (take(trigger), take(prefix)) };
        Ok(Some(ToolGrammar {
            grammar: self.grammar.clone(),
            trigger,
            prefix,
        }))
    }
}

/// Parses one request's generated text; dropping it releases the request's
/// parser params in the shim.
pub struct OutputParser {
    chat: Rc<Handle>,
    handle: i32,
}

impl ChatTemplates {
    /// Templates from `src`, else the model metadata (chatml when it ships
    /// none).
    pub(crate) fn from_model(
        model: *const raw::llama_model,
        src: Option<&str>,
    ) -> Result<Self, EngineError> {
        let src = src.map(|s| cstr(s, "template")).transpose()?;
        // SAFETY: model is a live llama_model; a NULL override selects its metadata.
        let p = unsafe {
            raw::golem_chat_init(
                model,
                src.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        Self::wrap(p)
    }

    /// Templates from a jinja source, without a model (no BOS/EOS tokens).
    pub fn from_source(src: &str) -> Result<Self, EngineError> {
        Self::from_source_with(src, "", "")
    }

    /// [`Self::from_source`] with the template's `bos_token` and `eos_token`.
    pub fn from_source_with(src: &str, bos: &str, eos: &str) -> Result<Self, EngineError> {
        let src = cstr(src, "template")?;
        let (bos, eos) = (cstr(bos, "bos_token")?, cstr(eos, "eos_token")?);
        // SAFETY: NULL model is allowed with a non-empty override; src, bos and
        // eos are live for the call.
        let p = unsafe {
            raw::golem_chat_init(std::ptr::null(), src.as_ptr(), bos.as_ptr(), eos.as_ptr())
        };
        Self::wrap(p)
    }

    fn wrap(p: *mut raw::golem_chat) -> Result<Self, EngineError> {
        if p.is_null() {
            return Err(EngineError::TemplateUnavailable);
        }
        Ok(Self(Rc::new(Handle(p))))
    }

    /// Renders OpenAI `messages` (+ optional `tools`/`tool_choice` JSON) with
    /// the generation prompt appended. `reasoning_inline` keeps reasoning and
    /// its markers in the parsed `content`; `reasoning_effort` is the
    /// template's `reasoning_effort` variable; `no_think` prefills the
    /// template's empty-think form (§8.6: `"none"` never reaches this layer —
    /// the session maps it to this flag).
    pub fn render(
        &self,
        messages_json: &str,
        tools_json: Option<&str>,
        tool_choice: Option<&str>,
        reasoning_inline: bool,
        reasoning_effort: Option<&str>,
        no_think: bool,
    ) -> Result<Rendered, EngineError> {
        let m = cstr(messages_json, "messages")?;
        let t = tools_json.map(|t| cstr(t, "tools")).transpose()?;
        let c = tool_choice.map(|c| cstr(c, "tool_choice")).transpose()?;
        let e = reasoning_effort
            .map(|e| cstr(e, "reasoning_effort"))
            .transpose()?;
        let (mut prompt, mut grammar, mut handle) = (std::ptr::null_mut(), std::ptr::null_mut(), 0);
        // SAFETY: the handle is live; inputs are live NUL-terminated strings or
        // NULL; outputs are written only on success.
        let rc = unsafe {
            raw::golem_chat_apply(
                self.0.0,
                m.as_ptr(),
                t.as_ref().map_or(std::ptr::null(), |t| t.as_ptr()),
                c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                i32::from(reasoning_inline),
                e.as_ref().map_or(std::ptr::null(), |e| e.as_ptr()),
                i32::from(no_think),
                &mut prompt,
                &mut grammar,
                &mut handle,
            )
        };
        if rc != 0 {
            return Err(EngineError::ChatTemplate(format!(
                "golem_chat_apply failed with code {rc}"
            )));
        }
        // SAFETY: success → both are shim-allocated strings.
        let (prompt, grammar) = unsafe { (take(prompt), take(grammar)) };
        Ok(Rendered {
            prompt,
            parser: OutputParser {
                chat: self.0.clone(),
                handle,
            },
            grammar,
        })
    }
}

impl OutputParser {
    /// Parses `text` into an OpenAI assistant message
    /// `{content, reasoning_content?, tool_calls?}`.
    pub fn parse(&self, text: &str, partial: bool) -> Result<serde_json::Value, EngineError> {
        let t = cstr(text, "generated text")?;
        let mut out = std::ptr::null_mut();
        // SAFETY: handle and request are live (released only in Drop); t is live.
        let rc = unsafe {
            raw::golem_chat_parse(
                self.chat.0,
                self.handle,
                t.as_ptr(),
                i32::from(partial),
                &mut out,
            )
        };
        if rc != 0 {
            return Err(EngineError::ChatTemplate(format!(
                "golem_chat_parse failed with code {rc}"
            )));
        }
        // SAFETY: success → shim-allocated string.
        let s = unsafe { take(out) };
        serde_json::from_str(&s).map_err(|e| EngineError::ChatTemplate(e.to_string()))
    }

    /// The request's grammar sampler, `None` without a grammar; the caller
    /// owns the returned sampler.
    pub(crate) fn grammar_sampler(
        &self,
        vocab: *const raw::llama_vocab,
    ) -> Result<Option<*mut raw::llama_sampler>, EngineError> {
        let mut s = std::ptr::null_mut();
        // SAFETY: handle, request and vocab are live.
        let rc =
            unsafe { raw::golem_chat_grammar_sampler(self.chat.0, self.handle, vocab, &mut s) };
        if rc != 0 {
            return Err(EngineError::ChatTemplate(format!(
                "golem_chat_grammar_sampler failed with code {rc}"
            )));
        }
        Ok((!s.is_null()).then_some(s))
    }
}

impl Drop for OutputParser {
    fn drop(&mut self) {
        // SAFETY: the handle is live (Rc) and the request is released once.
        unsafe { raw::golem_chat_release(self.chat.0, self.handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLM: &str = include_str!("../../golem-model/templates/glm-5.3-flash.jinja");
    const DS41: &str = include_str!("../tests/fixtures/deepseek-v4.1-flash-1017.jinja");

    fn tools() -> String {
        serde_json::json!([{"type":"function","function":{"name":"get_weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])
        .to_string()
    }

    fn user() -> String {
        serde_json::json!([{"role":"user","content":"weather in Paris?"}]).to_string()
    }

    /// `auto` parsing on the target template: canned model text with a GLM
    /// `<tool_call>` block parses to an OpenAI tool call.
    #[test]
    fn glm_auto_parses_canned_tool_call() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let r = t
            .render(
                &user(),
                Some(&tools()),
                Some("\"auto\""),
                false,
                None,
                false,
            )
            .unwrap();
        assert!(
            r.prompt.contains("get_weather"),
            "tools rendered into the prompt"
        );
        let msg = r
            .parser
            .parse(
                "need weather</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
                false,
            )
            .unwrap();
        let tc = &msg["tool_calls"][0]["function"];
        assert_eq!(tc["name"], "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(tc["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, serde_json::json!({"city":"Paris"}));
        assert_eq!(msg["reasoning_content"], "need weather");
    }

    #[test]
    fn glm_plain_answer_has_no_tool_calls() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let r = t
            .render(&user(), Some(&tools()), None, false, None, false)
            .unwrap();
        let msg = r.parser.parse("</think>It is sunny.", false).unwrap();
        assert_eq!(msg["content"], "It is sunny.");
        assert!(msg.get("tool_calls").is_none());
    }

    #[test]
    fn named_choice_outside_tools_is_an_error() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let choice = r#"{"type":"function","function":{"name":"nope"}}"#;
        assert!(
            t.render(&user(), Some(&tools()), Some(choice), false, None, false)
                .is_err()
        );
    }

    /// A named choice on the target template yields a grammar whose root
    /// forces the call (no optional free-text `until-N?` before it). GLM's
    /// required grammar is lazy upstream; the shim makes it eager.
    #[test]
    fn glm_named_choice_forces_call() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let choice = r#"{"type":"function","function":{"name":"get_weather"}}"#;
        let r = t
            .render(&user(), Some(&tools()), Some(choice), false, None, false)
            .unwrap();
        assert!(!r.grammar.is_empty());
        let root = r
            .grammar
            .lines()
            .find(|l| l.starts_with("root ::="))
            .unwrap();
        // `until-N` inside the reasoning block stays; an optional free-text
        // `until-N?` before the call must not.
        assert!(
            !root
                .split_whitespace()
                .any(|w| w.starts_with("until-") && w.ends_with('?')),
            "{root}"
        );
        assert!(root.ends_with("tool-call"), "{root}");
    }

    #[test]
    fn glm_inline_reasoning_stays_in_content() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let r = t
            .render(&user(), Some(&tools()), None, true, None, false)
            .unwrap();
        let msg = r.parser.parse("hmm</think>It is sunny.", false).unwrap();
        assert!(
            msg["content"].as_str().unwrap().contains("hmm</think>"),
            "{msg}"
        );
        assert!(msg.get("reasoning_content").is_none());
    }

    /// No-tools GLM render equals `llama_chat_apply_template`'s built-in
    /// CHATGLM_4 path apart from what the jinja adds by design (the reasoning
    /// header and `<think>` generation prompt); both emit `[gMASK]<sop>` once,
    /// as text — the GLM vocab sets no add-BOS, so tokenizing with
    /// `add_special` adds no second BOS.
    #[test]
    fn glm_reasoning_effort_reaches_template() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let p = |e| {
            t.render(&user(), None, None, false, e, false)
                .unwrap()
                .prompt
        };
        assert!(p(None).contains("Reasoning Effort: Max"), "{}", p(None));
        assert!(p(Some("max")).contains("Reasoning Effort: Max"));
        assert!(p(Some("medium")).contains("Reasoning Effort: Max"));
        assert!(p(Some("low")).contains("Reasoning Effort: Low"));
        assert!(p(Some("high")).contains("Reasoning Effort: High"));
    }

    /// DeepSeek-V4.1 renders effort as a 1-100 budget: integers verbatim,
    /// `max` → 100, `low` → 50, absent → `high` (75).
    #[test]
    fn deepseek_v41_numeric_reasoning_effort_reaches_template() {
        let t = ChatTemplates::from_source(DS41).unwrap();
        let p = |e| {
            t.render(&user(), None, None, false, e, false)
                .unwrap()
                .prompt
        };
        for (e, n) in [
            (Some("10"), 10),
            (Some("1"), 1),
            (Some("100"), 100),
            (Some("max"), 100),
            (Some("low"), 50),
            (None, 75),
        ] {
            let s = p(e);
            assert!(
                s.contains(&format!("Reasoning Effort: {n} (range 1-100")),
                "{e:?}: {s}"
            );
        }
    }

    #[test]
    fn glm_no_tools_render_starts_like_legacy() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let p = t
            .render(&user(), None, None, false, None, false)
            .unwrap()
            .prompt;
        assert!(p.starts_with("[gMASK]<sop>"), "{p}");
        assert_eq!(p.matches("[gMASK]<sop>").count(), 1, "{p}");
        assert!(p.contains("<|user|>"), "{p}");
        assert!(p.contains("weather in Paris?<|assistant|>"), "{p}");
    }

    const DS41_1214: &str =
        include_str!("../../golem-model/templates/deepseek-v4.1-flash-1214.jinja");

    #[test]
    fn deepseek_v41_1214_tool_calls_parse_and_trigger_on_dsml() {
        let t = ChatTemplates::from_source(DS41_1214).unwrap();
        let r = t
            .render(&user(), Some(&tools()), None, false, None, false)
            .unwrap();
        assert_eq!(
            r.tool_grammar().unwrap().unwrap().trigger,
            "<｜DSML｜ calls>"
        );
        let text = "need weather</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n\
                    <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
                    </｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let msg = r.parser.parse(text, false).unwrap();
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
    }

    #[test]
    fn deepseek_v41_1214_renders_earlier_turns_with_their_markers() {
        assert!(!DS41_1214.contains("bos_token") && !DS41_1214.contains("eos_token"));
        let t = ChatTemplates::from_source(DS41_1214).unwrap();
        let chat = serde_json::json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Bye"}])
        .to_string();
        let r = t.render(&chat, None, None, false, None, false).unwrap();
        assert_eq!(
            r.prompt,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the \
             value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜></think>Hello.\
             <｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>"
        );
    }

    #[test]
    fn deepseek_v41_1214_renders_a_tool_round_trip() {
        let t = ChatTemplates::from_source(DS41_1214).unwrap();
        let chat = serde_json::json!([
            {"role": "user", "content": "weather in Paris?"},
            {"role": "assistant", "content": "", "reasoning_content": "need weather",
             "tool_calls": [{"id": "c1", "type": "function", "function": {
                 "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "18 C"}])
        .to_string();
        let r = t
            .render(&chat, Some(&tools()), None, false, None, false)
            .unwrap();
        assert!(r.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>"));
        let turns = &r.prompt[r.prompt.find("<｜User｜>").unwrap()..];
        assert_eq!(
            turns,
            "<｜User｜>weather in Paris?<｜Assistant｜><think>need weather</think>\n\n\
             <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n\
             <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>\
             <｜User｜><tool_result>18 C</tool_result><｜Assistant｜><think>"
        );
    }
}

#[cfg(test)]
mod no_think_tests {
    use super::*;

    const GLM: &str = include_str!("../../golem-model/templates/glm-5.3-flash.jinja");

    fn tools() -> String {
        serde_json::json!([{"type":"function","function":{"name":"get_weather","parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])
        .to_string()
    }

    fn user() -> String {
        serde_json::json!([{"role":"user","content":"weather in Paris?"}]).to_string()
    }

    /// No-think closes the `<|assistant|><think>` generation prompt with the
    /// template's own empty form; the effort header cannot be suppressed, so
    /// the shim pins it to `Low`.
    #[test]
    fn no_think_prefills_empty_think_block() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let r = t.render(&user(), None, None, false, None, true).unwrap();
        assert!(
            r.prompt.ends_with("<|assistant|><think></think>"),
            "got: {:?}",
            r.prompt
        );
        assert!(
            r.prompt.contains("Reasoning Effort: Low"),
            "got: {:?}",
            r.prompt
        );
    }

    /// Same pin against the GGUF-verified fixture path used by the other
    /// template tests (byte-identical to the real UD-Q4_K_XL GGUF's
    /// `tokenizer.chat_template`).
    #[test]
    fn no_think_prefills_empty_think_block_gguf_fixture() {
        let t = ChatTemplates::from_source(include_str!(
            "../../golem-model/templates/glm-5.3-flash.jinja"
        ))
        .unwrap();
        let r = t.render(&user(), None, None, false, None, true).unwrap();
        assert!(
            r.prompt.ends_with("<|assistant|><think></think>"),
            "got: {:?}",
            r.prompt
        );
    }

    /// The whole point of the prefill: output generated after the closed
    /// think block parses as `content`, never as reasoning.
    #[test]
    fn no_think_output_parses_as_content_not_reasoning() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let r = t.render(&user(), None, None, false, None, true).unwrap();
        let msg = r.parser.parse("It is sunny.", false).unwrap();
        assert_eq!(msg["content"], "It is sunny.");
        assert!(msg.get("reasoning_content").is_none(), "{msg}");
    }

    /// Forced tool calls must still work with the prefill: the shim patches
    /// the generation prefix the eager grammar walk-forward skips over.
    #[test]
    fn no_think_with_named_choice_forced_tool_call() {
        let t = ChatTemplates::from_source(GLM).unwrap();
        let choice = r#"{"type":"function","function":{"name":"get_weather"}}"#;
        let r = t
            .render(&user(), Some(&tools()), Some(choice), false, None, true)
            .unwrap();
        assert!(
            r.prompt.ends_with("<|assistant|><think></think>"),
            "got: {:?}",
            r.prompt
        );
        assert!(!r.grammar.is_empty());
        let root = r
            .grammar
            .lines()
            .find(|l| l.starts_with("root ::="))
            .unwrap();
        assert!(
            !root
                .split_whitespace()
                .any(|w| w.starts_with("until-") && w.ends_with('?')),
            "{root}"
        );
        assert!(root.ends_with("tool-call"), "{root}");
        let msg = r
            .parser
            .parse(
                "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
                false,
            )
            .unwrap();
        let tc = &msg["tool_calls"][0]["function"];
        assert_eq!(tc["name"], "get_weather");
        assert!(msg.get("reasoning_content").is_none(), "{msg}");
    }

    const QWEN: &str = include_str!("../tests/fixtures/qwen3.6-35b-a3b.jinja");

    #[test]
    fn qwen_no_think_renders_closed_think_block() {
        let t = ChatTemplates::from_source(QWEN).unwrap();
        let r = t.render(&user(), None, None, false, None, true).unwrap();
        assert!(
            r.prompt.trim_end().ends_with("</think>"),
            "got: {:?}",
            r.prompt
        );
    }

    #[test]
    fn qwen_think_splits_reasoning() {
        let t = ChatTemplates::from_source(QWEN).unwrap();
        let r = t.render(&user(), None, None, false, None, false).unwrap();
        let msg = r.parser.parse("hmm</think>It is sunny.", false).unwrap();
        assert_eq!(msg["content"].as_str().unwrap().trim(), "It is sunny.");
        assert!(msg["reasoning_content"].as_str().unwrap().contains("hmm"));
    }

    #[test]
    fn qwen_tool_call_parses() {
        let t = ChatTemplates::from_source(QWEN).unwrap();
        let r = t
            .render(&user(), Some(&tools()), None, false, None, true)
            .unwrap();
        let msg = r
            .parser
            .parse(
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                false,
            )
            .unwrap();
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
    }

    const QWEN4: &str = include_str!("../../golem-model/templates/qwen4-35b-a3b.jinja");

    #[test]
    fn qwen4_no_think_renders_compact_closed_think_block() {
        let t = ChatTemplates::from_source(QWEN4).unwrap();
        let r = t.render(&user(), None, None, false, None, true).unwrap();
        assert!(r.prompt.ends_with("<think></think>"), "got: {:?}", r.prompt);
    }

    #[test]
    fn qwen4_think_splits_compact_reasoning() {
        let t = ChatTemplates::from_source(QWEN4).unwrap();
        let r = t.render(&user(), None, None, false, None, false).unwrap();
        assert!(r.prompt.ends_with("<think>"), "got: {:?}", r.prompt);
        let msg = r.parser.parse("hmm</think>It is sunny.", false).unwrap();
        assert_eq!(msg["content"], "It is sunny.");
        assert_eq!(msg["reasoning_content"], "hmm");
    }

    #[test]
    fn qwen4_tool_call_parses_after_compact_think() {
        let t = ChatTemplates::from_source(QWEN4).unwrap();
        let r = t
            .render(&user(), Some(&tools()), None, false, None, true)
            .unwrap();
        let msg = r
            .parser
            .parse(
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                false,
            )
            .unwrap();
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
    }

    /// A template that ignores `enable_thinking` and opens `<think>\n` gets the
    /// close appended after the whitespace.
    #[test]
    fn no_think_appends_close_after_think_newline() {
        let t = ChatTemplates::from_source(
            "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\
             {%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}",
        )
        .unwrap();
        let r = t.render(&user(), None, None, false, None, true).unwrap();
        assert!(
            r.prompt.trim_end().ends_with("</think>"),
            "got: {:?}",
            r.prompt
        );
    }
}
