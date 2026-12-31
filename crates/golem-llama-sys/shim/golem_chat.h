// C ABI over llama.cpp's chat layer (common/chat.h): template rendering with
// tools, tool-call grammars, and output parsing. Every C++ exception is caught
// here and reported as a nonzero return. Owned strings are freed with
// golem_chat_str_free.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

struct llama_model;
struct llama_vocab;
struct llama_sampler;

typedef struct golem_chat golem_chat;

// Templates from `model` metadata (chatml when it ships none), or from
// `tmpl_override` when non-NULL and non-empty (`model` may then be NULL).
// NULL on failure, or when both are absent. `bos`/`eos` (may be NULL) are the
// template's `bos_token`/`eos_token` without a `model`, which else provides them.
golem_chat * golem_chat_init(const struct llama_model * model, const char * tmpl_override,
                             const char * bos, const char * eos);

// messages/tools/tool_choice are OpenAI JSON (tools/tool_choice may be NULL;
// tool_choice is "auto"|"none"|"required" or {"type":"function","function":{"name":..}}).
// out_prompt/out_grammar are malloc'd; out_handle indexes the parser params kept
// in `chat` until golem_chat_release. `reasoning_inline` != 0 leaves reasoning
// and its markers in `content` when parsing. `reasoning_effort` (may be NULL)
// is passed to the template as the `reasoning_effort` variable (an integer
// when it is 1-3 ASCII digits without a leading zero, else a string); when `no_think`
// != 0 and `reasoning_effort` is empty, it is pinned to "low". `no_think` != 0
// appends the template's empty-think closer ("</think>") to the prompt and the
// generation prompt. Returns 0 on success.
// generation prompt. Return codes: 0 success; 1 bad arguments; 2 named
// tool_choice not among tools; 3 allocation failure; 4 `no_think` set but the
// template's generation prompt has no `<think>` to close; 5 internal error.
int golem_chat_apply(golem_chat * chat, const char * messages_json, const char * tools_json,
                     const char * tool_choice, int reasoning_inline, const char * reasoning_effort,
                     int no_think, char ** out_prompt, char ** out_grammar, int * out_handle);

// Grammar sampler for `handle` (lazy with its triggers, or eager with the
// generation prompt prefilled), or *out = NULL when the request has no
// grammar. The caller owns the sampler. Returns 0 on success.
int golem_chat_grammar_sampler(golem_chat * chat, int handle, const struct llama_vocab * vocab,
                               struct llama_sampler ** out);

// Where the grammar of `handle` starts, for a sampler outside llama.cpp:
// `out_trigger` is the text that activates a lazy grammar and is part of it;
// for an eager one it is empty and `out_prefix` is the generation prompt the
// grammar must first be advanced past. Both are malloc'd. Returns 0 on success,
// 3 when a lazy grammar has anything but one word trigger.
int golem_chat_grammar_start(golem_chat * chat, int handle, char ** out_trigger, char ** out_prefix);

// Parses generated `text` into an OpenAI assistant message JSON
// {content, reasoning_content, tool_calls}. Returns 0 on success.
int golem_chat_parse(golem_chat * chat, int handle, const char * text, int is_partial, char ** out_msg_json);

// Frees the stored parser params for that request.
void golem_chat_release(golem_chat * chat, int handle);

void golem_chat_str_free(char * s);
void golem_chat_free(golem_chat * chat);

#ifdef __cplusplus
}
#endif
