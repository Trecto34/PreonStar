/* unit tests: request defaults, thinking/effort, prompt rendering, tool-call parsing and memory.
 * Split out of server_18_parse_options.inc (textual include, order matters: see MAP.md). */
static void test_request_defaults_match_qwen_api(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    TEST_ASSERT(r.think_mode == P36_THINK_HIGH);
    TEST_ASSERT(r.temperature == P36_DEFAULT_TEMPERATURE);
    TEST_ASSERT(r.top_p == P36_DEFAULT_TOP_P);
    TEST_ASSERT(r.top_k == 0);
    TEST_ASSERT(r.min_p == P36_DEFAULT_MIN_P);
    TEST_ASSERT(r.preserve_thinking);
    TEST_ASSERT(!r.temperature_set && !r.top_p_set && !r.top_k_set && !r.min_p_set);

    float temperature, top_p, min_p;
    int top_k;
    p36_engine_sampling_defaults(NULL, &temperature, &top_k, &top_p, &min_p);
    TEST_ASSERT(temperature == P36_DEFAULT_TEMPERATURE);
    TEST_ASSERT(top_p == P36_DEFAULT_TOP_P);
    TEST_ASSERT(top_k == 0);
    TEST_ASSERT(min_p == P36_DEFAULT_MIN_P);
    request_free(&r);
}

static void test_explicit_sampling_wins_in_thinking_mode(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    float temperature, top_p, min_p;
    int top_k;

    request_sampling(&r, &temperature, &top_k, &top_p, &min_p);
    TEST_ASSERT(temperature == P36_DEFAULT_TEMPERATURE);
    TEST_ASSERT(top_p == P36_DEFAULT_TOP_P);
    TEST_ASSERT(top_k == 0);
    TEST_ASSERT(min_p == P36_DEFAULT_MIN_P);

    r.temperature = 0.0f;
    r.top_p = 0.75f;
    r.top_k = 17;
    r.min_p = 0.01f;
    r.temperature_set = r.top_p_set = r.top_k_set = r.min_p_set = true;
    request_sampling(&r, &temperature, &top_k, &top_p, &min_p);
    TEST_ASSERT(temperature == 0.0f);
    TEST_ASSERT(top_p == 0.75f);
    TEST_ASSERT(top_k == 17);
    TEST_ASSERT(min_p == 0.01f);
    request_free(&r);

    /* Precedence: remote client JSON > server launch flags > model defaults. */
    server srv = {0};
    srv.default_temperature = 0.6f;
    srv.default_temperature_set = true;
    srv.default_top_k = 40;
    srv.default_top_k_set = true;
    request r2;
    request_init(&r2, REQ_CHAT, 128);
    request_apply_default_penalties(&r2, &srv);
    /* Simulate remote client overriding top_k and top_p. */
    r2.top_k = 12;
    r2.top_k_set = true;
    r2.top_p = 0.9f;
    r2.top_p_set = true;
    request_apply_model_sampling_defaults(NULL, &r2);
    TEST_ASSERT(r2.temperature == 0.6f && r2.temperature_set);   /* launch flag beats model default */
    TEST_ASSERT(r2.top_k == 12 && r2.top_k_set);                 /* client beats launch flag */
    TEST_ASSERT(r2.top_p == 0.9f && r2.top_p_set);               /* client beats model default */
    TEST_ASSERT(r2.min_p == P36_DEFAULT_MIN_P && !r2.min_p_set); /* unset falls back to model default */
    request_free(&r2);
}

static void test_request_peek_model(void) {
    char *m = request_peek_model("{\"model\":\"RavenX\",\"messages\":[]}");
    TEST_ASSERT(m && !strcmp(m, "RavenX"));
    free(m);
    /* A nested "model" key (tool schema) must not win over the top level. */
    m = request_peek_model("{\"tools\":[{\"function\":{\"parameters\":{\"model\":\"x\"}}}],"
                           "\"messages\":[{\"content\":\"say \\\"model\\\"\"}],\"model\":\"B\"}");
    TEST_ASSERT(m && !strcmp(m, "B"));
    free(m);
    m = request_peek_model("{\"tools\":[{\"model\":\"x\"}]}");
    TEST_ASSERT(m == NULL);
    m = request_peek_model(" { \"stream\" : true , \"model\" : \"C\" } ");
    TEST_ASSERT(m && !strcmp(m, "C"));
    free(m);
    TEST_ASSERT(request_peek_model("{\"model\":42}") == NULL);
    TEST_ASSERT(request_peek_model("not json") == NULL);
    TEST_ASSERT(request_peek_model("{\"model\":") == NULL);
    TEST_ASSERT(request_peek_model(NULL) == NULL);
}

static void test_reasoning_effort_mapping(void) {
    p36_think_mode mode = P36_THINK_NONE;
    TEST_ASSERT(parse_reasoning_effort_name("none", &mode) && mode == P36_THINK_NONE);
    TEST_ASSERT(think_mode_from_enabled(true, mode) == P36_THINK_NONE);
    TEST_ASSERT(parse_reasoning_effort_name("low", &mode) && mode == P36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("minimal", &mode) && mode == P36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("medium", &mode) && mode == P36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("high", &mode) && mode == P36_THINK_HIGH);
    TEST_ASSERT(parse_reasoning_effort_name("xhigh", &mode) && mode == P36_THINK_XHIGH);
    TEST_ASSERT(parse_reasoning_effort_name("max", &mode) && mode == P36_THINK_MAX);
    TEST_ASSERT(parse_reasoning_effort_name("0", &mode) && mode == P36_THINK_NONE);
    TEST_ASSERT(parse_reasoning_effort_name("1", &mode) && mode == P36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("33", &mode) && mode == P36_THINK_LOW);
    TEST_ASSERT(parse_reasoning_effort_name("34", &mode) && mode == P36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("50", &mode) && mode == P36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("66", &mode) && mode == P36_THINK_MEDIUM);
    TEST_ASSERT(parse_reasoning_effort_name("67", &mode) && mode == P36_THINK_XHIGH);
    TEST_ASSERT(parse_reasoning_effort_name("100", &mode) && mode == P36_THINK_XHIGH);
    TEST_ASSERT(parse_reasoning_effort_name("001", &mode) && mode == P36_THINK_LOW);
    TEST_ASSERT(think_mode_from_enabled(false, mode) == P36_THINK_NONE);
    TEST_ASSERT(!parse_reasoning_effort_name("banana", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("101", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("-1", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("1.5", &mode));
    TEST_ASSERT(!parse_reasoning_effort_name("99999999999999999999", &mode));
    uint32_t min_ctx = p36_think_max_min_context();
    TEST_ASSERT(min_ctx == 98304);
    TEST_ASSERT(p36_think_mode_for_context(P36_THINK_MAX, (int)min_ctx - 1) == P36_THINK_HIGH);
    TEST_ASSERT(p36_think_mode_for_context(P36_THINK_MAX, (int)min_ctx) == P36_THINK_MAX);
    TEST_ASSERT(think_mode_from_enabled(true, P36_THINK_HIGH) == P36_THINK_HIGH);
    g_force_nothink = true;
    TEST_ASSERT(think_mode_from_enabled(true, P36_THINK_HIGH) == P36_THINK_NONE);
    TEST_ASSERT(think_mode_from_enabled(true, P36_THINK_MAX) == P36_THINK_NONE);
    g_force_nothink = false;
}

static void test_api_thinking_controls_parse(void) {
    bool enabled = true;
    bool got = false;
    int budget = 0;
    const char *thinking = "{\"type\":\"disabled\",\"budget_tokens\":1024}";
    TEST_ASSERT(parse_thinking_control_value(&thinking, &enabled, &got, &budget));
    TEST_ASSERT(got);
    TEST_ASSERT(!enabled);
    TEST_ASSERT(budget == 1024);
    got = false;
    thinking = "null";
    TEST_ASSERT(parse_thinking_control_value(&thinking, &enabled, &got, &budget));
    TEST_ASSERT(!got);
    thinking = "true";
    TEST_ASSERT(parse_thinking_control_value(&thinking, &enabled, &got, &budget));
    TEST_ASSERT(got);
    TEST_ASSERT(enabled);
    thinking = "{\"budget_tokens\":8000.5}";
    TEST_ASSERT(!parse_thinking_control_value(&thinking, &enabled, &got, &budget));
    thinking = "{\"budget_tokens\":-1}";
    TEST_ASSERT(!parse_thinking_control_value(&thinking, &enabled, &got, &budget));

    p36_think_mode mode = P36_THINK_HIGH;
    const char *anth_effort = "{\"effort\":\"max\",\"other\":true}";
    TEST_ASSERT(parse_output_config_effort(&anth_effort, &mode));
    TEST_ASSERT(mode == P36_THINK_MAX);

    const char *openai_effort = "\"xhigh\"";
    mode = P36_THINK_HIGH;
    TEST_ASSERT(parse_reasoning_effort_value(&openai_effort, &mode));
    TEST_ASSERT(mode == P36_THINK_XHIGH);
    openai_effort = "\"50\"";
    TEST_ASSERT(parse_reasoning_effort_value(&openai_effort, &mode));
    TEST_ASSERT(mode == P36_THINK_MEDIUM);
    openai_effort = "\"0\"";
    TEST_ASSERT(parse_reasoning_effort_value(&openai_effort, &mode));
    TEST_ASSERT(mode == P36_THINK_NONE);
    const char *responses_effort = "{\"effort\":\"none\"}";
    TEST_ASSERT(parse_responses_reasoning(&responses_effort, &mode));
    TEST_ASSERT(mode == P36_THINK_NONE);
    responses_effort = "{\"effort\":\"100\"}";
    TEST_ASSERT(parse_responses_reasoning(&responses_effort, &mode));
    TEST_ASSERT(mode == P36_THINK_XHIGH);

    request r = {.qwen38 = true, .thinking_budget = 8000};
    TEST_ASSERT(think_mode_from_budget(&r, P36_THINK_HIGH) == P36_THINK_LOW);
    r.thinking_budget = 16000;
    TEST_ASSERT(think_mode_from_budget(&r, P36_THINK_HIGH) == P36_THINK_MEDIUM);
    r.thinking_budget = 24000;
    TEST_ASSERT(think_mode_from_budget(&r, P36_THINK_HIGH) == P36_THINK_HIGH);
    r.thinking_budget = 24001;
    TEST_ASSERT(think_mode_from_budget(&r, P36_THINK_HIGH) == P36_THINK_XHIGH);
    TEST_ASSERT(think_mode_from_budget(&r, P36_THINK_NONE) == P36_THINK_NONE);
    r.qwen38 = false;
    TEST_ASSERT(think_mode_from_budget(&r, P36_THINK_HIGH) == P36_THINK_HIGH);
}

static void test_qwen38_effort_prompt(void) {
    chat_msgs msgs = {0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("system"),
                                     .content = xstrdup("Be precise.")});
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("user"),
                                     .content = xstrdup("Hello")});
    char *low = render_chat_prompt_text_model(&msgs, NULL, NULL,
        P36_THINK_LOW, false, true, true);
    char *medium = render_chat_prompt_text_model(&msgs, NULL, NULL,
        P36_THINK_MEDIUM, false, true, true);
    char *xhigh = render_chat_prompt_text_model(&msgs, NULL, NULL,
        P36_THINK_XHIGH, false, true, true);
    char *off = render_chat_prompt_text_model(&msgs, NULL, NULL,
        P36_THINK_NONE, false, true, true);
    char *moe = render_chat_prompt_text_model(&msgs, NULL, NULL,
        P36_THINK_LOW, false, false, true);
    TEST_ASSERT(strstr(low, "<|im_start|>system\nReasoning effort is set to low.") == low);
    TEST_ASSERT(strstr(low, "\n\nBe precise.<|im_end|>") != NULL);
    TEST_ASSERT(strstr(medium, "Reasoning effort is set to") == NULL);
    TEST_ASSERT(strstr(xhigh, "<|im_start|>system\nReasoning effort is set to xhigh.") == xhigh);
    TEST_ASSERT(strstr(off, "Reasoning effort is set to") == NULL);
    TEST_ASSERT(strstr(off, "<think>\n\n</think>\n\n") != NULL);
    TEST_ASSERT(strstr(moe, "Reasoning effort is set to") == NULL);
    free(low);
    free(medium);
    free(xhigh);
    free(off);
    free(moe);
    chat_msgs_free(&msgs);
}

static void test_render_think_max_prompt_prefix(void) {
    chat_msgs msgs = {0};
    chat_msg sys = {0};
    sys.role = xstrdup("system");
    sys.content = xstrdup("You are terse.");
    chat_msgs_push(&msgs, sys);
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("Hello");
    chat_msgs_push(&msgs, user);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_MAX);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, p36_think_max_prefix()) != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>system\nYou are terse.<|im_end|>\n") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>") != NULL);
    TEST_ASSERT(strstr(prompt, "</think>") == NULL);

    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_render_non_thinking_prompt_closes_think(void) {
    chat_msgs msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("Hello");
    chat_msgs_push(&msgs, user);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_NONE);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, p36_think_max_prefix()) == NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_render_drops_old_reasoning_without_tools(void) {
    chat_msgs msgs = {0};
    chat_msg user1 = {0};
    user1.role = xstrdup("user");
    user1.content = xstrdup("first");
    chat_msgs_push(&msgs, user1);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup("old hidden reasoning");
    assistant.content = xstrdup("first answer");
    chat_msgs_push(&msgs, assistant);
    chat_msg user2 = {0};
    user2.role = xstrdup("user");
    user2.content = xstrdup("second");
    chat_msgs_push(&msgs, user2);

    char *prompt = render_chat_prompt_text_profile(
        &msgs, NULL, NULL, P36_THINK_HIGH, false, false);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "old hidden reasoning") == NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>assistant\nfirst answer<|im_end|>\n") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>user\nsecond<|im_end|>\n<|im_start|>assistant\n<think>") != NULL);

    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_render_preserves_reasoning_with_tools(void) {
    chat_msgs msgs = {0};
    chat_msg user1 = {0};
    user1.role = xstrdup("user");
    user1.content = xstrdup("first");
    chat_msgs_push(&msgs, user1);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup("tool reasoning");
    assistant.content = xstrdup("");
    tool_call tc = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"pwd\"}");
    tool_calls_push(&assistant.calls, tc);
    chat_msgs_push(&msgs, assistant);
    chat_msg tool = {0};
    tool.role = xstrdup("tool");
    tool.content = xstrdup("/tmp");
    chat_msgs_push(&msgs, tool);

    char *prompt = render_chat_prompt_text(&msgs, "{}", NULL, P36_THINK_HIGH);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "<think>\ntool reasoning\n</think>") != NULL);
    TEST_ASSERT(strstr(prompt, "<tool_response>\n/tmp\n</tool_response>") != NULL);
    free(prompt);

    prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "<think>\ntool reasoning\n</think>") != NULL);
    TEST_ASSERT(strstr(prompt, "<tool_response>\n/tmp\n</tool_response>") != NULL);

    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_tool_prompt_args_preserve_call_order(void) {
    tool_calls calls = make_swapped_bash_call();
    buf b = {0};
    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    const char *command = strstr(b.ptr, "<parameter=command>");
    const char *description = strstr(b.ptr, "<parameter=description>");
    const char *timeout = strstr(b.ptr, "<parameter=timeout>");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(timeout != NULL);
    TEST_ASSERT(description < command);
    TEST_ASSERT(command < timeout);
    buf_free(&b);
    tool_calls_free(&calls);
}

static void test_openai_tool_args_preserve_call_order(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.tool_orders = make_bash_order();
    tool_calls calls = make_swapped_bash_call();
    buf b = {0};
    append_tool_calls_json(&b, &calls, "test", &r.tool_orders);
    const char *command = strstr(b.ptr, "\\\"command\\\"");
    const char *description = strstr(b.ptr, "\\\"description\\\"");
    const char *timeout = strstr(b.ptr, "\\\"timeout\\\"");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(timeout != NULL);
    TEST_ASSERT(description < command);
    TEST_ASSERT(command < timeout);
    buf_free(&b);
    tool_calls_free(&calls);
    request_free(&r);
}

static void test_anthropic_thinking_and_tool_args_preserve_call_order(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.tool_orders = make_bash_order();
    tool_calls calls = make_swapped_bash_call();
    buf b = {0};
    append_anthropic_content(&b, "done", "thinking text", &calls, "msg_1", &r.tool_orders);
    const char *thinking = strstr(b.ptr, "\"type\":\"thinking\"");
    const char *text = strstr(b.ptr, "\"type\":\"text\"");
    const char *tool = strstr(b.ptr, "\"type\":\"tool_use\"");
    const char *command = strstr(b.ptr, "\"command\"");
    const char *description = strstr(b.ptr, "\"description\"");
    TEST_ASSERT(thinking != NULL);
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(thinking < text);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(description < command);
    buf_free(&b);
    tool_calls_free(&calls);
    request_free(&r);
}

static void test_parse_short_qwen_tool_and_canonical_suffix(void) {
    const char *generated =
        "<think>need a tool</think>"
        "<tool_call>\n"
        "<function=bash>\n"
        "<parameter=description>\nlist files\n</parameter>\n"
        "<parameter=command>\nls -la\n</parameter>\n"
        "</function>\n"
        "</tool_call>";
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "need a tool"));
    TEST_ASSERT(content && content[0] == '\0');
    TEST_ASSERT(calls.len == 1);

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = P36_THINK_HIGH;
    r.tool_orders = make_bash_order();
    char *suffix = build_tool_checkpoint_suffix(&r, content, reasoning, &calls);
    const char *command = strstr(suffix, "<parameter=command>");
    const char *description = strstr(suffix, "<parameter=description>");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(description < command);
    TEST_ASSERT(strstr(suffix, "</think>") != NULL);
    TEST_ASSERT(strstr(suffix, "<|im_end|>\n") != NULL);

    free(suffix);
    free(content);
    free(reasoning);
    tool_calls_free(&calls);
    request_free(&r);
}

static void test_qwen_tool_parser_preserves_multiline_parameters(void) {
    const char *generated =
        "review done\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "path>\n/private/tmp/tetris.c\n" P36_PARAM_END "\n"
        P36_PARAM_START "oldText>\nold <text>\nsecond line\n" P36_PARAM_END "\n"
        P36_PARAM_START "newText>\nnew text\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(content && !strcmp(content, "review done"));
    TEST_ASSERT(calls.len == 1);
    TEST_ASSERT(calls.v[0].name && !strcmp(calls.v[0].name, "edit"));
    TEST_ASSERT(strstr(calls.v[0].arguments, "\"path\":\"/private/tmp/tetris.c\"") != NULL);
    TEST_ASSERT(strstr(calls.v[0].arguments, "\"oldText\":\"old <text>\\nsecond line\"") != NULL);
    TEST_ASSERT(strstr(calls.v[0].arguments, "\"newText\":\"new text\"") != NULL);

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

/* ---- Truncated tool call / reasoning semantics (chat completions) ---- */
typedef struct {
    char *content, *reasoning;
    tool_calls calls;
    const char *finish;
    bool incomplete, recovered;
} trunc_result;

static void trunc_parse(trunc_result *o, const char *text, bool thinking, bool has_tools,
                        const char *finish) {
    memset(o, 0, sizeof(*o));
    o->finish = finish;
    char err[64];
    parse_generated_message_for_response(text, thinking, has_tools, strstr(text, P36_TOOL_CALLS_START) != NULL,
                                         &o->finish, err, sizeof(err), &o->content, &o->reasoning,
                                         &o->calls, &o->recovered, &o->incomplete);
}

static void trunc_free(trunc_result *o) {
    free(o->content); free(o->reasoning); tool_calls_free(&o->calls);
}

#define TC_CALL "<tool_call>\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n" \
                "<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>"

static void test_truncated_generation_semantics(void) {
    trunc_result o;
    /* 1. cut inside reasoning */
    trunc_parse(&o, "I should write the file", true, true, "length");
    TEST_ASSERT(o.content && !o.content[0] && o.reasoning && !strcmp(o.reasoning, "I should write the file"));
    TEST_ASSERT(o.calls.len == 0 && !o.incomplete && !strcmp(o.finish, "length"));
    trunc_free(&o);
    /* 2a. cut exactly after </think>; 2b. cut inside the delimiter */
    trunc_parse(&o, "plan</think>", true, true, "length");
    TEST_ASSERT(o.content && !o.content[0] && o.reasoning && !strcmp(o.reasoning, "plan"));
    trunc_free(&o);
    trunc_parse(&o, "plan</thi", true, true, "length");
    TEST_ASSERT(o.content && !o.content[0] && o.reasoning && !strcmp(o.reasoning, "plan"));
    trunc_free(&o);
    /* 3. after reasoning, before the tool call starts */
    trunc_parse(&o, "plan</think>\n\n", true, true, "length");
    TEST_ASSERT(o.content && !o.content[0] && o.reasoning && !strcmp(o.reasoning, "plan"));
    TEST_ASSERT(o.calls.len == 0 && !o.incomplete);
    trunc_free(&o);
    trunc_parse(&o, "plan</think>\n\n<tool_ca", true, true, "length");
    TEST_ASSERT(o.content && !o.content[0] && o.calls.len == 0);
    trunc_free(&o);
    /* 4. halfway through the tool name; 5. halfway through the arguments */
    const char *cuts[] = {
        "plan</think>\n\n<tool_call>\n<function=wri",
        "plan</think>\n\n<tool_call>\n<function=write>\n<parameter=pa",
        "plan</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhel",
    };
    for (size_t i = 0; i < sizeof(cuts) / sizeof(cuts[0]); i++) {
        trunc_parse(&o, cuts[i], true, true, "length");
        TEST_ASSERT(o.incomplete && o.calls.len == 0);
        TEST_ASSERT(o.content && !o.content[0]);
        TEST_ASSERT(o.reasoning && !strcmp(o.reasoning, "plan"));
        TEST_ASSERT(!strcmp(o.finish, "length") && !o.recovered);
        trunc_free(&o);
    }
    /* 6. complete call that exactly fills the budget */
    trunc_parse(&o, "plan</think>\n\n" TC_CALL, true, true, "length");
    TEST_ASSERT(!o.incomplete && o.calls.len == 1 && !strcmp(o.calls.v[0].name, "write"));
    TEST_ASSERT(o.content && !o.content[0]);
    trunc_free(&o);
    /* 7. complete call followed by attempted prose: the call wins, prose is dropped */
    trunc_parse(&o, "plan</think>\n\n" TC_CALL "\n\nDone, the file is written.", true, true, "stop");
    TEST_ASSERT(o.calls.len == 1 && o.content && !o.content[0] && !o.incomplete);
    trunc_free(&o);
    /* two calls, the second cut off: keep the first, flag the loss */
    trunc_parse(&o, "plan</think>\n\n" TC_CALL "\n<tool_call>\n<function=wri", true, true, "length");
    TEST_ASSERT(o.calls.len == 1 && o.incomplete);
    trunc_free(&o);
    /* 8. action_budget abort mid-marker never leaves a fragment in content */
    trunc_parse(&o, "I will now do it. <tool_ca", false, true, "action_budget");
    TEST_ASSERT(o.content && !strcmp(o.content, "I will now do it. ") && o.calls.len == 0);
    trunc_free(&o);
    trunc_parse(&o, "Again. <tool_ca", false, true, "repetition");
    TEST_ASSERT(o.content && !strcmp(o.content, "Again. ") && !strcmp(o.finish, "repetition"));
    trunc_free(&o);
    /* non-thinking request, truncated call after prose */
    trunc_parse(&o, "Sure.\n<tool_call>\n<function=wr", false, true, "length");
    TEST_ASSERT(o.incomplete && o.content && !strcmp(o.content, "Sure.") && !o.reasoning);
    trunc_free(&o);
    /* closed but malformed call keeps the legacy text recovery */
    trunc_parse(&o, "x\n<tool_call>\n<function=>\n</tool_call>", false, true, "tool_calls");
    TEST_ASSERT(o.recovered && !o.incomplete && strstr(o.content, "<tool_call>"));
    trunc_free(&o);
    /* 10. normal chat and tool-less truncation are unchanged */
    trunc_parse(&o, "think</think>\n\nHello world", true, false, "stop");
    TEST_ASSERT(o.content && !strcmp(o.content, "Hello world") && !strcmp(o.reasoning, "think"));
    trunc_free(&o);
    trunc_parse(&o, "Partial answer that was cut", false, false, "length");
    TEST_ASSERT(o.content && !strcmp(o.content, "Partial answer that was cut") && !o.incomplete);
    trunc_free(&o);
    trunc_parse(&o, "Say <tool_call> literally", false, false, "length");   /* no tools: plain text */
    TEST_ASSERT(o.content && strstr(o.content, "<tool_call>"));
    trunc_free(&o);
}

/* 9. Streaming: whatever prefix the stream is cut at, no delimiter or tool
 * markup reaches user-visible content, and the final chunk flags the loss. */
static void test_truncated_stream_never_leaks_markup(void) {
    const char *full = "plan the work</think>\n\n" TC_CALL;
    size_t n = strlen(full);
    for (size_t cut = 1; cut <= n; cut += 3) {
        int sv[2];
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        if (sv[0] < 0 || sv[1] < 0) return;
        request r;
        request_init(&r, REQ_CHAT, 128);
        r.api = API_OPENAI;
        r.stream = true;
        r.think_mode = P36_THINK_HIGH;
        r.has_tools = true;
        r.tool_orders = make_bash_order();
        openai_stream st;
        openai_stream_start(&r, &st);
        char *raw = xstrndup(full, cut);
        TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_cut", &st, raw, cut, false));
        trunc_result o;
        trunc_parse(&o, raw, true, true, "length");
        r.incomplete_tool_call = o.incomplete;
        TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "chatcmpl_cut", &st, raw, cut,
                                           &o.calls, o.calls.len ? "tool_calls" : o.finish, 10, 4));
        shutdown(sv[0], SHUT_WR);
        char *out = read_socket_text(sv[1]);
        /* user-visible fields only: reasoning_content may carry text, never delimiters */
        TEST_ASSERT(strstr(out, "</think>") == NULL);
        TEST_ASSERT(strstr(out, "<think>") == NULL);
        TEST_ASSERT(strstr(out, "<tool_call>") == NULL);
        TEST_ASSERT(strstr(out, "<function=") == NULL);
        TEST_ASSERT(strstr(out, "<parameter=") == NULL);
        TEST_ASSERT(strstr(out, "\"content\":\"plan") == NULL);   /* reasoning never relabelled as content */
        bool complete = cut == n;
        TEST_ASSERT(complete || o.calls.len == 0);
        if (o.incomplete) TEST_ASSERT(strstr(out, "\"incomplete_tool_call\":true") != NULL);
        else TEST_ASSERT(strstr(out, "incomplete_tool_call") == NULL);
        if (complete) TEST_ASSERT(o.calls.len == 1 && strstr(out, "\"finish_reason\":\"tool_calls\"") != NULL);
        free(out); free(raw);
        trunc_free(&o);
        openai_stream_free(&st);
        request_free(&r);
        close(sv[0]);
        close(sv[1]);
    }
}

static void test_tool_arguments_preserve_schema_strings(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.stream = true;
    r.think_mode = P36_THINK_NONE;
    r.has_tools = true;
    const char *schemas =
        "[{\"type\":\"function\",\"function\":{\"name\":\"write\",\"parameters\":{"
        "\"type\":\"object\",\"properties\":{\"content\":{\"type\":\"string\"},"
        "\"count\":{\"type\":\"integer\"},\"enabled\":{\"type\":\"boolean\"},"
        "\"options\":{\"type\":\"object\"},\"items\":{\"type\":\"array\"}}}}},"
        "{\"name\":\"typed\",\"input_schema\":{\"properties\":{"
        "\"content\":{\"type\":\"integer\"}}}}]";
    char *prompt_schemas = NULL;
    TEST_ASSERT(parse_tools_value(&schemas, &prompt_schemas, &r.tool_orders));
    free(prompt_schemas);
    const char *values[] = {
        "119", "119\n", "true", "false", "null", "{}", "[1, 2]",
        "\"119\"", " 119 \n", "\n119\n", "é </parameter> &lt;\n",
    };
    size_t count = sizeof(values) / sizeof(*values);
    for (size_t i = 0; i <= count; i++) {
        buf args = {0}, raw = {0};
        buf_puts(&args, "{\"content\":");
        if (i < count) json_escape(&args, values[i]);
        else buf_puts(&args, "119");
        buf_puts(&args, ",\"count\":119,\"enabled\":true,\"options\":{\"n\":1},\"items\":[1,2]}");
        tool_call tc = {0};
        tc.name = xstrdup(i < count ? "write" : "typed");
        tc.arguments = buf_take(&args);
        tool_calls expected = {0};
        tool_calls_push(&expected, tc);
        append_qwen_tool_calls_text(&raw, &expected, &r.tool_orders, false);

        char *content = NULL, *reasoning = NULL;
        char err[128] = {0};
        const char *finish = "tool_calls";
        tool_calls calls = {0};
        TEST_ASSERT(parse_generated_message_for_response_with_orders(raw.ptr, false, true, true,
                    &r.tool_orders, &finish, err, sizeof(err), &content, &reasoning, &calls,
                    NULL, NULL));
        TEST_ASSERT(calls.len == 1);
        TEST_ASSERT(calls.len && !strcmp(calls.v[0].arguments, expected.v[0].arguments));

        int sv[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        if (sv[0] >= 0 && sv[1] >= 0) {
            openai_stream st;
            openai_stream_start(&r, &st);
            for (size_t n = 1; n <= raw.len; n++) {
                TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "schema_strings",
                            &st, raw.ptr, n, false));
            }
            TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "schema_strings", &st,
                        raw.ptr, raw.len, &calls, finish, 10, 10));
            shutdown(sv[0], SHUT_WR);
            char *wire = read_socket_text(sv[1]);
            buf streamed = {0};
            const char *p = wire;
            while ((p = strstr(p, "\"arguments\":")) != NULL) {
                p += strlen("\"arguments\":");
                char *fragment = NULL;
                if (!json_string(&p, &fragment)) {
                    TEST_ASSERT(false);
                    break;
                }
                buf_puts(&streamed, fragment);
                free(fragment);
            }
            TEST_ASSERT(streamed.ptr && !strcmp(streamed.ptr, expected.v[0].arguments));
            buf_free(&streamed);
            free(wire);
            openai_stream_free(&st);
            close(sv[0]);
            close(sv[1]);
        }
        free(content);
        free(reasoning);
        tool_calls_free(&calls);
        tool_calls_free(&expected);
        buf_free(&raw);
    }
    request_free(&r);
}

static void test_tool_parse_failure_returns_recoverable_finish(void) {
    const char *generated =
        "trying a tool\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START ">\n"
        P36_TOOL_CALLS_END;

    char err[128] = {0};
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    const char *finish = "tool_calls";
    bool recovered = false;

    TEST_ASSERT(!parse_generated_message_for_response(generated,
                                                       false,
                                                       true,
                                                       true,
                                                       &finish,
                                                       err,
                                                       sizeof(err),
                                                       &content,
                                                       &reasoning,
                                                       &calls,
                                                       &recovered,
                                                       NULL));
    TEST_ASSERT(recovered);
    TEST_ASSERT(!strcmp(finish, "stop"));
    TEST_ASSERT(!strcmp(err, "invalid tool call"));
    TEST_ASSERT(content && strstr(content, P36_TOOL_CALLS_START) != NULL);
    TEST_ASSERT(reasoning == NULL);
    TEST_ASSERT(calls.len == 0);

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

static void test_thinking_tool_markers_are_not_executable(void) {
    const char *valid =
        "<think>reasoning " P36_TOOL_CALLS_START "</think>\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>pwd" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};

    TEST_ASSERT(parse_generated_message_ex(valid, true, &content, &reasoning, &calls));
    TEST_ASSERT(reasoning && strstr(reasoning, P36_TOOL_CALLS_START) != NULL);
    TEST_ASSERT(calls.len == 1 && !strcmp(calls.v[0].name, "bash"));
    free(content);
    free(reasoning);
    tool_calls_free(&calls);

    const char *unclosed = "reasoning " P36_TOOL_CALLS_START;
    content = reasoning = NULL;
    memset(&calls, 0, sizeof(calls));
    TEST_ASSERT(parse_generated_message_ex(unclosed, true, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 0);
    TEST_ASSERT(content && !strcmp(content, ""));
    TEST_ASSERT(reasoning && !strcmp(reasoning, unclosed));
    free(content);
    free(reasoning);
    tool_calls_free(&calls);

    const char *recovered =
        "<think>reasoning\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>pwd" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    content = reasoning = NULL;
    memset(&calls, 0, sizeof(calls));
    TEST_ASSERT(parse_generated_message_ex(recovered, true,
                                           &content, &reasoning, &calls));
    TEST_ASSERT(content && !strcmp(content, ""));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "reasoning"));
    TEST_ASSERT(calls.len == 1 && !strcmp(calls.v[0].name, "bash"));
    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

static void test_tool_checkpoint_suffix_is_future_prompt_canonical(void) {
    tool_schema_orders orders = make_bash_order();
    const char *tool_schemas =
        "{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"command\":{},\"description\":{},\"timeout\":{}}}}";

    chat_msgs prefix_msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("inspect");
    chat_msgs_push(&prefix_msgs, user);
    char *prompt_text = render_chat_prompt_text(&prefix_msgs, tool_schemas,
                                                &orders, P36_THINK_HIGH);

    const char *generated =
        "need a tool</think>\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>\ncd /tmp && git diff 2>/dev/null\n" P36_PARAM_END "\n"
        P36_PARAM_START "timeout>\n10\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 1);
    TEST_ASSERT(strstr(calls.v[0].arguments, "cd /tmp && git diff 2>/dev/null") != NULL);
    TEST_ASSERT(strstr(calls.v[0].arguments, "&amp;&amp;") == NULL);

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = P36_THINK_HIGH;
    r.tool_orders = orders;
    memset(&orders, 0, sizeof(orders));
    char *suffix = build_tool_checkpoint_suffix(&r, content, reasoning, &calls);
    TEST_ASSERT(strstr(suffix, "cd /tmp && git diff 2>/dev/null") != NULL);
    TEST_ASSERT(strstr(suffix, "&amp;&amp;") == NULL);
    TEST_ASSERT(strstr(suffix, "2&gt;/dev/null") == NULL);
    buf canonical = {0};
    buf_puts(&canonical, prompt_text);
    buf_puts(&canonical, suffix);

    chat_msgs history_msgs = {0};
    chat_msg user2 = {0};
    user2.role = xstrdup("user");
    user2.content = xstrdup("inspect");
    chat_msgs_push(&history_msgs, user2);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup(reasoning ? reasoning : "");
    assistant.content = xstrdup(content ? content : "");
    assistant.calls = calls;
    memset(&calls, 0, sizeof(calls));
    chat_msgs_push(&history_msgs, assistant);
    char *future_prompt = render_chat_prompt_text(&history_msgs, tool_schemas,
                                                  &r.tool_orders, P36_THINK_HIGH);

    TEST_ASSERT(!memcmp(future_prompt, canonical.ptr, canonical.len));

    free(future_prompt);
    buf_free(&canonical);
    free(suffix);
    free(prompt_text);
    free(content);
    free(reasoning);
    chat_msgs_free(&history_msgs);
    chat_msgs_free(&prefix_msgs);
    tool_calls_free(&calls);
    request_free(&r);
    tool_schema_orders_free(&orders);
}

static void test_tool_checkpoint_minifies_json_parameters(void) {
    tool_schema_orders orders = {0};
    tool_schema_orders_add_json(&orders,
        "{\"name\":\"edit\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{},\"edits\":{}}}}");
    const char *tool_schemas =
        "{\"name\":\"edit\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{},\"edits\":{}}}}";

    chat_msgs prefix_msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("edit");
    chat_msgs_push(&prefix_msgs, user);
    char *prompt_text = render_chat_prompt_text(&prefix_msgs, tool_schemas,
                                                &orders, P36_THINK_HIGH);

    const char *generated =
        "need edit</think>\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "path>\n/tmp/file\n" P36_PARAM_END "\n"
        P36_PARAM_START "edits>\n"
        "[{\"oldText\": \"status=created\", \"newText\": \"status=created\\nstatus2=resumed\"}]"
        "\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(calls.len == 1);

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = P36_THINK_HIGH;
    r.tool_orders = orders;
    memset(&orders, 0, sizeof(orders));
    char *suffix = build_tool_checkpoint_suffix(&r, content, reasoning, &calls);
    buf canonical = {0};
    buf_puts(&canonical, prompt_text);
    buf_puts(&canonical, suffix);

    chat_msgs history_msgs = {0};
    chat_msg user2 = {0};
    user2.role = xstrdup("user");
    user2.content = xstrdup("edit");
    chat_msgs_push(&history_msgs, user2);
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup(reasoning ? reasoning : "");
    assistant.content = xstrdup(content ? content : "");
    assistant.calls = calls;
    memset(&calls, 0, sizeof(calls));
    chat_msgs_push(&history_msgs, assistant);
    char *future_prompt = render_chat_prompt_text(&history_msgs, tool_schemas,
                                                  &r.tool_orders, P36_THINK_HIGH);

    TEST_ASSERT(!memcmp(future_prompt, canonical.ptr, canonical.len));

    free(future_prompt);
    buf_free(&canonical);
    free(suffix);
    free(prompt_text);
    free(content);
    free(reasoning);
    chat_msgs_free(&history_msgs);
    chat_msgs_free(&prefix_msgs);
    tool_calls_free(&calls);
    request_free(&r);
    tool_schema_orders_free(&orders);
}

static void test_tool_memory_replays_sampled_qwen_tool(void) {
    const char *generated =
        "<think>need shell</think>\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>\nls -la\n" P36_PARAM_END "\n"
        P36_PARAM_START "timeout>\n10\n" P36_PARAM_END "\n"
        P36_PARAM_START "description>\nlist files\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls sampled = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &sampled));
    TEST_ASSERT(sampled.len == 1);

    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.tool_mu, NULL);
    assign_tool_call_ids(&s, &sampled, API_OPENAI);
    TEST_ASSERT(sampled.v[0].id != NULL);
    TEST_ASSERT(!strncmp(sampled.v[0].id, "call_", 5));
    tool_memory_remember(&s, &sampled);

    chat_msgs msgs = {0};
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    assistant.reasoning = xstrdup(reasoning ? reasoning : "");
    assistant.content = xstrdup(content ? content : "");
    tool_call tc = {0};
    tc.id = xstrdup(sampled.v[0].id);
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"description\":\"list files\",\"command\":\"ls -la\",\"timeout\":10}");
    tool_calls_push(&assistant.calls, tc);
    chat_msgs_push(&msgs, assistant);

    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&s, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text != NULL);
    TEST_ASSERT(stats.mem == 1);
    TEST_ASSERT(stats.disk == 0);
    TEST_ASSERT(stats.canonical == 0);
    TEST_ASSERT(stats.missing_ids == 0);
    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    const char *command = strstr(prompt, "<parameter=command>");
    const char *timeout = strstr(prompt, "<parameter=timeout>");
    const char *description = strstr(prompt, "<parameter=description>");
    TEST_ASSERT(command != NULL);
    TEST_ASSERT(timeout != NULL);
    TEST_ASSERT(description != NULL);
    TEST_ASSERT(command < timeout);
    TEST_ASSERT(timeout < description);

    free(prompt);
    chat_msgs_free(&msgs);
    free(content);
    free(reasoning);
    tool_calls_free(&sampled);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_tool_memory_preserves_empty_think_per_id(void) {
    const char *generated =
        "<tool_call>\n<function=bash>\n<parameter=command>pwd</parameter>\n"
        "</function>\n</tool_call>";
    server s = {0};
    pthread_mutex_init(&s.tool_mu, NULL);
    tool_calls sampled = {0};
    char *content = NULL, *reasoning = NULL;
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &sampled));
    TEST_ASSERT(sampled.len == 1);
    for (int i = 0; i < 2; i++) {
        free(sampled.v[0].id);
        sampled.v[0].id = xstrdup(i ? "call_thinking" : "call_empty");
        sampled.replay_empty_think = i == 0;
        tool_memory_remember(&s, &sampled);
    }
    /* Identical tool text shares a block, but each ID retains its own prelude. */
    const char *ids[] = {"call_empty", "call_thinking", "call_unknown"};
    for (int i = 0; i < 3; i++) {
        chat_msgs msgs = {0};
        chat_msg assistant = {.role = xstrdup("assistant")};
        tool_call call = {.id = xstrdup(ids[i]), .name = xstrdup("bash"),
                          .arguments = xstrdup("{\"command\":\"pwd\"}")};
        tool_calls_push(&assistant.calls, call);
        chat_msgs_push(&msgs, assistant);
        tool_memory_attach_to_messages(&s, &msgs, NULL);
        TEST_ASSERT(msgs.v[0].calls.replay_empty_think == (i == 0));
        char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
        const char *start = strstr(prompt, "<|im_start|>assistant\n");
        TEST_ASSERT(start != NULL);
        if (start) {
            start += strlen("<|im_start|>assistant\n");
            TEST_ASSERT((strncmp(start, "<think>\n\n</think>\n\n", 19) == 0) == (i == 0));
        }
        free(prompt);
        chat_msgs_free(&msgs);
    }
    free(content);
    free(reasoning);
    tool_calls_free(&sampled);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_exact_tool_replay_can_be_disabled(void) {
    const char *tool_text =
        "\n\n<tool_call>\n"
        "<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n"
        "</tool_call>";

    server s = {0};
    pthread_mutex_init(&s.tool_mu, NULL);
    tool_memory_put(&s, "call_disabled", tool_text);
    s.disable_exact_tool_replay = true;

    chat_msgs msgs = {0};
    chat_msg assistant = {0};
    assistant.role = xstrdup("assistant");
    tool_call tc = {0};
    tc.id = xstrdup("call_disabled");
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"canonical\"}");
    tool_calls_push(&assistant.calls, tc);
    chat_msgs_push(&msgs, assistant);

    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&s, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text == NULL);
    TEST_ASSERT(stats.canonical == 1);
    TEST_ASSERT(stats.missing_ids == 1);

    FILE *fp = tmpfile();
    TEST_ASSERT(fp != NULL);
    uint64_t bytes = 123;
    TEST_ASSERT(kv_tool_map_write(&s, fp, tool_text, &bytes));
    TEST_ASSERT(bytes == 0);

    if (fp) fclose(fp);
    chat_msgs_free(&msgs);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_qwen_tool_decode_state_separates_structure_and_payload(void) {
    qwen_tool_decode_tracker tracker;
    qwen_tool_decode_tracker_init(&tracker);

    const char *prefix =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n";
    TEST_ASSERT(qwen_tool_decode_state_for_text(prefix, strlen(prefix)) ==
                QWEN_TOOL_DECODE_STRUCTURAL);
    qwen_tool_decode_tracker_update(&tracker, prefix, strlen(prefix));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_STRUCTURAL);

    const char *path_param =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "path>\n/tmp/a.py";
    TEST_ASSERT(qwen_tool_decode_state_for_text(path_param, strlen(path_param)) ==
                QWEN_TOOL_DECODE_PAYLOAD);
    qwen_tool_decode_tracker_update(&tracker, path_param, strlen(path_param));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_PAYLOAD);

    const char *path_closing =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "path>\n/tmp/a.py</";
    TEST_ASSERT(qwen_tool_decode_state_for_text(path_closing, strlen(path_closing)) ==
                QWEN_TOOL_DECODE_STRUCTURAL);
    qwen_tool_decode_tracker_update(&tracker, path_closing, strlen(path_closing));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_STRUCTURAL);

    const char *json_struct =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "edits>\n[{";
    TEST_ASSERT(qwen_tool_decode_state_for_text(json_struct, strlen(json_struct)) ==
                QWEN_TOOL_DECODE_PAYLOAD);
    qwen_tool_decode_tracker_init(&tracker);
    qwen_tool_decode_tracker_update(&tracker, json_struct, strlen(json_struct));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_PAYLOAD);

    const char *json_string =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "edits>\n[{\"newText\":\"for i in";
    TEST_ASSERT(qwen_tool_decode_state_for_text(json_string, strlen(json_string)) ==
                QWEN_TOOL_DECODE_PAYLOAD);
    qwen_tool_decode_tracker_init(&tracker);
    qwen_tool_decode_tracker_update(&tracker, json_string, strlen(json_string));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_PAYLOAD);

    const char *done =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "edits>\n[]"
        P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    TEST_ASSERT(qwen_tool_decode_state_for_text(done, strlen(done)) ==
                QWEN_TOOL_DECODE_OUTSIDE);
    qwen_tool_decode_tracker_init(&tracker);
    qwen_tool_decode_tracker_update(&tracker, done, strlen(done));
    TEST_ASSERT(tracker.decode == QWEN_TOOL_DECODE_OUTSIDE);
}

static void test_tool_memory_max_ids_prunes_oldest(void) {
    const char *a_tool = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\na\n</parameter>\n</function>\n</tool_call>";
    const char *b_tool = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\nb\n</parameter>\n</function>\n</tool_call>";
    const char *c_tool = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\nc\n</parameter>\n</function>\n</tool_call>";

    server s = {0};
    pthread_mutex_init(&s.tool_mu, NULL);
    s.tool_mem.max_entries = 2;
    tool_memory_put(&s, "call_a", a_tool);
    tool_memory_put(&s, "call_b", b_tool);
    tool_memory_put(&s, "call_c", c_tool);

    chat_msgs msgs = {0};
    chat_msg a = {0};
    a.role = xstrdup("assistant");
    tool_call tc = {.id = xstrdup("call_a"), .name = xstrdup("bash"), .arguments = xstrdup("{}")};
    tool_calls_push(&a.calls, tc);
    chat_msgs_push(&msgs, a);

    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&s, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text == NULL);
    TEST_ASSERT(stats.canonical == 1);
    TEST_ASSERT(stats.missing_ids == 1);

    chat_msgs_free(&msgs);
    tool_memory_free(&s.tool_mem);
    pthread_mutex_destroy(&s.tool_mu);
}

static void test_qwen_tool_call_rendering(void) {
    tool_calls calls = {0};
    tool_call tc = {0};
    tc.name = xstrdup("get_weather");
    tc.arguments = xstrdup("{\"location\":\"Rome\",\"units\":\"celsius\"}");
    tool_calls_push(&calls, tc);

    buf b = {0};
    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "<tool_call>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "</tool_call>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "<function=get_weather>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "<parameter=location>\nRome\n</parameter>") != NULL);
    TEST_ASSERT(strstr(b.ptr, "<parameter=units>\ncelsius\n</parameter>") != NULL);

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls parsed = {0};
    char *cp = xstrdup(b.ptr);
    TEST_ASSERT(parse_generated_message(cp, &content, &reasoning, &parsed));
    TEST_ASSERT(parsed.len == 1);
    TEST_ASSERT(parsed.v[0].name && !strcmp(parsed.v[0].name, "get_weather"));
    TEST_ASSERT(strstr(parsed.v[0].arguments, "\"location\":\"Rome\"") != NULL);

    free(cp);
    free(content);
    free(reasoning);
    tool_calls_free(&parsed);
    buf_free(&b);
    tool_calls_free(&calls);

    tool_calls multi = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"ls\"}");
    tool_calls_push(&multi, tc);
    tc.name = xstrdup("edit");
    tc.arguments = xstrdup("{\"filePath\":\"/tmp/a\"}");
    tool_calls_push(&multi, tc);

    b = (buf){0};
    append_qwen_tool_calls_text(&b, &multi, NULL, false);
    const char *rendered_multi = b.ptr ? b.ptr : "";
    TEST_ASSERT(strstr(rendered_multi, "<tool_call>") != NULL);
    TEST_ASSERT(strstr(rendered_multi, "</tool_call>\n<tool_call>") != NULL);
    TEST_ASSERT(strstr(rendered_multi, "</tool_call>\n\n<tool_call>") == NULL);
    int count = 0;
    for (const char *p = rendered_multi; (p = strstr(p, "<tool_call>")) != NULL; p++) count++;
    TEST_ASSERT(count == 2);

    buf_free(&b);
    tool_calls_free(&multi);

    tool_calls scalar = {0};
    tc = (tool_call){
        .name = xstrdup("odd_tool"),
        .arguments = xstrdup("[1,true,null]"),
    };
    tool_calls_push(&scalar, tc);
    append_qwen_tool_calls_text(&b, &scalar, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "<function=odd_tool>\n[1,true,null]</function>") != NULL);
    buf_free(&b);
    tool_calls_free(&scalar);
}

static void test_tool_separator_whitespace_is_not_content(void) {
    const char *generated =
        "<think>need a tool</think>"
        "I will inspect the files.\n\n\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "description>\nlist files\n" P36_PARAM_END "\n"
        P36_PARAM_START "command>\nls -la\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    char *content = NULL;
    char *reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(generated, &content, &reasoning, &calls));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "need a tool"));
    TEST_ASSERT(content && !strcmp(content, "I will inspect the files."));
    TEST_ASSERT(calls.len == 1);

    free(content);
    free(reasoning);
    tool_calls_free(&calls);
}

static void test_qwen_tool_prompt_preserves_tool_supplied_text(void) {
    tool_calls calls = {0};
    tool_call tc = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"echo 2>&1 && echo done\",\"count\":1}");
    tool_calls_push(&calls, tc);

    buf b = {0};
    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "echo 2>&1 && echo done") != NULL);
    TEST_ASSERT(strstr(b.ptr, "2&gt;&amp;1") == NULL);
    TEST_ASSERT(strstr(b.ptr, "&amp;&amp;") == NULL);
    buf_free(&b);
    tool_calls_free(&calls);

    memset(&calls, 0, sizeof(calls));
    memset(&tc, 0, sizeof(tc));
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"printf native-qwen\",\"count\":1}");
    tool_calls_push(&calls, tc);

    append_qwen_tool_calls_text(&b, &calls, NULL, false);
    TEST_ASSERT(strstr(b.ptr, "printf native-qwen") != NULL);
    buf_free(&b);
    tool_calls_free(&calls);

    chat_msgs msgs = {0};
    chat_msg tool = {0};
    tool.role = xstrdup("tool");
    tool.content = xstrdup("<tool_call>not a real tool call");
    chat_msgs_push(&msgs, tool);
    char *prompt = render_chat_prompt_text(&msgs, "{}", NULL, P36_THINK_HIGH);
    TEST_ASSERT(prompt != NULL);
    TEST_ASSERT(strstr(prompt, "<tool_response>\n<tool_call>not a real tool call\n</tool_response>") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_stop_list_parses_all_sequences(void) {
    stop_list stops = {0};
    const char *json = "[\"END\",\"STOP\"]";
    TEST_ASSERT(parse_stop(&json, &stops));
    TEST_ASSERT(stops.len == 2);
    TEST_ASSERT(stops.max_len == 4);

    size_t pos = 0, len = 0;
    TEST_ASSERT(stop_list_find_from(&stops, "hello STOP tail END", 0, &pos, &len));
    TEST_ASSERT(pos == strlen("hello "));
    TEST_ASSERT(len == strlen("STOP"));
    TEST_ASSERT(stop_list_stream_safe_len(&stops, strlen("abcdef")) == 3);
    stop_list_clear(&stops);
    free(stops.v);
}

static void test_stop_list_streaming_holds_and_trims_stop_text(void) {
    stop_list stops = {0};
    const char *json = "[\"</END>\",\"STOP\"]";
    TEST_ASSERT(parse_stop(&json, &stops));

    size_t safe = stop_list_stream_safe_len(&stops, strlen("hello </"));
    TEST_ASSERT(safe == strlen("hel"));

    size_t pos = 0, len = 0;
    TEST_ASSERT(stop_list_find_from(&stops, "answer STOP hidden", 0, &pos, &len));
    TEST_ASSERT(pos == strlen("answer "));
    TEST_ASSERT(len == strlen("STOP"));

    stop_list_clear(&stops);
    free(stops.v);
}

static char *test_nested_json_array(int depth) {
    buf b = {0};
    for (int i = 0; i < depth; i++) buf_putc(&b, '[');
    buf_putc(&b, '0');
    for (int i = 0; i < depth; i++) buf_putc(&b, ']');
    return buf_take(&b);
}

static void test_json_skip_has_nesting_limit(void) {
    char *ok = test_nested_json_array(JSON_MAX_NESTING);
    const char *p = ok;
    TEST_ASSERT(json_skip_value(&p));
    TEST_ASSERT(*p == '\0');
    free(ok);

    char *bad = test_nested_json_array(JSON_MAX_NESTING + 1);
    p = bad;
    TEST_ASSERT(!json_skip_value(&p));
    free(bad);
}

static void test_json_string_handles_surrogates(void) {
    const char *p = "\"paired \\ud83d\\ude80 lone \\ud83d text badlow \\ud83d\\u0041 low \\ude80\"";
    char *s = NULL;
    TEST_ASSERT(json_string(&p, &s));
    TEST_ASSERT(s != NULL);
    TEST_ASSERT(strstr(s, "paired \xf0\x9f\x9a\x80") != NULL);
    TEST_ASSERT(strstr(s, "lone \xef\xbf\xbd text") != NULL);
    TEST_ASSERT(strstr(s, "badlow \xef\xbf\xbd" "A") != NULL);
    TEST_ASSERT(strstr(s, "low \xef\xbf\xbd") != NULL);
    TEST_ASSERT(*p == '\0');
    free(s);
}

static void test_json_owned_replacement_is_atomic(void) {
    char *value = xstrdup("old");
    const char *p = "\"new\"";
    TEST_ASSERT(json_string_replace(&p, &value));
    TEST_ASSERT(!strcmp(value, "new"));

    p = "\"unterminated";
    TEST_ASSERT(!json_string_replace(&p, &value));
    TEST_ASSERT(!strcmp(value, "new"));
    free(value);

    int integer = 0;
    p = "NaN";
    TEST_ASSERT(!json_int(&p, &integer));
    p = "Infinity";
    TEST_ASSERT(!json_int(&p, &integer));

    double number = 0.0;
    p = "NaN";
    TEST_ASSERT(!json_number(&p, &number));
    p = "-Infinity";
    TEST_ASSERT(!json_number(&p, &number));
    p = "1e9999";
    TEST_ASSERT(!json_number(&p, &number));
}

static void test_answer_loop(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    TEST_ASSERT(!answer_guard_enabled(&r));
    r.repetition_guard = true;
    TEST_ASSERT(answer_guard_enabled(&r));
    r.json_mode = 1;
    TEST_ASSERT(!answer_guard_enabled(&r));
    r.json_mode = 0;
    r.api = API_RESPONSES;
    TEST_ASSERT(!answer_guard_enabled(&r));
    r.api = API_ANTHROPIC;
    TEST_ASSERT(!answer_guard_enabled(&r));
    r.api = API_OPENAI;
    r.kind = REQ_COMPLETION;
    TEST_ASSERT(!answer_guard_enabled(&r));
    r.kind = REQ_CHAT;
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, NULL, "repetition"));
    request_free(&r);

    /* 각 문자를 여러 토큰으로 쪼개도 탐지 시점과 유효한 본문 끝을 구분한다. */
    const char *phrases[] = {"again ", "반복", "同じ", "повтор ", "تكرار ", "दोबारा ", "좋아요~~~", "a"};
    for (size_t k = 0; k < sizeof(phrases) / sizeof(phrases[0]); k++) {
        buf b = {0};
        for (int i = 0; i < 256; i++) buf_puts(&b, phrases[k]);
        struct answer_loop loop = {0};
        size_t n;
        for (n = 1; n <= b.len; n++) {
            if (answer_loop_feed(&loop, b.ptr, n, 1, false)) break;
        }
        TEST_ASSERT(n <= b.len);
        TEST_ASSERT(loop.valid_len >= 96 && loop.valid_len <= 288);
        TEST_ASSERT(loop.valid_len <= n && n <= loop.valid_len + 3);
        TEST_ASSERT(utf8_stream_safe_len(b.ptr, 0, loop.valid_len, false) == loop.valid_len);
        buf_free(&b);
    }

    buf b = {0};
    struct answer_loop loop = {0};

    /* 모든 토큰이 글자 도중에 끝나도 완성된 접두부에서 반복을 찾는다. */
    const char *units[] = {"λ", "가", "𠀀"};
    for (size_t k = 0; k < sizeof(units) / sizeof(units[0]); k++) {
        size_t width = strlen(units[k]);
        for (int i = 0; i < 128; i++) buf_puts(&b, units[k]);
        for (size_t phase = 0; phase < width; phase++) {
            loop = (struct answer_loop){0};
            size_t prev = 0, hit_len = 0;
            for (size_t n = width + phase; n < b.len; n += width) {
                if (answer_loop_feed(&loop, b.ptr, n, n - prev, false)) {
                    hit_len = n;
                    break;
                }
                prev = n;
            }
            TEST_ASSERT(hit_len == 192 + phase);
            TEST_ASSERT(loop.valid_len == 192);
            TEST_ASSERT(utf8_stream_safe_len(b.ptr, 0, hit_len, false) == loop.valid_len);
        }
        buf_free(&b);
    }

    /* 코드 안의 연속 한글은 본문 반복으로 이어 붙이지 않는다. */
    loop = (struct answer_loop){0};
    buf_puts(&b, "```\n");
    for (int i = 0; i < 96; i++) buf_puts(&b, "가");
    for (size_t n = 1; n <= b.len; n++)
        TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, n, 1, false));
    buf_free(&b);
    loop = (struct answer_loop){0};
    const char *line = "This deliberately longer sentence repeats itself.\n";
    for (int i = 1; i <= 4; i++) {
        buf_puts(&b, line);
        TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, strlen(line), false) == (i == 4));
    }
    buf_free(&b);

    /* 매 토큰 끝의 공백 192바이트가 더 긴 주기의 문자를 가리지 않아야 한다. */
    for (size_t period = 193; period <= 256; period += 63) {
        char padded[256];
        memset(padded, ' ', sizeof(padded));
        padded[0] = 'A';
        loop = (struct answer_loop){0};
        for (int i = 1; i <= 4; i++) {
            buf_append(&b, padded, period);
            TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, period, false) == (i == 4));
        }
        buf_free(&b);
    }

    /* 깨진 바이트 경계를 넘어 두 번의 짧은 반복을 하나로 세지 않는다. */
    loop = (struct answer_loop){0};
    for (int i = 0; i < 80; i++) buf_putc(&b, 'a');
    for (int i = 0; i < 4; i++) buf_putc(&b, (char)0x80);
    for (int i = 0; i < 96; i++) buf_putc(&b, 'a');
    for (size_t n = 1; n <= b.len; n++)
        TEST_ASSERT(answer_loop_feed(&loop, b.ptr, n, 1, false) == (n == b.len));
    buf_free(&b);

    /* 주기 양쪽의 같은 글자와 16비트 위치 순환을 한꺼번에 확인한다. */
    for (int width = 512; width <= 513; width++) {
        loop = (struct answer_loop){0};
        for (int i = 0; i < 65000; i++) buf_putc(&b, ' ');
        TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, b.len, false));
        for (int i = 1; i <= 4; i++) {
            size_t before = b.len;
            buf_puts(&b, "끝");
            for (int j = 1; j < width - 1; j++)
                buf_printf(&b, "%c%c%c", 0xea, 0xb0 + j / 64, 0x80 + j % 64);
            buf_puts(&b, "끝");
            TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, b.len - before, false) ==
                        (width == 512 && i == 4));
        }
        buf_free(&b);
    }

    /* 한 글자가 많이 겹쳐도 서로 다른 번호는 보존하고 긴 동일 주기는 찾는다. */
    for (int repeat = 0; repeat <= 1; repeat++) {
        loop = (struct answer_loop){0};
        for (int i = 1; i <= 12; i++) {
            size_t before = b.len;
            for (int j = 0; j < 61; j++) buf_putc(&b, 'a');
            buf_printf(&b, "%d ", repeat ? 1 : i);
            bool hit = answer_loop_feed(&loop, b.ptr, b.len, b.len - before, false);
            TEST_ASSERT(hit == (repeat && i == 4));
            if (hit) break;
        }
        buf_free(&b);
    }

    /* 짧은 접미사가 계속 겹쳐도 번호가 다르면 중단하지 않는다.
     * 경계 뒤에는 첫 글자만 유효한 24글자 단위도 정확히 네 번에 잡는다. */
    loop = (struct answer_loop){0};
    for (int i = 0; i < 80; i++) {
        for (int j = 0; j < 30; j++) buf_puts(&b, "ab");
        buf_printf(&b, "%d ", i);
    }
    buf_putc(&b, '|');
    size_t restart = b.len;
    for (int i = 0; i < 4; i++) {
        buf_putc(&b, 'X');
        for (int j = 0; j < 23; j++) buf_putc(&b, ' ');
    }
    for (size_t n = 1; n <= b.len; n++)
        TEST_ASSERT(answer_loop_feed(&loop, b.ptr, n, 1, false) == (n == restart + 96));
    buf_free(&b);

    /* 위치가 순환한 뒤에도 오래된 해시나 코드 앞의 본문을 반복으로 세지 않는다. */
    loop = (struct answer_loop){0};
    for (int i = 0; i < 12000; i++) buf_printf(&b, "%05d ", i);
    TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, b.len, false));
    for (int i = 1; i <= 96; i++) {
        buf_putc(&b, '!');
        TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, 1, false) == (i == 96));
    }
    buf_free(&b);
    const char *chains[] = {" → 12", "—1234", " – 42", "→1", "  →  12345678"};
    for (size_t k = 0; k < sizeof(chains) / sizeof(chains[0]); k++) {
        loop = (struct answer_loop){0};
        for (int i = 1; i <= 16; i++) {
            buf_puts(&b, chains[k]);
            TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, strlen(chains[k]), false));
        }
        /* 마지막 숫자 직후 자연 종료라면 기존 종료 사유를 유지한다. */
        const char *boundary = k == 0 ? "—" : k == 1 ? "→" : k == 2 ? "\n" : " ";
        buf_puts(&b, boundary);
        TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, strlen(boundary), false));
        buf_free(&b);
    }
    loop = (struct answer_loop){0};
    for (int i = 0; i < 17; i++) buf_puts(&b, "→123456789 ");
    TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, b.len, false));
    buf_free(&b);
    const char *different[] = {" → 123 ", " → 12.5 ", " → 12,000 ", " → 12e3 "};
    for (size_t k = 0; k < sizeof(different) / sizeof(different[0]); k++) {
        loop = (struct answer_loop){0};
        for (int i = 0; i < 15; i++) buf_puts(&b, " → 12");
        buf_puts(&b, different[k]);
        TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, b.len, false));
        buf_free(&b);
    }
    loop = (struct answer_loop){0};
    for (int i = 0; i < 80; i++) buf_printf(&b, " → %d", i);
    TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, b.len, false));
    buf_free(&b);

    /* 빈 줄, CRLF, 글머리표, 다른 언어와 줄 중간의 토큰 분할을 함께 확인한다. */
    const char *bullets[] = {"- ", "+ ", "• ", "* ", "- ", "• "};
    const char *spaces[] = {" ", "  ", " ", "　", "   ", " "};
    for (int mode = 0; mode < 11; mode++) {
        loop = (struct answer_loop){0};
        if (mode == 9) buf_puts(&b, "~~~\n");
        for (int i = 0; i < 6; i++) {
            if (mode == 0 || mode == 3 || mode == 4)
                buf_printf(&b, "%d. ", i + (mode == 3 && i >= 3 ? 2 : 1));
            if (mode == 1) buf_puts(&b, bullets[i]);
            if (mode == 5) buf_puts(&b, "> ");
            if (mode == 6) buf_puts(&b, "- [ ] ");
            if (mode == 7) buf_puts(&b, "    ");
            if (mode == 10 && i == 3) buf_puts(&b, "\n");
            if (mode == 1) buf_printf(&b, "Please%scheck the details before you continue.", spaces[i]);
            else buf_printf(&b, "예약하신%s좌석의 번호를 확인한 뒤에 탑승하시기 바랍니다.", spaces[i]);
            if (mode == 4) buf_printf(&b, " %d", i);
            if (mode == 8) buf_puts(&b, " | value");
            buf_puts(&b, i == 5 ? "\r\n" : "\r\n\r\n");
        }
        for (size_t n = 1; n <= b.len; n++)
            TEST_ASSERT(answer_loop_feed(&loop, b.ptr, n, 1, false) == (mode < 3 && n == b.len));
        buf_free(&b);
    }

    /* 줄 전체를 비교하되 본문의 숫자와 구두점, 단어 경계를 보존한다. */
    const char *prefixes[] = {"8. ", "9) ", "10、 ", "11. ", "12) ", "13. "};
    const int lengths[] = {17, 18, 240, 241, 18, 18, 18, 18};
    for (int k = 0; k < 8; k++) {
        loop = (struct answer_loop){0};
        for (int i = 0; i < 6; i++) {
            size_t before = b.len;
            buf_puts(&b, prefixes[i]);
            buf_puts(&b, k == 4 ? "abcdefghijklm1" : "abcdefghijklmn");
            buf_puts(&b, k == 5 && i == 3 ? "! 12" : k == 6 && i == 3 ? " .12" :
                         k == 7 && i == 3 ? ". 13" : ". 12");
            for (int j = 18; j < lengths[k]; j++) buf_putc(&b, '0' + j % 10);
            if (lengths[k] == 17) b.len--;
            buf_putc(&b, '\n');
            TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, b.len - before, false) ==
                        ((k == 1 || k == 2) && i == 5));
        }
        buf_free(&b);
    }

    /* 구분선, 표, 코드, 값이 달라지는 목록과 제외 구간은 이어 붙이지 않는다. */
    const char *ordinary[] = {"-", "123 ", "─", "×", "÷", "| value | value |\n", "ok `x` "};
    for (size_t k = 0; k < sizeof(ordinary) / sizeof(ordinary[0]); k++) {
        loop = (struct answer_loop){0};
        for (int i = 0; i < 220; i++) buf_puts(&b, ordinary[k]);
        TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, b.len, false));
        buf_free(&b);
    }
    loop = (struct answer_loop){0};
    for (int i = 0; i < 80; i++) {
        size_t before = b.len;
        buf_printf(&b, "Item number %d has the same prefix.\n", i);
        TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, b.len, b.len - before, false));
    }
    buf_free(&b);
    const char *marks[] = {"`", "```\n", "~~~\n"};
    for (size_t k = 0; k < 3; k++) {
        loop = (struct answer_loop){0};
        buf_puts(&b, marks[k]);
        for (int i = 0; i < 80; i++) buf_puts(&b, "repeat ");
        buf_puts(&b, "\n");
        buf_puts(&b, marks[k]);
        for (size_t i = 1; i <= b.len; i++)
            TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, i, 1, false));
        size_t before = b.len;
        for (int i = 0; i < 80; i++) buf_puts(&b, "repeat ");
        TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, b.len - before, false));
        buf_free(&b);
    }
    loop = (struct answer_loop){0};
    for (int i = 0; i < 512; i++) buf_putc(&b, i % 2 ? 'b' : 'a');
    TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, 80, 80, false));
    TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, 432, 352, true));
    TEST_ASSERT(!answer_loop_feed(&loop, b.ptr, 512, 80, false));
    /* 사고가 끝난 뒤부터만 세고, 감지 토큰 안의 완성된 문자도 보존한다. */
    buf_puts(&b, "abababababababab끝");
    TEST_ASSERT(answer_loop_feed(&loop, b.ptr, b.len, b.len - 512, false));
    TEST_ASSERT(loop.valid_len == b.len);
    buf_free(&b);
}

static void test_chat_agent_budget_fields_parse(void) {
    request r;
    char err[160];
    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"repetition_guard\":\"true\"}", 128, 4096, &r, err, sizeof(err)));
    /* Malformed extension values are rejected; valid ones are exercised live. */
    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"action_budget\":\"x\"}", 128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"stop_after_tool_call\":3}", 128, 4096, &r, err, sizeof(err)));
}

/* response_format shapes.  The full parsers tokenize on success and need an engine, so the accept path
 * of parse_response_format is tested directly and the full parsers only on their reject path (which proves the
 * key is now parsed, not skipped). */
static void test_response_format_parse(void) {
    request r;
    char err[160];
    const char *shapes[] = {
        "{\"type\":\"text\"}",
        "{\"type\":\"json_object\"}",
        "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"a\",\"strict\":true,"
        "\"schema\":{\"type\":\"object\",\"properties\":{\"k\":{\"type\":[\"string\",\"null\"]}}}}}",
        "{\"json_schema\":{\"name\":\"a\"},\"type\":\"json_schema\"}",
        "{\"type\":\"json_schema\",\"json_schema\":{\"strict\":false,\"name\":\"a\"}}",
        "null",
        "{}",
    };
    const int want[] = {0, 1, P36_JSON_MODE_STRICT_SCHEMA, 2, 2, 0, 0};
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        const char *p = shapes[i];
        int mode = -1;
        TEST_ASSERT(parse_response_format(&p, &mode));
        TEST_ASSERT(mode == want[i]);
        TEST_ASSERT(*p == '\0');
    }
    const char *bad[] = {"{\"type\":\"xml\"}", "3", "\"json_object\"", "{\"type\":3}", "{\"type\":\"json_object\""};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        const char *p = bad[i];
        int mode = 0;
        TEST_ASSERT(!parse_response_format(&p, &mode));
    }
    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"response_format\":{\"type\":\"xml\"}}", 128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_completion_request(NULL, NULL,
        "{\"prompt\":\"hi\",\"response_format\":{\"type\":\"xml\"}}", 128, 4096, &r, err, sizeof(err)));
    /* strict json_schema is refused with its own message, not downgraded or reported as bad JSON */
    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"strict\":true}}}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(strstr(err, "strict") != NULL);
    TEST_ASSERT(!parse_completion_request(NULL, NULL,
        "{\"prompt\":\"hi\",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"strict\":true}}}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(strstr(err, "strict") != NULL);
}

static void test_api_parsers_reject_nonfinite_numbers(void) {
    request r;
    char err[160];

    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"temperature\":NaN}", 128, 4096,
        &r, err, sizeof(err)));
    TEST_ASSERT(!parse_responses_request(NULL, NULL,
        "{\"input\":[],\"top_p\":Infinity}", 128, 4096,
        &r, err, sizeof(err)));
    TEST_ASSERT(!parse_anthropic_request(NULL, NULL,
        "{\"messages\":[],\"presence_penalty\":-Infinity}", 128, 4096,
        &r, err, sizeof(err)));
    TEST_ASSERT(!parse_completion_request(NULL, NULL,
        "{\"prompt\":\"hello\",\"frequency_penalty\":1e9999}", 128, 4096,
        &r, err, sizeof(err)));
}

static void test_api_parsers_reject_malformed_duplicate_strings(void) {
    request r;
    char err[160];

    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[],\"model\":\"first\",\"model\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_responses_request(NULL, NULL,
        "{\"input\":[],\"instructions\":\"first\",\"instructions\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_anthropic_request(NULL, NULL,
        "{\"messages\":[],\"system\":\"first\",\"system\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_completion_request(NULL, NULL,
        "{\"prompt\":\"hello\",\"model\":\"first\",\"model\":\"unterminated}",
        128, 4096, &r, err, sizeof(err)));
}

static void test_model_metadata_clamps_completion_to_context(void) {
    buf b = {0};
    append_model_json_values(&b, 32768, 262144);
    TEST_ASSERT(strstr(b.ptr, "\"context_length\":32768") != NULL);
    TEST_ASSERT(strstr(b.ptr, "\"max_completion_tokens\":32768") != NULL);
    buf_free(&b);

    append_model_json_values(&b, 100000, 4096);
    TEST_ASSERT(strstr(b.ptr, "\"context_length\":100000") != NULL);
    TEST_ASSERT(strstr(b.ptr, "\"max_completion_tokens\":4096") != NULL);
    buf_free(&b);
}
