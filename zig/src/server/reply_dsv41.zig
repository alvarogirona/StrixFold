//! A DeepSeek-V4.1 reply read as the official encoder reads it (deepseek-ai/DeepSeek-V4.1-Flash-1017 @1bae0e10
//! encoding/encoding.py parse_message_from_completion_text and parse_tool_calls), for the DeepSeek-V4.1 dialect
//! (messages.dialectOf): the integration owner's decision U40, the reply-side twin of U38/U39. The reasoning runs to
//! </think> (thinking mode), the content to the calls block's "\n\n<｜DSML｜ calls" (only that separator left out, nothing
//! trimmed), and every invoke of the block is a call whatever the request offered, its name as written (namespace::name
//! kept) and its arguments the encoder's JSON text (decode_dsml_to_arguments: {"key": value, ...}, a string="true"
//! value json.dumps'd with ensure_ascii=False, a string="false" one as written). Where the encoder raises (a block it
//! cannot read, text after it) the reply keeps that text as content and makes no call; a reply still thinking at its
//! end is all reasoning. Whole and streamed replies come from the same reading: `shown` is what a streamed reply may
//! show so far, always a prefix of what `parse` gives once it ends. Other dialects keep the served lane's reading
//! (reply_text, tool_parse, tool_stream; reply_parity.zig's record).
const std = @import("std");
const json = @import("json.zig");
const ids = @import("ids.zig");
const reply_text = @import("reply_text.zig");
const deltas = @import("tool_streaming.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const think_end = "</think>";
/// encoding.py's tool_calls_start_token: "\n\n<" + dsml_token + tool_calls_block_name
pub const calls_start = "\n\n<\u{ff5c}DSML\u{ff5c} calls";
const calls_end = "</\u{ff5c}DSML\u{ff5c} calls>";
const invoke_start = "<\u{ff5c}DSML\u{ff5c} invoke";
const invoke_end = "</\u{ff5c}DSML\u{ff5c} invoke";
const param_start = "<\u{ff5c}DSML\u{ff5c} parameter";
const param_end = "/\u{ff5c}DSML\u{ff5c} parameter";

pub const Call = struct { name: []const u8, arguments: []const u8 };
pub const Parsed = struct { reasoning: []const u8, content: []const u8, calls: []const Call };

/// _read_until_stop: the text from `at` to the earliest of `stops` (its index), and where reading goes on.
const Read = struct { content: []const u8, next: usize, stop: ?usize };

fn readUntil(text: []const u8, at: usize, stops: []const []const u8) Read {
    var best: ?usize = null;
    var which: ?usize = null;
    for (stops, 0..) |s, i| if (std.mem.indexOfPos(u8, text, at, s)) |p| if (best == null or p < best.?) {
        best = p;
        which = i;
    };
    const p = best orelse return .{ .content = text[at..], .next = text.len, .stop = null };
    return .{ .content = text[at..p], .next = p + stops[which.?].len, .stop = which };
}

/// The reply's reasoning, content and calls (`thinking`: the prompt opened the think block).
pub fn parse(a: Allocator, text: []const u8, thinking: bool) Allocator.Error!Parsed {
    var at: usize = 0;
    var reasoning: []const u8 = "";
    if (thinking) {
        const r = readUntil(text, 0, &.{ think_end, calls_start });
        reasoning = r.content;
        if (r.stop == null) return .{ .reasoning = reasoning, .content = "", .calls = &.{} }; // still thinking
        if (r.stop.? == 1) return block(a, text, reasoning, "", r.next, r.next - calls_start.len);
        at = r.next;
    }
    const c = readUntil(text, at, &.{calls_start});
    if (c.stop == null) return .{ .reasoning = reasoning, .content = c.content, .calls = &.{} };
    return block(a, text, reasoning, c.content, c.next, at);
}

/// The calls block from `at` (past calls_start); a block the encoder cannot read leaves text[raw..] as the content.
fn block(a: Allocator, text: []const u8, reasoning: []const u8, content: []const u8, at: usize, raw: usize) Allocator.Error!Parsed {
    const calls = parseCalls(a, text, at) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Format => return .{ .reasoning = reasoning, .content = text[raw..], .calls = &.{} },
    };
    return .{ .reasoning = reasoning, .content = content, .calls = calls };
}

/// parse_tool_calls from `at`, then nothing but the end (the caller's tool_ends_text check).
fn parseCalls(a: Allocator, text: []const u8, start: usize) (Allocator.Error || error{Format})![]const Call {
    var calls: std.ArrayList(Call) = .empty;
    var at = start;
    while (at < text.len) {
        const r = readUntil(text, at, &.{ invoke_start, calls_end });
        if (!std.mem.eql(u8, r.content, ">\n")) return error.Format;
        at = r.next;
        if (r.stop == null) return error.Format;
        if (r.stop.? == 1) break;
        const n = readUntil(text, at, &.{ param_start, invoke_end });
        at = n.next;
        const name = toolName(n.content) orelse return error.Format;
        var keys: std.ArrayList([]const u8) = .empty;
        var args: std.ArrayList(u8) = .empty;
        try args.append(a, '{');
        var stop = n.stop;
        while (stop != null and stop.? == 0) {
            const pc = readUntil(text, at, &.{param_end});
            at = pc.next;
            const p = param(pc.content) orelse return error.Format;
            for (keys.items) |k| if (std.mem.eql(u8, k, p.name)) return error.Format; // a duplicate parameter
            try keys.append(a, p.name);
            if (keys.items.len > 1) try args.appendSlice(a, ", ");
            try args.appendSlice(a, try json.stringify(a, .{ .string = p.name }, .{ .ascii = false }));
            try args.appendSlice(a, ": ");
            try args.appendSlice(a, if (p.string) try json.stringify(a, .{ .string = p.value }, .{ .ascii = false }) else p.value);
            const sep = readUntil(text, at, &.{ param_start, invoke_end });
            if (!std.mem.eql(u8, sep.content, ">\n")) return error.Format;
            at = sep.next;
            stop = sep.stop;
        }
        if (stop == null) return error.Format;
        try args.append(a, '}');
        try calls.append(a, .{ .name = name, .arguments = args.items });
    }
    if (at != text.len) return error.Format; // text after the block
    return calls.items;
}

/// Python's \s for the bytes a name line may start with.
fn pySpace(c: u8) bool {
    return c == ' ' or (c >= '\t' and c <= '\r') or (c >= 0x1c and c <= 0x1f);
}

/// ^\s*name="(.*?)">\n$ (DOTALL; $ also before a final newline).
fn toolName(s: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < s.len and pySpace(s[i])) i += 1;
    const r = s[i..];
    if (!std.mem.startsWith(u8, r, "name=\"")) return null;
    const body = r[6..];
    if (std.mem.endsWith(u8, body, "\">\n\n")) return body[0 .. body.len - 4];
    if (std.mem.endsWith(u8, body, "\">\n")) return body[0 .. body.len - 3];
    return null;
}

fn paramHeader(s: []const u8) ?struct { name: []const u8, string: bool, rest: []const u8 } {
    if (!std.mem.startsWith(u8, s, " name=\"")) return null;
    const r = s[7..];
    const t = std.mem.indexOf(u8, r, "\" string=\"true\">");
    const f = std.mem.indexOf(u8, r, "\" string=\"false\">");
    const is_true = t != null and (f == null or t.? < f.?);
    const at = (if (is_true) t else f) orelse return null;
    const rest = r[at + (if (is_true) "\" string=\"true\">".len else "\" string=\"false\">".len) ..];
    return .{ .name = r[0..at], .string = is_true, .rest = rest };
}

/// ^ name="(.*?)" string="(true|false)">(.*?)<$ (DOTALL; $ also before a final newline).
fn param(s: []const u8) ?struct { name: []const u8, string: bool, value: []const u8 } {
    const header = paramHeader(s) orelse return null;
    const rest = header.rest;
    const value = if (std.mem.endsWith(u8, rest, "<")) rest[0 .. rest.len - 1] else if (std.mem.endsWith(u8, rest, "<\n")) rest[0 .. rest.len - 2] else return null;
    return .{ .name = header.name, .string = header.string, .value = value };
}

const Shown = struct { reasoning: []const u8, content: []const u8, calls_at: ?usize = null };

/// What a streamed reply may show of `text` so far: the reasoning and content no later text changes (an end that
/// could still begin </think> or the calls block held back).
pub fn shown(text: []const u8, thinking: bool) Shown {
    var at: usize = 0;
    var reasoning: []const u8 = "";
    if (thinking) {
        const r = readUntil(text, 0, &.{ think_end, calls_start });
        if (r.stop == null) {
            const held = @max(reply_text.partialTag(text, think_end), reply_text.partialTag(text, calls_start));
            return .{ .reasoning = text[0 .. text.len - held], .content = "" };
        }
        reasoning = r.content;
        if (r.stop.? == 1) return .{ .reasoning = reasoning, .content = "", .calls_at = r.next };
        at = r.next;
    }
    const rest = text[at..];
    // Stream.feed indexes the entire decoded reply, including any closed reasoning block.
    const c = readUntil(text, at, &.{calls_start});
    if (c.stop != null) return .{ .reasoning = reasoning, .content = c.content, .calls_at = c.next };
    return .{ .reasoning = reasoning, .content = rest[0 .. rest.len - reply_text.partialTag(rest, calls_start)] };
}

/// Offset into the append-only text after calls_start. Never retain slices of
/// the decoder buffer across rounds: it can move as a file argument grows.
pub const Stream = struct {
    const Prefix = struct { id: []const u8, name: []const u8, args: std.ArrayList(u8) = .empty };
    sent: std.ArrayList(Prefix) = .empty,
    pos: usize = 0,
    phase: enum { block, invoke, parameter, value, separator, done } = .block,
    string: bool = false,
    first: bool = true,

    fn begin(s: *Stream, a: Allocator, name: []const u8, out: *std.ArrayList(Value)) !void {
        const id = try ids.make(a, "call_", 24);
        const saved = try a.dupe(u8, name);
        try out.append(a, try deltas.header(a, s.sent.items.len, id, "function", saved));
        try s.sent.append(a, .{ .id = id, .name = saved });
        s.first = true;
    }

    fn more(s: *Stream, a: Allocator, bytes: []const u8, out: *std.ArrayList(Value)) !void {
        if (bytes.len == 0) return;
        const index = s.sent.items.len - 1;
        try s.sent.items[index].args.appendSlice(a, bytes);
        try out.append(a, try deltas.arguments(a, index, bytes));
    }

    pub fn feed(s: *Stream, a: Allocator, block_text: []const u8, single: bool, out: *std.ArrayList(Value)) Allocator.Error!void {
        while (s.pos < block_text.len) {
            const rest = block_text[s.pos..];
            switch (s.phase) {
                .block, .separator => {
                    const start = s.phase == .block;
                    if (start and single and s.sent.items.len != 0) return;
                    const r = if (start) readUntil(rest, 0, &.{ invoke_start, calls_end }) else readUntil(rest, 0, &.{ param_start, invoke_end });
                    if (r.stop == null) return;
                    if (!std.mem.eql(u8, r.content, ">\n")) {
                        s.phase = .done;
                        return;
                    }
                    s.pos += r.next;
                    if (start) {
                        if (r.stop.? == 1) s.phase = .done else s.phase = .invoke;
                    } else if (r.stop.? == 0) {
                        s.phase = .parameter;
                    } else {
                        try s.more(a, "}", out);
                        s.phase = .block;
                    }
                },
                .invoke => {
                    const n = readUntil(rest, 0, &.{ param_start, invoke_end });
                    if (n.stop == null) return;
                    const name = toolName(n.content) orelse {
                        s.phase = .done;
                        return;
                    };
                    try s.begin(a, name, out);
                    s.pos += n.next;
                    if (n.stop.? == 1) {
                        try s.more(a, "{}", out);
                        s.phase = .block;
                    } else s.phase = .parameter;
                },
                .parameter => {
                    const h = paramHeader(rest) orelse return;
                    const key = try json.quote(a, h.name, .{ .ascii = false });
                    try s.more(a, try std.mem.concat(a, u8, &.{ if (s.first) "{" else ", ", key, if (h.string) ": \"" else ": " }), out);
                    s.first = false;
                    s.string = h.string;
                    s.pos += rest.len - h.rest.len;
                    s.phase = .value;
                },
                .value => {
                    // The encoder also accepts a newline between '<' and the
                    // closing slash. Keep a split closer out of the JSON.
                    const r = readUntil(rest, 0, &.{ "<" ++ param_end, "<\n" ++ param_end });
                    const hold = if (r.stop != null) 0 else @max(reply_text.partialTag(rest, "<" ++ param_end), reply_text.partialTag(rest, "<\n" ++ param_end));
                    const part = r.content[0 .. r.content.len - hold];
                    if (s.string and part.len != 0) {
                        const q = try json.quote(a, part, .{ .ascii = false });
                        try s.more(a, q[1 .. q.len - 1], out);
                    } else try s.more(a, part, out);
                    s.pos += r.next - hold;
                    if (r.stop == null) return;
                    if (s.string) try s.more(a, "\"", out);
                    s.phase = .separator;
                },
                .done => return,
            }
        }
    }

    /// Only commit calls that agree with the official whole-reply parser.
    /// Stop filtering or a pending tokenizer suffix can leave a final tail.
    pub fn finish(s: *Stream, a: Allocator, calls: []const Call, out: *std.ArrayList(Value)) Allocator.Error!bool {
        if (s.sent.items.len > calls.len) return false;
        for (s.sent.items, 0..) |p, i| {
            if (!std.mem.eql(u8, p.name, calls[i].name) or !std.mem.startsWith(u8, calls[i].arguments, p.args.items)) return false;
        }
        for (calls, 0..) |call, i| {
            if (i == s.sent.items.len) try s.begin(a, call.name, out);
            const tail = call.arguments[s.sent.items[i].args.items.len..];
            if (tail.len > 0) try out.append(a, try deltas.arguments(a, i, tail));
        }
        return true;
    }
};

/// The calls as OpenAI tool calls, retaining ids already sent on the wire.
pub fn openai(a: Allocator, calls: []const Call, stream: *const Stream) Allocator.Error!?[]Value {
    if (calls.len == 0) return null;
    const out = try a.alloc(Value, calls.len);
    for (calls, out, 0..) |c, *slot, i| {
        const function = try json.newObject(a);
        try function.put(a, "name", .{ .string = c.name });
        try function.put(a, "arguments", .{ .string = c.arguments });
        const call = try json.newObject(a);
        try call.put(a, "id", .{ .string = if (i < stream.sent.items.len) stream.sent.items[i].id else try ids.make(a, "call_", 24) });
        try call.put(a, "type", .{ .string = "function" });
        try call.put(a, "function", .{ .object = function });
        slot.* = .{ .object = call };
    }
    return out;
}

// -- the encoder's own renderings (encoding.py render_message of an assistant message after a user one) ------------

const D = "\u{ff5c}DSML\u{ff5c}";
const weather = "Checking.\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"get_weather\">\n<" ++ D ++ " parameter name=\"location\" string=\"true\">Paris</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";

test "a reply with reasoning, content and a call reads as the encoder reads it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parse(a, "Let me check the weather.</think>" ++ weather, true);
    try std.testing.expectEqualStrings("Let me check the weather.", p.reasoning);
    try std.testing.expectEqualStrings("Checking.", p.content);
    try std.testing.expectEqual(@as(usize, 1), p.calls.len);
    try std.testing.expectEqualStrings("get_weather", p.calls[0].name);
    try std.testing.expectEqualStrings("{\"location\": \"Paris\"}", p.calls[0].arguments);
    // chat mode: no reasoning, the same content and call
    const c = try parse(a, weather, false);
    try std.testing.expectEqualStrings("", c.reasoning);
    try std.testing.expectEqualStrings("Checking.", c.content);
    try std.testing.expectEqualStrings("{\"location\": \"Paris\"}", c.calls[0].arguments);
}

test "nothing trimmed, every value kind, empty arguments, namespaced names, DSML-like values" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parse(a, "\nlead </think>\n  answer\n\n", true);
    try std.testing.expectEqualStrings("\nlead ", p.reasoning);
    try std.testing.expectEqualStrings("\n  answer\n\n", p.content);
    // two calls: every JSON kind written raw (string="false"), a string with quotes and newlines escaped as
    // json.dumps(ensure_ascii=False) escapes it; then an empty invoke (the encoder's "\n\n" body) of a namespaced tool
    const two = "\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"search\">\n<" ++ D ++ " parameter name=\"query\" string=\"true\">say \"hi\"\n\u{e9} </" ++ D ++ " invoke></" ++ D ++ " parameter>\n<" ++
        D ++ " parameter name=\"n\" string=\"false\">1e22</" ++ D ++ " parameter>\n<" ++ D ++ " parameter name=\"tags\" string=\"false\">[\"a\", null]</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n<" ++
        D ++ " invoke name=\"ns1::lookup\">\n\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";
    const q = try parse(a, two, false);
    try std.testing.expectEqualStrings("", q.content);
    try std.testing.expectEqual(@as(usize, 2), q.calls.len);
    try std.testing.expectEqualStrings("{\"query\": \"say \\\"hi\\\"\\n\u{e9} </" ++ D ++ " invoke>\", \"n\": 1e22, \"tags\": [\"a\", null]}", q.calls[0].arguments);
    try std.testing.expectEqualStrings("ns1::lookup", q.calls[1].name);
    try std.testing.expectEqualStrings("{}", q.calls[1].arguments);
}

test "what the encoder rejects stays text; a reply still thinking is all reasoning" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // a block cut off by the length: the content from the separator on, no call
    const cut = weather[0 .. weather.len - 20];
    const p = try parse(a, cut, false);
    try std.testing.expectEqualStrings(cut, p.content);
    try std.testing.expectEqual(@as(usize, 0), p.calls.len);
    // text after the block
    const after = try parse(a, weather ++ " more", false);
    try std.testing.expectEqualStrings(weather ++ " more", after.content);
    // a duplicate parameter
    const dup = "\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"f\">\n<" ++ D ++ " parameter name=\"x\" string=\"true\">1</" ++ D ++ " parameter>\n<" ++ D ++ " parameter name=\"x\" string=\"true\">2</" ++ D ++ " parameter>\n</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";
    try std.testing.expectEqual(@as(usize, 0), (try parse(a, dup, false)).calls.len);
    const thinking = try parse(a, "still going", true);
    try std.testing.expectEqualStrings("still going", thinking.reasoning);
    try std.testing.expectEqualStrings("", thinking.content);
}

test "a streamed reply shows a prefix of the final reading at every cut" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const full = "think\n\n</think>Checking.\n\n" ++ weather[11..];
    const end = try parse(a, full, true);
    var cut: usize = 0;
    while (cut <= full.len) : (cut += 1) {
        const s = shown(full[0..cut], true);
        try std.testing.expect(std.mem.startsWith(u8, end.reasoning, s.reasoning));
        try std.testing.expect(std.mem.startsWith(u8, end.content, s.content));
        if (s.calls_at) |pos| try std.testing.expectEqualStrings(calls_start, full[pos - calls_start.len .. pos]);
    }
    // the separator is held back while it could begin the calls block, and shown when it does not
    try std.testing.expectEqualStrings("answer", shown("answer\n\n<", false).content);
    try std.testing.expectEqualStrings("answer\n\nmore", shown("answer\n\nmore", false).content);
    try std.testing.expectEqualStrings("almost", shown("almost</th", true).reasoning);
}

test "DSML argument fragments at every character boundary match the whole reply" {
    const body = "plan" ++ calls_start ++ ">\n" ++ invoke_start ++ " name=\"write_file\">\n" ++
        param_start ++ " name=\"text\" string=\"true\">a\t\"b\"\n\\\u{1f642}</" ++ D ++ " invoke><" ++ param_end ++ ">\n" ++
        param_start ++ " name=\"opts\" string=\"false\">[1e22, {\"n\": null}]<" ++ param_end ++ ">\n" ++
        param_start ++ " name=\"empty\" string=\"true\"><" ++ param_end ++ ">\n" ++ invoke_end ++ ">\n" ++
        invoke_start ++ " name=\"ns::second\">\n\n" ++ invoke_end ++ ">\n" ++ calls_end;
    for ([_]bool{ false, true }) |single| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const parsed = try parse(a, body, true);
        try std.testing.expectEqual(@as(usize, 2), parsed.calls.len);
        const calls = if (single) parsed.calls[0..1] else parsed.calls;
        var s: Stream = .{};
        var out: std.ArrayList(Value) = .empty;
        const at = shown(body, true).calls_at.?;
        var i = at;
        while (i < body.len) {
            i += try std.unicode.utf8ByteSequenceLength(body[i]);
            try s.feed(a, body[at..i], single, &out);
            if (std.mem.endsWith(u8, body[0..i], "a\t\"b\"")) {
                try std.testing.expectEqualStrings("{\"text\": \"a\\t\\\"b\\\"", s.sent.items[0].args.items);
                try std.testing.expect(out.items.len > 3);
            }
        }
        try std.testing.expect(try s.finish(a, calls, &out));
        const final = (try openai(a, calls, &s)).?;
        var seen: usize = 0;
        var args = [_]std.ArrayList(u8){ .empty, .empty };
        for (out.items) |d| {
            const call = d.get("tool_calls").?.array[0];
            const index: usize = @intCast(call.get("index").?.int64().?);
            const function = call.get("function").?;
            if (call.strField("id")) |id| {
                try std.testing.expectEqual(seen, index);
                try std.testing.expectEqualStrings(final[index].strField("id").?, id);
                try std.testing.expectEqualStrings(calls[index].name, function.strField("name").?);
                seen += 1;
            }
            try std.testing.expectEqual(seen, index + 1);
            const piece = function.strField("arguments").?;
            try std.testing.expect(std.unicode.utf8ValidateSlice(piece));
            try args[index].appendSlice(a, piece);
        }
        try std.testing.expectEqual(calls.len, seen);
        for (calls, 0..) |call, j| try std.testing.expectEqualStrings(call.arguments, args[j].items);
    }
}

test "DSML finalization sends only missing bytes and rejects an invalidated prefix" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out: std.ArrayList(Value) = .empty;
    var s: Stream = .{};
    const at = shown(weather, false).calls_at.?;
    const cut = std.mem.indexOf(u8, weather, "Paris").? + 2;
    try s.feed(a, weather[at..cut], false, &out);
    const n = out.items.len;
    try std.testing.expect(n > 1);
    const bad = try parse(a, weather ++ " trailing", false);
    try std.testing.expect(!try s.finish(a, bad.calls, &out));
    try std.testing.expectEqual(n, out.items.len);
    const good = try parse(a, weather, false);
    try std.testing.expect(try s.finish(a, good.calls, &out));
    try std.testing.expectEqual(n + 1, out.items.len);
    try std.testing.expectEqualStrings("ris\"}", out.items[n].get("tool_calls").?.array[0].get("function").?.strField("arguments").?);
}
