//! GPU-free TP2 exchange benchmark. Use the same arguments on both hosts except rank.
const std = @import("std");
const wire = @import("tcp_wire.zig");
const link = @import("link.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 6 or args.len > 7) {
        std.debug.print("wire-bench RANK PORT BYTES|suite REPS HEAD_IP [HEAD_IP2]\n", .{});
        return error.Usage;
    }
    const rank = try std.fmt.parseInt(u16, args[1], 10);
    const port = try std.fmt.parseInt(u16, args[2], 10);
    const suite = std.mem.eql(u8, args[3], "suite");
    const bytes = if (suite) 4 << 20 else try std.fmt.parseInt(usize, args[3], 10);
    const reps = try std.fmt.parseInt(usize, args[4], 10);
    if (rank > 1 or port > 65534 or reps == 0 or reps > 1000000 or bytes == 0 or bytes > 128 << 20) return error.Usage;
    var ips: [2][4]u8 = undefined;
    for (args[5..], 0..) |arg, i| ips[i] = try link.parseIp(arg);
    const quantum = if (std.c.getenv("TF_COLL_SEND_KIB")) |v| try std.fmt.parseInt(u16, std.mem.span(v), 10) else 0;
    const links = args.len - 5;
    const opt: wire.Options = .{
        .stripe_min = 1,
        .connect_ns = 5 * std.time.ns_per_s,
        .send_quantum = @as(usize, quantum) * 1024,
    };
    const devices = std.c.getenv("TF_BENCH_TBSTREAM");
    var indices: [wire.max_links]u16 = undefined;
    if (devices) |value| {
        var it = std.mem.splitScalar(u8, std.mem.span(value), ',');
        for (indices[0..links]) |*id| id.* = try std.fmt.parseInt(u16, it.next() orelse return error.Usage, 10);
        if (it.next() != null) return error.Usage;
    }
    // Keep TCP for rendezvous, including confirmation that both sides have
    // drained their last USB4 frames before either one closes a device.
    var control = try wire.Wire.open(rank, ips[0..links], port, @splat(11), opt);
    defer control.close(std.time.ns_per_s);
    var stream: ?wire.Wire = if (devices != null) try wire.Wire.openStreams(rank, indices[0..links], @splat(12), opt) else null;
    defer if (stream) |*w| w.close(std.time.ns_per_s);
    const data = if (stream) |*w| w else &control;
    const sizes = [_]usize{ 64, 20480, 122880, 1048576, 4194304 };
    for (if (suite) @as([]const usize, &sizes) else &[_]usize{bytes}) |size| {
        measure(a, data, &control, size, reps, suite) catch |err| {
            std.log.err("rank={d} transport={s} links={d} bytes={d} seq={d} error={t} {s}", .{
                rank, if (data.stream) "usb4stream" else "tcp", links, size, data.seq, err, std.mem.sliceTo(&data.why, 0),
            });
            return err;
        };
    }
}

fn checkPayload(w: *const wire.Wire, in: []const u8, want: []const u8) !void {
    if (std.mem.eql(u8, in, want)) return;
    const offset = std.mem.indexOfDiff(u8, in, want).?;
    const chunk = (in.len + w.links - 1) / w.links;
    std.log.err("rank={d} link={d} first_bad_byte={d} expected={x} got={x}", .{
        w.rank, offset / chunk, offset, want[offset], in[offset],
    });
    return error.BadPayload;
}

fn measure(a: std.mem.Allocator, w: *wire.Wire, control: *wire.Wire, bytes: usize, reps: usize, verify: bool) !void {
    const rank = w.rank;
    const out = try a.alloc(u8, bytes);
    const in = try a.alloc(u8, bytes);
    const want = try a.alloc(u8, bytes);
    const times = try a.alloc(u64, reps);
    // Non-periodic payload: detect reordered pages as well as a bad byte.
    var pattern: u64 = 123456789;
    for (out, want) |*b, *expected| {
        pattern ^= pattern << 13;
        pattern ^= pattern >> 7;
        pattern ^= pattern << 17;
        const v: u8 = @truncate(pattern);
        b.* = v ^ @as(u8, @intCast(rank));
        expected.* = b.* ^ 1;
    }
    @memset(in, 0);
    try control.exchange(if (w.stream) 0xf0 else 0xf1, &.{}, &.{});
    for (0..20) |_| {
        try w.exchange(0, out, in);
        try checkPayload(w, in, want);
    }
    const start = wire.monotonicNs();
    for (times, 0..) |*ns, i| {
        if (verify) {
            const j = i % bytes;
            out[j] ^= 0x80;
            want[j] ^= 0x80;
        }
        const tick = wire.monotonicNs();
        try w.exchange(@intCast(i + 1), out, in);
        ns.* = wire.monotonicNs() - tick;
        if (verify) try checkPayload(w, in, want);
    }
    const elapsed: f64 = @floatFromInt(wire.monotonicNs() - start);
    try checkPayload(w, in, want);
    try control.exchange(0xf2, &.{}, &.{});
    std.mem.sort(u64, times, {}, std.sort.asc(u64));
    const bits: f64 = @floatFromInt(bytes * reps * 8);
    std.debug.print("rank={d} transport={s} links={d} bytes={d} verified_each={} Gbps_per_direction={d:.3} median_us={d} p95_us={d} max_us={d}\n", .{
        rank, if (w.stream) "usb4stream" else "tcp", w.links, bytes, verify, bits / elapsed, times[reps / 2] / 1000, times[reps * 95 / 100] / 1000, times[reps - 1] / 1000,
    });
}
