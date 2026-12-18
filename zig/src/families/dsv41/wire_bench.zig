//! GPU-free TP2 exchange benchmark. Use the same arguments on both hosts except rank.
const std = @import("std");
const wire = @import("tcp_wire.zig");
const link = @import("link.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 6 or args.len > 7) {
        std.debug.print("wire-bench RANK PORT BYTES REPS HEAD_IP [HEAD_IP2]\n", .{});
        return error.Usage;
    }
    const rank = try std.fmt.parseInt(u16, args[1], 10);
    const port = try std.fmt.parseInt(u16, args[2], 10);
    const bytes = try std.fmt.parseInt(usize, args[3], 10);
    const reps = try std.fmt.parseInt(usize, args[4], 10);
    if (rank > 1 or port > 65534 or reps == 0 or reps > 1000000 or bytes == 0 or bytes > 128 << 20) return error.Usage;
    var ips: [2][4]u8 = undefined;
    for (args[5..], 0..) |arg, i| ips[i] = try link.parseIp(arg);
    const quantum = if (std.c.getenv("TF_COLL_SEND_KIB")) |v| try std.fmt.parseInt(u16, std.mem.span(v), 10) else 0;
    var w = try wire.Wire.open(rank, ips[0 .. args.len - 5], port, @splat(11), .{
        .stripe_min = 1, .connect_ns = 5 * std.time.ns_per_s, .send_quantum = @as(usize, quantum) * 1024,
    });
    defer w.close(std.time.ns_per_s);
    const out = try a.alloc(u8, bytes);
    const in = try a.alloc(u8, bytes);
    const times = try a.alloc(u64, reps);
    for (out, 0..) |*b, i| b.* = @truncate(i + rank);
    @memset(in, 0);
    for (0..20) |_| try w.exchange(0, out, in);
    const start = wire.monotonicNs();
    for (times, 0..) |*ns, i| {
        const tick = wire.monotonicNs();
        try w.exchange(@intCast(i + 1), out, in);
        ns.* = wire.monotonicNs() - tick;
    }
    const elapsed: f64 = @floatFromInt(wire.monotonicNs() - start);
    for (in, 0..) |b, i| if (b != @as(u8, @truncate(i + (1 - rank)))) return error.BadPayload;
    std.mem.sort(u64, times, {}, std.sort.asc(u64));
    const bits: f64 = @floatFromInt(bytes * reps * 8);
    std.debug.print("rank={d} Gbps_per_direction={d:.3} median_us={d} p95_us={d} max_us={d}\n", .{
        rank, bits / elapsed, times[reps / 2] / 1000, times[reps * 95 / 100] / 1000, times[reps - 1] / 1000,
    });
}
