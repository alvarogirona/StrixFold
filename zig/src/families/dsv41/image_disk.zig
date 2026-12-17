//! Direct-mapped image embeddings. One encoder writer per private local directory.
const std = @import("std");
const c = std.c;
const Hash = std.crypto.hash.Blake3;
const Digest = [32]u8;

pub const ImageDisk = struct {
    dir: []const u8,
    identity: Digest,
    const max_bytes = 10 * 1024 * 1024;

    fn key(d: ImageDisk, digest: Digest, tokens: u32) Digest {
        var h = Hash.init(.{});
        h.update("dsv41-image-bf16-v1");
        h.update(&d.identity);
        h.update(&digest);
        h.update(std.mem.asBytes(&tokens));
        var result: Digest = undefined;
        h.final(&result);
        return result;
    }

    fn path(d: ImageDisk, buf: []u8, k: Digest, tmp: bool) ![:0]const u8 {
        // 128 replaceable slots; collisions only cost a miss.
        return std.fmt.bufPrintSentinel(buf, "{s}/image-{d}{s}", .{ d.dir, k[0] % 128, if (tmp) ".tmp" else ".bf16" }, 0);
    }

    pub fn load(d: ImageDisk, digest: Digest, tokens: u32, rows: []u8) bool {
        if (rows.len == 0 or rows.len > max_bytes) return false;
        const k = d.key(digest, tokens);
        var buf: [4096]u8 = undefined;
        const fd = c.open(d.path(&buf, k, false) catch return false, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true }, @as(c.mode_t, 0));
        if (fd < 0) return false;
        defer _ = c.close(fd);
        var header: [64]u8 = undefined;
        if (c.read(fd, &header, 64) != 64 or !std.mem.eql(u8, header[0..32], &k)) return false;
        if (c.read(fd, rows.ptr, rows.len) != rows.len) return false;
        var sum: Digest = undefined;
        Hash.hash(rows, &sum, .{});
        return std.mem.eql(u8, header[32..], &sum);
    }

    pub fn save(d: ImageDisk, digest: Digest, tokens: u32, rows: []const u8) void {
        if (rows.len == 0 or rows.len > max_bytes) return;
        const k = d.key(digest, tokens);
        var buf: [4096]u8 = undefined;
        var tmp_buf: [4096]u8 = undefined;
        const path_final = d.path(&buf, k, false) catch return;
        const tmp = d.path(&tmp_buf, k, true) catch return;
        _ = c.unlink(tmp);
        const fd = c.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true }, @as(c.mode_t, 0o600));
        if (fd < 0) return;
        defer _ = c.close(fd);
        defer _ = c.unlink(tmp);
        var sum: Digest = undefined;
        Hash.hash(rows, &sum, .{});
        if (c.write(fd, &k, 32) != 32 or c.write(fd, &sum, 32) != 32) return;
        if (c.write(fd, rows.ptr, rows.len) != rows.len) return;
        _ = c.rename(tmp, path_final);
    }
};

test "image embeddings reopen, isolate tower versions and reject corrupt data" {
    var buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&buf, "/tmp/image-rows-{d}", .{c.getpid()}, 0);
    try std.testing.expectEqual(0, c.mkdir(dir, 0o700));
    defer _ = c.rmdir(dir);
    const d: ImageDisk = .{ .dir = dir, .identity = @splat(1) };
    const digest: Digest = @splat(2);
    var file: [256]u8 = undefined;
    const path = try d.path(&file, d.key(digest, 2), false);
    defer _ = c.unlink(path);
    var bytes: [4]u8 = undefined;
    try std.testing.expect(!d.load(digest, 2, &bytes));
    d.save(digest, 2, "abcd");
    var reopened = d;
    try std.testing.expect(reopened.load(digest, 2, &bytes));
    try std.testing.expectEqualStrings("abcd", &bytes);
    try std.testing.expect(!d.load(digest, 1, &bytes));
    reopened.identity = @splat(3);
    try std.testing.expect(!reopened.load(digest, 2, &bytes));
    const fd = c.open(path, .{ .ACCMODE = .WRONLY }, @as(c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    defer _ = c.close(fd);
    try std.testing.expectEqual(1, c.pwrite(fd, "z", 1, 64));
    try std.testing.expect(!d.load(digest, 2, &bytes));
}
