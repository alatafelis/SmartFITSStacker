// A frame as it is in its FITS file (16 bit, big-endian) -> the f32 values the other kernels read.
// The values come from a table made by the CPU (`fits::table16`), so they are the same to the bit as
// those of a frame decoded there.

@group(0) @binding(0) var<storage, read> Q: array<u32>;
@group(0) @binding(1) var<storage, read> SRC: array<u32>;
@group(0) @binding(2) var<storage, read> TAB: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

// Q: columns, rows, first value written, first 16-bit value read; patches, first word of the list
@compute @workgroup_size(16, 16)
fn unpack(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= Q[0] || id.y >= Q[1]) { return; }
    let k = id.y * Q[0] + id.x;
    let s = Q[3] + k;
    let w = SRC[s >> 1u] >> ((s & 1u) * 16u);
    OUT[Q[2] + k] = TAB[((w & 255u) << 8u) | ((w >> 8u) & 255u)];
}

// hot pixels: (index, bits of the value)
@compute @workgroup_size(64)
fn patch_px(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= Q[4]) { return; }
    let a = Q[5] + 2u * id.x;
    OUT[SRC[a]] = bitcast<f32>(SRC[a + 1u]);
}
