// Packed uint32 array: pairs of X/Y mask offsets, XZ masks, YZ masks, target masks.
// Each thread replaces one target word in place. Projection masks remain read-only.
static_assert(sizeof(unsigned) == 4, "requires 32-bit unsigned");
ENTRY void vpo_ghost(unsigned* data, unsigned first_target, unsigned words, unsigned count) {
    const unsigned i = INDEX;
    if (i >= count) return;
    const unsigned row = i / words;
    const unsigned w = i % words;
    const unsigned xz = data[data[2 * row] + w];
    const unsigned yz = data[data[2 * row + 1] + w];
    data[first_target + i] = xz & yz & ~data[first_target + i];
}
