/* Persistent Vulkan pipeline cache file validation (PS-13): magic, checksum, and the
 * VkPipelineCacheHeaderVersionOne fields.  Pure C, no GPU, no Vulkan header. */
#include <stdio.h>
#include <string.h>
#include "../src/vulkan/p36_vk_pipeline_cache.h"

static int fails, total;
#define CHECK(c, msg) do { total++; if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

#define VENDOR 0x1002u
#define DEVICE 0x13feu
static const unsigned char UUID[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };

/* Builds a file image: magic | fnv(blob) | blob, where blob = VkPipelineCacheHeaderVersionOne + payload. */
static size_t make_file(unsigned char *file, uint32_t hdr_size, uint32_t hdr_ver, uint32_t vendor, uint32_t device,
                        const unsigned char *uuid, size_t payload) {
    unsigned char *blob = file + P36_VK_PC_FILE_HDR;
    uint32_t w[4] = { hdr_size, hdr_ver, vendor, device };
    memcpy(blob, w, sizeof(w));
    memcpy(blob + 16, uuid, 16);
    for (size_t i = 0; i < payload; i++) blob[P36_VK_PC_BLOB_HDR + i] = (unsigned char)(i * 7u + 3u);
    size_t blob_n = P36_VK_PC_BLOB_HDR + payload;
    uint64_t sum = p36_vk_pc_fnv1a(blob, blob_n);
    memcpy(file, P36_VK_PC_MAGIC, 8);
    memcpy(file + 8, &sum, sizeof(sum));
    return P36_VK_PC_FILE_HDR + blob_n;
}

static bool ok(const unsigned char *file, size_t n, size_t *blob_len) {
    return p36_vk_pc_file_ok(file, n, VENDOR, DEVICE, UUID, blob_len);
}

int main(void) {
    unsigned char file[256];
    size_t n, blob_len = 0;

    n = make_file(file, 32, 1, VENDOR, DEVICE, UUID, 100);
    CHECK(ok(file, n, &blob_len), "matching file is accepted");
    CHECK(blob_len == 132, "blob length excludes the file header");

    n = make_file(file, 32, 1, VENDOR, DEVICE, UUID, 0);
    CHECK(ok(file, n, &blob_len) && blob_len == 32, "header-only blob is accepted");

    n = make_file(file, 32, 1, 0x10deu, DEVICE, UUID, 100);
    CHECK(!ok(file, n, &blob_len), "foreign vendorID is rejected");

    n = make_file(file, 32, 1, VENDOR, 0x1234u, UUID, 100);
    CHECK(!ok(file, n, &blob_len), "foreign deviceID is rejected");

    {
        unsigned char other[16];
        memcpy(other, UUID, 16);
        other[15] ^= 0x80;
        n = make_file(file, 32, 1, VENDOR, DEVICE, other, 100);
        CHECK(!ok(file, n, &blob_len), "different pipelineCacheUUID (other driver build) is rejected");
    }

    n = make_file(file, 32, 2, VENDOR, DEVICE, UUID, 100);
    CHECK(!ok(file, n, &blob_len), "unknown headerVersion is rejected");

    n = make_file(file, 33, 1, VENDOR, DEVICE, UUID, 100);
    CHECK(!ok(file, n, &blob_len), "wrong headerSize is rejected");

    n = make_file(file, 32, 1, VENDOR, DEVICE, UUID, 100);
    CHECK(!ok(file, P36_VK_PC_FILE_HDR, &blob_len), "empty blob (file header only) is rejected");
    CHECK(!ok(file, P36_VK_PC_FILE_HDR - 1, &blob_len), "file shorter than its header is rejected");
    CHECK(!ok(file, n - 1, &blob_len), "truncated file is rejected");
    CHECK(!ok(file, P36_VK_PC_FILE_HDR + 31, &blob_len), "blob shorter than the header is rejected");

    n = make_file(file, 32, 1, VENDOR, DEVICE, UUID, 100);
    file[n - 1] ^= 0x01;
    CHECK(!ok(file, n, &blob_len), "flipped payload bit fails the checksum");

    n = make_file(file, 32, 1, VENDOR, DEVICE, UUID, 100);
    file[0] = 'X';
    CHECK(!ok(file, n, &blob_len), "wrong magic is rejected");

    n = make_file(file, 32, 1, VENDOR, DEVICE, UUID, 100);
    file[P36_VK_PC_FILE_HDR + 4] ^= 0x01;  /* headerVersion byte: checksum must catch it too */
    CHECK(!ok(file, n, &blob_len), "flipped header byte fails the checksum");

    fprintf(stderr, "test_vk_pipeline_cache: %d/%d passed\n", total - fails, total);
    return fails ? 1 : 0;
}
