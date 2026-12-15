/* p36_vk_pipeline_cache.h - validation of the persistent VkPipelineCache file (PS-13).
 *
 * File image on disk: "P36PC001" (8 bytes) | FNV-1a 64 of the blob (8 bytes, native endian) | blob.
 * The blob is the driver's VkPipelineCache data.  Its first 32 bytes are the
 * VkPipelineCacheHeaderVersionOne: headerSize, headerVersion, vendorID, deviceID, pipelineCacheUUID[16].
 * The checksum catches truncation and corruption that the header cannot see.
 *
 * No Vulkan header is needed here, so the unit test (tests/test_vk_pipeline_cache.c) runs without a GPU.
 * Any false return means "start with an empty cache"; nothing here is fatal. */
#ifndef P36_VK_PIPELINE_CACHE_H
#define P36_VK_PIPELINE_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define P36_VK_PC_MAGIC "P36PC001"
#define P36_VK_PC_FILE_HDR 16u  /* magic + checksum */
#define P36_VK_PC_BLOB_HDR 32u  /* 16 + VK_UUID_SIZE */
#define P36_VK_PC_UUID_SIZE 16u

static inline uint64_t p36_vk_pc_fnv1a(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

/* True when blob[0..32) is a VkPipelineCacheHeaderVersionOne written by this device and driver build. */
static inline bool p36_vk_pc_blob_matches(const unsigned char *blob, size_t n, uint32_t vendor_id, uint32_t device_id,
                                          const unsigned char uuid[P36_VK_PC_UUID_SIZE]) {
    if (n < P36_VK_PC_BLOB_HDR) return false;
    uint32_t w[4];  /* headerSize, headerVersion, vendorID, deviceID: native endian, as the driver writes them */
    memcpy(w, blob, sizeof(w));
    return w[0] == P36_VK_PC_BLOB_HDR && w[1] == 1u /* VK_PIPELINE_CACHE_HEADER_VERSION_ONE */ &&
           w[2] == vendor_id && w[3] == device_id &&
           memcmp(blob + 16, uuid, P36_VK_PC_UUID_SIZE) == 0;
}

/* Validates a whole file image.  On success the blob is file[P36_VK_PC_FILE_HDR ..] and *blob_len is its size. */
static inline bool p36_vk_pc_file_ok(const unsigned char *file, size_t n, uint32_t vendor_id, uint32_t device_id,
                                     const unsigned char uuid[P36_VK_PC_UUID_SIZE], size_t *blob_len) {
    if (n <= P36_VK_PC_FILE_HDR || memcmp(file, P36_VK_PC_MAGIC, 8) != 0) return false;
    uint64_t sum;
    memcpy(&sum, file + 8, sizeof(sum));
    const unsigned char *blob = file + P36_VK_PC_FILE_HDR;
    const size_t bn = n - P36_VK_PC_FILE_HDR;
    if (p36_vk_pc_fnv1a(blob, bn) != sum || !p36_vk_pc_blob_matches(blob, bn, vendor_id, device_id, uuid)) return false;
    *blob_len = bn;
    return true;
}

#endif
