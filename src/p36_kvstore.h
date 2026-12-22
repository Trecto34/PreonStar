#ifndef P36_KVSTORE_H
#define P36_KVSTORE_H

#include "p36.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define P36_KVSTORE_FIXED_HEADER 48u
#define P36_KVSTORE_DEFAULT_MB 4096
#define P36_KVSTORE_HIT_HALF_LIFE_SECONDS (6ull * 60ull * 60ull)

/* KV file envelope versions.  Version 1 is the original text-only layout:
 * [48-byte fixed header][u32 text_bytes][text][payload][trailers...].
 * Version 2 adds an optional vision binding block between the fixed header
 * and text_bytes (see p36_kvstore_vision_meta).  Readers accept both; writers
 * emit the current version.  Rewrites of existing files (touch, trailer
 * rewrite, agent strip) preserve the file's original version. */
#define P36_KVSTORE_VERSION_LEGACY 1u
#define P36_KVSTORE_VERSION        2u

#define P36_KVSTORE_EXT_TOOL_MAP          (1u << 0)
#define P36_KVSTORE_EXT_RESPONSES_VISIBLE (1u << 1)
#define P36_KVSTORE_EXT_THINKING_VISIBLE  (1u << 2)
#define P36_KVSTORE_EXT_SESSION_TITLE     (1u << 3)
/* Set on version >= 2 files that carry a vision binding block: the checkpoint
 * is only valid for the exact images, multimodal (M-RoPE) positions and mmproj
 * projector it was saved with.  Loading it against anything else must fail
 * fast instead of silently restoring garbage. */
#define P36_KVSTORE_EXT_VISION           (1u << 4)

/* Vision binding block (feature-gap #16).  Serialized right after the 48-byte
 * fixed header, before the u32 text_bytes field, on version >= 2 files whose
 * ext_flags carry P36_KVSTORE_EXT_VISION:
 *
 *   u32  magic  ('K','V','V','1' little-endian)
 *   u32  block version (P36_KVSTORE_VISION_BLOCK_VERSION)
 *   32   mmproj identity: raw SHA-256 over the vision sidecar file
 *   i32  rope_delta: the M-RoPE position offset the images introduced
 *   u32  image_count (1..P36_KVSTORE_VISION_MAX_IMAGES)
 *   per image, 48 bytes:
 *     32   image hash: raw SHA-256 fingerprint of the decoded image
 *          (p36_vision_embedding.fingerprint)
 *     u32  token_start, u32 token_count, u32 grid_width, u32 grid_height
 *
 * All integers little-endian.  The block binds the checkpoint to the exact
 * image bytes, the multimodal position metadata and the projector that
 * produced the image embeddings. */
#define P36_KVSTORE_VISION_BLOCK_VERSION 1u
#define P36_KVSTORE_VISION_MAX_IMAGES    64u

typedef struct {
    uint8_t fingerprint[32]; /* SHA-256 over the decoded image dimensions+RGB */
    uint32_t token_start;
    uint32_t token_count;
    uint32_t grid_width;
    uint32_t grid_height;
} p36_kvstore_vision_image;

typedef struct {
    uint8_t mmproj_sha[32]; /* SHA-256 over the mmproj sidecar file */
    int32_t rope_delta;
    uint32_t image_count;
    p36_kvstore_vision_image image[P36_KVSTORE_VISION_MAX_IMAGES];
} p36_kvstore_vision_meta;

typedef enum {
    P36_KVSTORE_REASON_UNKNOWN   = 0,
    P36_KVSTORE_REASON_COLD      = 1,
    P36_KVSTORE_REASON_CONTINUED = 2,
    P36_KVSTORE_REASON_EVICT     = 3,
    P36_KVSTORE_REASON_SHUTDOWN  = 4,
    P36_KVSTORE_REASON_AGENT_SYSTEM  = 5,
    P36_KVSTORE_REASON_AGENT_SESSION = 6,
} p36_kvstore_reason;

typedef enum {
    P36_KVSTORE_LOG_DEFAULT,
    P36_KVSTORE_LOG_KVCACHE,
    P36_KVSTORE_LOG_WARNING,
} p36_kvstore_log_type;

typedef struct {
    /* The file name is the rendered byte prefix, not the token sequence. The
     * payload still carries the exact tokens and graph state; the hash only
     * answers "does this checkpoint represent the bytes at the front of the
     * incoming prompt?" */
    char sha[41];
    char *path;
    uint8_t quant_bits;
    /* Stored in header byte 7.  Flash is 0 for backward compatibility with
     * older cache files where this reserved byte was always written as zero. */
    uint8_t model_id;
    uint8_t reason;
    uint32_t tokens;
    uint32_t hits;
    uint32_t ctx_size;
    uint8_t ext_flags;
    uint64_t created_at;
    uint64_t last_used;
    uint64_t payload_bytes;
    uint64_t text_bytes;
    uint64_t file_size;
    /* Envelope version read from header byte 3 (1 = legacy text-only, 2 =
     * current).  Rewrites must preserve it. */
    uint8_t version;
    /* Vision binding (version >= 2 with P36_KVSTORE_EXT_VISION). */
    bool has_vision;
    uint64_t vision_bytes; /* serialized size of the binding block */
    p36_kvstore_vision_meta vision;
} p36_kvstore_entry;

typedef struct {
    int min_tokens;
    int cold_max_tokens;
    int continued_interval_tokens;
    int boundary_trim_tokens;
    int boundary_align_tokens;
} p36_kvstore_options;

typedef struct {
    bool enabled;
    char *dir;
    uint64_t budget_bytes;
    bool reject_different_quant;
    p36_kvstore_options opt;
    int continued_last_store_tokens;
    p36_kvstore_entry *entry;
    int len;
    int cap;
    const char *log_name;
    void *log_ud;
    void (*log)(void *ud, p36_kvstore_log_type type, const char *msg);
} p36_kvstore;

typedef struct {
    const char *text;
    size_t text_len;
    uint8_t model_id;
    uint8_t quant_bits;
    uint32_t ctx_size;
    bool reject_different_quant;
} p36_kvstore_eviction_context;

typedef struct {
    void *ud;
    uint8_t ext_flag;
    bool (*serialized_size)(void *ud, const char *text, uint64_t *bytes_out);
    bool (*write)(void *ud, FILE *fp, const char *text, uint64_t *written_bytes);
    int (*load)(void *ud, FILE *fp, const void *wanted);
    const void *load_wanted;
} p36_kvstore_trailer_hooks;

typedef struct {
    int tokens;
    uint32_t text_bytes;
    uint8_t quant_bits;
    uint8_t ext_flags;
    double load_ms;
    char *path;
} p36_kvstore_load_result;

p36_kvstore_options p36_kvstore_default_options(void);
uint8_t p36_kvstore_reason_code(const char *reason);
const char *p36_kvstore_key_kind(uint8_t ext_flags);
bool p36_kvstore_quant_bits_valid(int quant_bits);

bool p36_kvstore_open(p36_kvstore *kc, const char *dir, uint64_t budget_mb,
                      bool reject_different_quant, p36_kvstore_options opt,
                      const char *log_name,
                      void (*log)(void *ud, p36_kvstore_log_type type, const char *msg),
                      void *log_ud);
void p36_kvstore_close(p36_kvstore *kc);
void p36_kvstore_clear(p36_kvstore *kc);
void p36_kvstore_entry_free(p36_kvstore_entry *e);

char *p36_kvstore_render_tokens_text(p36_engine *engine,
                                     const p36_tokens *tokens,
                                     size_t *out_len);
bool p36_kvstore_byte_prefix_match(const char *text, size_t text_len,
                                   const char *prefix, size_t prefix_len);
void p36_kvstore_tokens_copy_prefix(p36_tokens *dst, const p36_tokens *src, int n);
void p36_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
        p36_engine *engine,
        const p36_tokens *exact_prefix,
        const char *suffix_text,
        p36_tokens *out);

int p36_kvstore_store_len(const p36_kvstore *kc, int tokens);
int p36_kvstore_chat_anchor_pos(const p36_kvstore *kc,
                                const p36_tokens *prompt,
                                int user_token_id,
                                int assistant_token_id);
int p36_kvstore_continued_store_target(const p36_kvstore *kc, int live_tokens);
void p36_kvstore_note_store(p36_kvstore *kc, int tokens);
int p36_kvstore_suppress_continued_store(p36_kvstore *kc, int tokens);
void p36_kvstore_restore_suppressed_continued(p36_kvstore *kc,
                                              int old_tokens,
                                              int suppressed_tokens);

bool p36_kvstore_file_size_fits(const p36_kvstore *kc,
                                uint64_t text_bytes,
                                uint64_t payload_bytes,
                                uint64_t trailer_bytes,
                                uint64_t *file_bytes_out,
                                uint64_t *required_bytes_out);
double p36_kvstore_entry_eviction_score(const p36_kvstore_entry *e,
                                        const p36_tokens *live,
                                        uint64_t now,
                                        const p36_kvstore_eviction_context *incoming);
void p36_kvstore_evict(p36_kvstore *kc, const p36_tokens *live,
                       uint64_t extra_bytes,
                       const p36_kvstore_eviction_context *incoming);
int p36_kvstore_find_text_prefix(p36_kvstore *kc, const char *prompt_text,
                                 int model_id, int quant_bits, int ctx_size);

bool p36_kvstore_store_live_prefix_text(p36_kvstore *kc,
                                        p36_engine *engine,
                                        p36_session *session,
                                        const p36_tokens *tokens,
                                        int store_len,
                                        const char *reason,
                                        const char *cache_text_override,
                                        uint8_t cache_text_ext,
                                        const char *cache_text_key,
                                        const p36_kvstore_trailer_hooks *hooks,
                                        char *err,
                                        size_t err_len);
bool p36_kvstore_store_live_prefix(p36_kvstore *kc,
                                   p36_engine *engine,
                                   p36_session *session,
                                   const p36_tokens *tokens,
                                   int store_len,
                                   const char *reason,
                                   const p36_kvstore_trailer_hooks *hooks,
                                   char *err,
                                   size_t err_len);
bool p36_kvstore_maybe_store_continued(p36_kvstore *kc,
                                       p36_engine *engine,
                                       p36_session *session,
                                       const p36_kvstore_trailer_hooks *hooks,
                                       char *err,
                                       size_t err_len);
int p36_kvstore_try_load_text(p36_kvstore *kc,
                              p36_engine *engine,
                              p36_session *session,
                              const char *prompt_text,
                              p36_tokens *effective_prompt,
                              p36_kvstore_load_result *result,
                              const p36_kvstore_trailer_hooks *hooks,
                              bool responses_protocol);
void p36_kvstore_load_result_free(p36_kvstore_load_result *result);

bool p36_kvstore_read_header(FILE *fp, p36_kvstore_entry *e,
                             uint32_t *text_bytes);
bool p36_kvstore_read_entry_file(const char *path, const char sha[41],
                                 p36_kvstore_entry *out);
void p36_kvstore_fill_header(uint8_t h[P36_KVSTORE_FIXED_HEADER],
                             uint8_t model_id, uint8_t quant_bits,
                             uint8_t reason, uint8_t ext_flags,
                             uint32_t tokens, uint32_t hits, uint32_t ctx_size,
                             uint64_t created_at, uint64_t last_used,
                             uint64_t payload_bytes);
/* Same as p36_kvstore_fill_header but with an explicit envelope version, for
 * rewrites that must preserve the version of an existing file. */
void p36_kvstore_fill_header_version(uint8_t h[P36_KVSTORE_FIXED_HEADER],
                                     uint8_t version,
                                     uint8_t model_id, uint8_t quant_bits,
                                     uint8_t reason, uint8_t ext_flags,
                                     uint32_t tokens, uint32_t hits, uint32_t ctx_size,
                                     uint64_t created_at, uint64_t last_used,
                                     uint64_t payload_bytes);

/* Vision binding block helpers (engine-free; see the format comment above).
 * write/read serialize at the current file position; verify compares a saved
 * binding against the live one and fails with a clear error on any mismatch
 * (mmproj identity, image count, image hash, position metadata, rope delta). */
uint64_t p36_kvstore_vision_block_bytes(const p36_kvstore_vision_meta *m);
bool p36_kvstore_vision_write_block(FILE *fp, const p36_kvstore_vision_meta *m,
                                    char *err, size_t errlen);
bool p36_kvstore_vision_read_block(FILE *fp, p36_kvstore_vision_meta *m,
                                   char *err, size_t errlen);
bool p36_kvstore_vision_verify(const p36_kvstore_vision_meta *saved,
                               const p36_kvstore_vision_meta *live,
                               char *err, size_t errlen);
bool p36_kvstore_touch_file(const char *path, uint32_t hits);
bool p36_kvstore_sha_hex_name(const char *name, char sha[41]);
void p36_kvstore_sha1_bytes_hex(const void *ptr, size_t len, char out[41]);
char *p36_kvstore_path_join(const char *dir, const char *name);
char *p36_kvstore_path_for_sha(p36_kvstore *kc, const char sha[41]);
void p36_kvstore_le_put32(uint8_t *p, uint32_t v);
uint32_t p36_kvstore_le_get32(const uint8_t *p);

#endif
