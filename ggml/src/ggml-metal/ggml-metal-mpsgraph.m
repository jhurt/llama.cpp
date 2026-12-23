// MPSGraph implementation of GGML_OP_FLASH_ATTN_EXT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ggml-metal-mpsgraph.h"
#include "ggml-metal-device.h"
#include "ggml-metal-ops.h"
#include "ggml-impl.h"

#include <os/lock.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

struct ggml_metal_mpsgraph_key {
    const void * device;
    int64_t      d;
    int64_t      n_q;
    int64_t      n_k;
    int64_t      h;
    int64_t      h_kv;
    int64_t      b;
    int64_t      mask_ne[4];
    uint32_t     scale_bits;
    uint32_t     dtype;
    uint8_t      has_mask;
};

static inline uint64_t ggml_metal_mpsgraph_key_hash(const struct ggml_metal_mpsgraph_key * key) {
    const uint8_t * bytes = (const uint8_t *) key;
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(*key); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

@interface GGMLMPSGraphExec : NSObject {
@public
    struct ggml_metal_mpsgraph_key key;
    uint64_t hash;
    uint8_t  feed_order[4];
    uint8_t  feed_count;
}

@property (nonatomic, strong) MPSGraphExecutable   * exec;
@property (nonatomic, strong) NSArray<NSNumber *>  * shape_q;
@property (nonatomic, strong) NSArray<NSNumber *>  * shape_kv;
@property (nonatomic, strong) NSArray<NSNumber *>  * shape_o;
@property (nonatomic, strong) NSArray<NSNumber *>  * shape_m;
@property (nonatomic, strong) MPSNDArrayDescriptor * desc_q;
@property (nonatomic, strong) MPSNDArrayDescriptor * desc_kv;
@property (nonatomic, strong) MPSNDArrayDescriptor * desc_o;
@property (nonatomic, strong) MPSNDArrayDescriptor * desc_m;

@end

@implementation GGMLMPSGraphExec
@end

static os_unfair_lock g_cache_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableArray<GGMLMPSGraphExec *> * g_cache_entries = nil;
static int32_t * g_cache_slots = NULL;
static size_t    g_cache_cap   = 0;

static GGMLMPSGraphExec * ggml_metal_mpsgraph_cache_find_locked(const struct ggml_metal_mpsgraph_key * key, uint64_t hash) {
    if (g_cache_cap == 0) {
        return nil;
    }

    const size_t slot_mask = g_cache_cap - 1;
    size_t slot = (size_t) hash & slot_mask;

    while (g_cache_slots[slot] >= 0) {
        GGMLMPSGraphExec * entry = g_cache_entries[(NSUInteger) g_cache_slots[slot]];
        if (entry->hash == hash && memcmp(&entry->key, key, sizeof(*key)) == 0) {
            return entry;
        }
        slot = (slot + 1) & slot_mask;
    }

    return nil;
}

static void ggml_metal_mpsgraph_cache_insert_locked(GGMLMPSGraphExec * entry) {
    if (g_cache_entries == nil) {
        g_cache_entries = [[NSMutableArray alloc] init];
    }

    if ((g_cache_entries.count + 1) * 2 > g_cache_cap) {
        const size_t new_cap = g_cache_cap ? g_cache_cap * 2 : 64;
        int32_t * new_slots = (int32_t *) malloc(new_cap * sizeof(int32_t));
        if (!new_slots) {
            return;
        }

        for (size_t i = 0; i < new_cap; ++i) {
            new_slots[i] = -1;
        }

        const size_t new_mask = new_cap - 1;
        for (NSUInteger i = 0; i < g_cache_entries.count; ++i) {
            GGMLMPSGraphExec * existing = g_cache_entries[i];
            size_t slot = (size_t) existing->hash & new_mask;
            while (new_slots[slot] >= 0) {
                slot = (slot + 1) & new_mask;
            }
            new_slots[slot] = (int32_t) i;
        }

        free(g_cache_slots);
        g_cache_slots = new_slots;
        g_cache_cap   = new_cap;
    }

    const int32_t index = (int32_t) g_cache_entries.count;
    [g_cache_entries addObject:entry];

    const size_t slot_mask = g_cache_cap - 1;
    size_t slot = (size_t) entry->hash & slot_mask;
    while (g_cache_slots[slot] >= 0) {
        slot = (slot + 1) & slot_mask;
    }
    g_cache_slots[slot] = index;
}

static inline MPSGraphTensorData * ggml_metal_mpsgraph_tensor_data(
        id<MTLBuffer> buf,
        size_t offs,
        NSArray<NSNumber *> * shape,
        MPSNDArrayDescriptor * desc,
        MPSDataType dtype) {
    if (offs == 0) {
        return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:shape dataType:dtype];
    }

    // MPSGraphTensorData has no byte-offset MTLBuffer initializer; wrap via a zero-copy MPSNDArray view
    MPSNDArray * nd = [[MPSNDArray alloc] initWithBuffer:buf offset:offs descriptor:desc];
    return [[MPSGraphTensorData alloc] initWithMPSNDArray:nd];
}

static GGMLMPSGraphExec * ggml_metal_mpsgraph_get_exec(
        ggml_metal_device_t dev,
        const struct ggml_metal_mpsgraph_key * key,
        float scale) API_AVAILABLE(macos(15.0)) {
    const uint64_t hash = ggml_metal_mpsgraph_key_hash(key);

    os_unfair_lock_lock(&g_cache_lock);
    GGMLMPSGraphExec * cached = ggml_metal_mpsgraph_cache_find_locked(key, hash);
    os_unfair_lock_unlock(&g_cache_lock);

    if (cached != nil) {
        return cached;
    }

    const MPSDataType dtype = (MPSDataType) key->dtype;
    const bool needs_transpose = (key->n_q > 1 && key->h > 1);

    NSArray<NSNumber *> * shape_q  = @[ @(key->b), @(key->h),    @(key->n_q), @(key->d) ];
    NSArray<NSNumber *> * shape_kv = @[ @(key->b), @(key->h_kv), @(key->n_k), @(key->d) ];
    NSArray<NSNumber *> * shape_o  = needs_transpose
        ? @[ @(key->b), @(key->n_q), @(key->h), @(key->d) ]
        : shape_q;

    MPSGraph * graph = [[MPSGraph alloc] init];
    graph.options = MPSGraphOptionsNone;

    MPSGraphTensor * tq_in = [graph placeholderWithShape:shape_q  dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor * tk    = [graph placeholderWithShape:shape_kv dataType:dtype              name:@"k"];
    MPSGraphTensor * tv    = [graph placeholderWithShape:shape_kv dataType:dtype              name:@"v"];

    MPSGraphTensor * tq = (dtype != MPSDataTypeFloat32)
        ? [graph castTensor:tq_in toType:dtype name:@"q_cast"]
        : tq_in;

    MPSGraphTensor * tmask_in = nil;
    MPSGraphTensor * tmask    = nil;
    NSArray<NSNumber *> * shape_m = nil;

    if (key->has_mask) {
        shape_m = @[ @(key->mask_ne[3]), @(key->mask_ne[2]), @(key->mask_ne[1]), @(key->mask_ne[0]) ];
        tmask_in = [graph placeholderWithShape:shape_m dataType:MPSDataTypeFloat16 name:@"mask"];
        tmask = (dtype != MPSDataTypeFloat16)
            ? [graph castTensor:tmask_in toType:dtype name:@"mask_cast"]
            : tmask_in;
    }

    MPSGraphTensor * tout = [graph scaledDotProductAttentionWithQueryTensor:tq
                                                                  keyTensor:tk
                                                                valueTensor:tv
                                                                 maskTensor:tmask
                                                                      scale:scale
                                                                       name:@"sdpa"];

    // An all-masked query row produces 0/0 in softmax; ggml defines such rows as 0
    if (key->has_mask) {
        MPSGraphTensor * tzero = [graph constantWithScalar:0.0 dataType:dtype];
        MPSGraphTensor * tnan  = [graph isNaNWithTensor:tout name:@"out_nan"];
        tout = [graph selectWithPredicateTensor:tnan
                            truePredicateTensor:tzero
                           falsePredicateTensor:tout
                                           name:@"out_nan_fix"];
    }

    if (dtype != MPSDataTypeFloat32) {
        tout = [graph castTensor:tout toType:MPSDataTypeFloat32 name:@"out_cast"];
    }

    // ggml output layout is [d, h, n_q, b] vs MPSGraph [b, h, n_q, d]; skip when n_q == 1 or h == 1
    if (needs_transpose) {
        tout = [graph transposeTensor:tout dimension:1 withDimension:2 name:@"out_transpose"];
    }

    MPSGraphShapedType * st_kv = [[MPSGraphShapedType alloc] initWithShape:shape_kv dataType:dtype];

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> * feed_types = [NSMutableDictionary dictionaryWithCapacity:key->has_mask ? 4 : 3];
    feed_types[tq_in] = [[MPSGraphShapedType alloc] initWithShape:shape_q dataType:MPSDataTypeFloat32];
    feed_types[tk]    = st_kv;
    feed_types[tv]    = st_kv;

    if (key->has_mask) {
        feed_types[tmask_in] = [[MPSGraphShapedType alloc] initWithShape:shape_m dataType:MPSDataTypeFloat16];
    }

    MPSGraphDevice * graph_dev = [MPSGraphDevice deviceWithMTLDevice:(__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev)];

    MPSGraphCompilationDescriptor * cdesc = [[MPSGraphCompilationDescriptor alloc] init];
    cdesc.optimizationLevel = MPSGraphOptimizationLevel1;

    MPSGraphExecutable * executable = [graph compileWithDevice:graph_dev
                                                         feeds:feed_types
                                                 targetTensors:@[ tout ]
                                              targetOperations:nil
                                         compilationDescriptor:cdesc];
    if (executable == nil) {
        return nil;
    }

    NSArray<MPSGraphTensor *> * feed_tensors = executable.feedTensors;
    const NSUInteger expected_feeds = key->has_mask ? 4 : 3;
    if (feed_tensors.count != expected_feeds) {
        return nil;
    }

    GGMLMPSGraphExec * entry = [[GGMLMPSGraphExec alloc] init];
    entry->key        = *key;
    entry->hash       = hash;
    entry->feed_count = (uint8_t) expected_feeds;

    // compileWithDevice:feeds: takes an unordered dictionary, so map executable.feedTensors explicitly
    for (NSUInteger i = 0; i < expected_feeds; ++i) {
        MPSGraphTensor * tensor = feed_tensors[i];
        if (tensor == tq_in) {
            entry->feed_order[i] = 0;
        } else if (tensor == tk) {
            entry->feed_order[i] = 1;
        } else if (tensor == tv) {
            entry->feed_order[i] = 2;
        } else if (key->has_mask && tensor == tmask_in) {
            entry->feed_order[i] = 3;
        } else {
            return nil;
        }
    }

    entry.exec     = executable;
    entry.shape_q  = shape_q;
    entry.shape_kv = shape_kv;
    entry.shape_o  = shape_o;
    entry.desc_q   = [MPSNDArrayDescriptor descriptorWithDataType:MPSDataTypeFloat32 shape:shape_q];
    entry.desc_kv  = [MPSNDArrayDescriptor descriptorWithDataType:dtype              shape:shape_kv];
    entry.desc_o   = needs_transpose
        ? [MPSNDArrayDescriptor descriptorWithDataType:MPSDataTypeFloat32 shape:shape_o]
        : entry.desc_q;

    if (key->has_mask) {
        entry.shape_m = shape_m;
        entry.desc_m  = [MPSNDArrayDescriptor descriptorWithDataType:MPSDataTypeFloat16 shape:shape_m];
    }

    os_unfair_lock_lock(&g_cache_lock);
    GGMLMPSGraphExec * existing = ggml_metal_mpsgraph_cache_find_locked(key, hash);
    if (existing != nil) {
        entry = existing;
    } else {
        ggml_metal_mpsgraph_cache_insert_locked(entry);
    }
    os_unfair_lock_unlock(&g_cache_lock);

    return entry;
}

bool ggml_metal_mpsgraph_sdpa_enabled(void) {
    static dispatch_once_t once;
    static bool enabled = false;

    dispatch_once(&once, ^{
        const char * env = getenv("GGML_METAL_MPSGRAPH_SDPA");
        if (env && atoi(env) != 0) {
            if (@available(macOS 15.0, *)) {
                enabled = true;
                GGML_LOG_INFO("%s: Metal flash attention uses the MPSGraph SDPA path\n", __func__);
            } else {
                GGML_LOG_WARN("%s: GGML_METAL_MPSGRAPH_SDPA requires macOS 15 or newer, disabled\n", __func__);
            }
        }
    });

    return enabled;
}

bool ggml_metal_mpsgraph_sdpa_supported(const struct ggml_tensor * op) {
    if (op->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }

    if (ggml_flash_attn_ext_has_bias(op) || op->src[4] != NULL) {
        return false;
    }

    float max_bias, logit_softcap;
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const enum ggml_prec prec = ggml_flash_attn_ext_get_prec(op);
    if (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_F32) {
        return false;
    }

    const struct ggml_tensor * q = op->src[0];
    const struct ggml_tensor * k = op->src[1];
    const struct ggml_tensor * v = op->src[2];

    if (q->type != GGML_TYPE_F32) {
        return false;
    }

    if (k->type != v->type || (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32)) {
        return false;
    }

    if (k->ne[0] != q->ne[0] || v->ne[0] != q->ne[0]) {
        return false;
    }

    if (k->ne[2] != v->ne[2] || q->ne[2] % k->ne[2] != 0) {
        return false;
    }

    if (q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3]) {
        return false;
    }

    const struct ggml_tensor * kv_rows = op->src[5];

    if (kv_rows != NULL) {
        if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) || kv_rows->ne[1] != q->ne[3]) {
            return false;
        }
    } else if (k->ne[1] != v->ne[1]) {
        return false;
    }

    const struct ggml_tensor * mask = op->src[3];

    if (mask != NULL) {
        if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)) {
            return false;
        }

        const int64_t n_kv_mask = kv_rows != NULL ? kv_rows->ne[0] : k->ne[1];

        if (mask->ne[0] != n_kv_mask || mask->ne[1] != q->ne[1]) {
            return false;
        }

        if (mask->ne[2] != 1 && mask->ne[2] != q->ne[2]) {
            return false;
        }

        if (mask->ne[3] != 1 && mask->ne[3] != q->ne[3]) {
            return false;
        }

        // SDPA requires 8-element row alignment on the mask
        if (mask->ne[0] % 8 != 0) {
            return false;
        }
    }

    return true;
}

int ggml_metal_mpsgraph_sdpa_encode(ggml_metal_device_t dev,
                                    ggml_metal_cmd_buf_t cmd_buf,
                                    ggml_metal_cmd_buf_t * cmd_buf_out,
                                    const struct ggml_tensor * op,
                                    struct ggml_metal_buffer_id bid_q,
                                    struct ggml_metal_buffer_id bid_k,
                                    struct ggml_metal_buffer_id bid_v) {
    if (!ggml_metal_mpsgraph_sdpa_supported(op)) {
        return 0;
    }

    if (@available(macOS 15.0, *)) {
        const struct ggml_tensor * q    = op->src[0];
        const struct ggml_tensor * k    = op->src[1];
        const struct ggml_tensor * mask = op->src[3];

        float scale;
        memcpy(&scale, op->op_params, sizeof(scale));

        const MPSDataType dtype = (k->type == GGML_TYPE_F16) ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

        struct ggml_metal_mpsgraph_key key;
        memset(&key, 0, sizeof(key));

        key.device = ggml_metal_device_get_obj(dev);
        key.d      = q->ne[0];
        key.n_q    = q->ne[1];
        key.n_k    = op->src[5] ? op->src[5]->ne[0] : k->ne[1];
        key.h      = q->ne[2];
        key.h_kv   = k->ne[2];
        key.b      = q->ne[3];
        key.dtype  = (uint32_t) dtype;
        memcpy(&key.scale_bits, &scale, sizeof(key.scale_bits));

        if (mask != NULL) {
            key.has_mask   = 1;
            key.mask_ne[0] = mask->ne[0];
            key.mask_ne[1] = mask->ne[1];
            key.mask_ne[2] = mask->ne[2];
            key.mask_ne[3] = mask->ne[3];
        }

        GGMLMPSGraphExec * entry = ggml_metal_mpsgraph_get_exec(dev, &key, scale);
        if (entry == nil) {
            return 0;
        }

        const struct ggml_metal_buffer_id bid_o = ggml_metal_get_buffer_id(op);

        MPSGraphTensorData * td_q = ggml_metal_mpsgraph_tensor_data((__bridge id<MTLBuffer>) bid_q.metal, bid_q.offs, entry.shape_q,  entry.desc_q,  MPSDataTypeFloat32);
        MPSGraphTensorData * td_k = ggml_metal_mpsgraph_tensor_data((__bridge id<MTLBuffer>) bid_k.metal, bid_k.offs, entry.shape_kv, entry.desc_kv, dtype);
        MPSGraphTensorData * td_v = ggml_metal_mpsgraph_tensor_data((__bridge id<MTLBuffer>) bid_v.metal, bid_v.offs, entry.shape_kv, entry.desc_kv, dtype);
        MPSGraphTensorData * td_o = ggml_metal_mpsgraph_tensor_data((__bridge id<MTLBuffer>) bid_o.metal, bid_o.offs, entry.shape_o,  entry.desc_o,  MPSDataTypeFloat32);
        MPSGraphTensorData * td_m = nil;

        if (mask != NULL) {
            const struct ggml_metal_buffer_id bid_m = ggml_metal_get_buffer_id(mask);
            td_m = ggml_metal_mpsgraph_tensor_data((__bridge id<MTLBuffer>) bid_m.metal, bid_m.offs, entry.shape_m, entry.desc_m, MPSDataTypeFloat16);
        }

        __unsafe_unretained MPSGraphTensorData * slots[4] = { td_q, td_k, td_v, td_m };
        __unsafe_unretained MPSGraphTensorData * ordered_inputs[4];
        for (uint8_t i = 0; i < entry->feed_count; ++i) {
            ordered_inputs[i] = slots[entry->feed_order[i]];
        }

        __unsafe_unretained MPSGraphTensorData * output = td_o;
        NSArray<MPSGraphTensorData *> * inputs  = [[NSArray alloc] initWithObjects:ordered_inputs count:entry->feed_count];
        NSArray<MPSGraphTensorData *> * results = [[NSArray alloc] initWithObjects:&output count:1];

        // Keep autoreleased so a commitAndContinue-replaced rootCommandBuffer stays alive for the caller
        MPSCommandBuffer * mps_cmd_buf = [MPSCommandBuffer commandBufferWithCommandBuffer:(__bridge id<MTLCommandBuffer>) cmd_buf];

        [entry.exec encodeToCommandBuffer:mps_cmd_buf
                              inputsArray:inputs
                             resultsArray:results
                      executionDescriptor:nil];

        id<MTLCommandBuffer> root = mps_cmd_buf.rootCommandBuffer;
        if ((__bridge void *) root != cmd_buf) {
            *cmd_buf_out = (__bridge void *) root;
        }

        return 1;
    }

    return 0;
}
