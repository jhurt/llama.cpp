#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTL4CommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    ggml_metal_cmd_buf_t obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for chunked compute, copies, and barrier events
    ggml_metal_cmd_buf_t * cmd_bufs_ext;
    size_t                 cmd_bufs_ext_count;
    size_t                 cmd_bufs_ext_cap;

    // buffers to release after async Metal operations complete
    NSMutableArray<id<MTLBuffer>> * buf_refs;

    // the last command buffer queued into the Metal 4 queue
    ggml_metal_cmd_buf_t cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

static void ggml_metal_ctx_add_cmd_buf_ext(ggml_metal_t ctx, ggml_metal_cmd_buf_t cmd_buf) {
    if (ctx->cmd_bufs_ext_count == ctx->cmd_bufs_ext_cap) {
        ctx->cmd_bufs_ext_cap = ctx->cmd_bufs_ext_cap ? ctx->cmd_bufs_ext_cap * 2 : 16;
        ctx->cmd_bufs_ext = realloc(ctx->cmd_bufs_ext, ctx->cmd_bufs_ext_cap * sizeof(ggml_metal_cmd_buf_t));
    }
    ctx->cmd_bufs_ext[ctx->cmd_bufs_ext_count++] = cmd_buf;
}

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        id<MTL4CommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create MTL4CommandQueue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i <= GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = NULL;
        }

        res->cmd_bufs_ext       = NULL;
        res->cmd_bufs_ext_count = 0;
        res->cmd_bufs_ext_cap   = 0;

        res->buf_refs     = [[NSMutableArray alloc] init];
        res->cmd_buf_last = NULL;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    // wait for the tail command buffer first so intermediate fast-committed buffers complete before recycling
    if (ctx->cmd_buf_last) {
        ggml_metal_cmd_buf_wait(ctx->cmd_buf_last);
        ctx->cmd_buf_last = NULL;
    }

    for (int i = 0; i <= GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            ggml_metal_cmd_buf_free(ctx->cmd_bufs[i].obj);
            ctx->cmd_bufs[i].obj = NULL;
        }
    }

    for (size_t i = 0; i < ctx->cmd_bufs_ext_count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            ggml_metal_cmd_buf_free(ctx->cmd_bufs_ext[i]);
        }
    }

    free(ctx->cmd_bufs_ext);
    ctx->cmd_bufs_ext       = NULL;
    ctx->cmd_bufs_ext_count = 0;
    ctx->cmd_bufs_ext_cap   = 0;

    @autoreleasepool {
        for (id<MTLBuffer> buf in ctx->buf_refs) {
            ggml_metal_device_rset_rm_alloc(ctx->dev, buf);
        }
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    Block_release(ctx->encode_async);

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for the last queued command buffer
    if (ctx->cmd_buf_last) {
        if (!ggml_metal_cmd_buf_wait(ctx->cmd_buf_last)) {
            ctx->has_error = true;
        }
        ctx->cmd_buf_last = NULL;
    }

    // wait and check status of all graph command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            ggml_metal_cmd_buf_t cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            if (!ggml_metal_cmd_buf_wait(cmd_buf)) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed\n", __func__, cb_idx);
                ctx->has_error = true;
            }

            ggml_metal_cmd_buf_free(cmd_buf);
            ctx->cmd_bufs[cb_idx].obj = NULL;
        }
    }

    // wait, check, and release any extra command buffers
    if (ctx->cmd_bufs_ext_count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext_count; ++i) {
            ggml_metal_cmd_buf_t cmd_buf = ctx->cmd_bufs_ext[i];
            if (!cmd_buf) {
                continue;
            }

            if (!ggml_metal_cmd_buf_wait(cmd_buf)) {
                GGML_LOG_ERROR("%s: error: extra command buffer %zu failed\n", __func__, i);
                ctx->has_error = true;
            }

            ggml_metal_cmd_buf_free(cmd_buf);
        }

        ctx->cmd_bufs_ext_count = 0;
    }

    @autoreleasepool {
        for (id<MTLBuffer> buf in ctx->buf_refs) {
            ggml_metal_device_rset_rm_alloc(ctx->dev, buf);
        }
        [ctx->buf_refs removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);
        ggml_metal_device_rset_add_alloc(ctx->dev, buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(ctx->dev);
        ggml_metal_cmd_buf_blit_copy(cmd_buf, buf_src, 0, bid_dst.metal, bid_dst.offs, size);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(ctx->dev, cmd_buf, true);

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        ggml_metal_ctx_add_cmd_buf_ext(ctx, cmd_buf);
        ctx->cmd_buf_last = cmd_buf;
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);
        ggml_metal_device_rset_add_alloc(ctx->dev, buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(ctx->dev);
        ggml_metal_cmd_buf_blit_copy(cmd_buf, bid_src.metal, bid_src.offs, buf_dst, 0, size);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(ctx->dev, cmd_buf, true);

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        ggml_metal_ctx_add_cmd_buf_ext(ctx, cmd_buf);
        ctx->cmd_buf_last = cmd_buf;
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        // signal producer barrier on destination queue
        ggml_metal_cmd_buf_t sync_cmd_buf = ggml_metal_cmd_buf_init(ctx_dst->dev);
        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);
        ggml_metal_cmd_buf_end(sync_cmd_buf);
        ggml_metal_cmd_buf_commit(ctx_dst->dev, sync_cmd_buf, true);

        ggml_metal_ctx_add_cmd_buf_ext(ctx_dst, sync_cmd_buf);
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        // wait for consumer barrier on source queue, perform blit copy, signal producer barrier
        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(ctx_src->dev);
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        ggml_metal_cmd_buf_blit_copy(cmd_buf, bid_src.metal, bid_src.offs, bid_dst.metal, bid_dst.offs, ggml_nbytes(src));

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(ctx_src->dev, cmd_buf, true);

        ggml_metal_ctx_add_cmd_buf_ext(ctx_src, cmd_buf);
        ctx_src->cmd_buf_last = cmd_buf;

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    @autoreleasepool {
        ctx->gf = gf;

        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
            const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

            int i = 0;
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                while (i < target) {
                    i += ggml_metal_fusion_max(gf, i);
                }
                ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
            }
            ctx->cb_start[n_cb] = gf->n_nodes;
        }

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                ggml_metal_cmd_buf_wait(ctx->cmd_buf_last);
                ctx->cmd_buf_last = NULL;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                id<MTL4CommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithMTL4CommandQueue:queue];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // chunked single-thread submission (default)
        if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {
            const char * env_chunk = getenv("GGML_METAL_NODES_CHUNK");
            const int n_nodes_chunk = env_chunk ? MAX(1, atoi(env_chunk)) : 256;

            for (int i0 = 0; i0 < gf->n_nodes; ) {
                int i1 = i0;
                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    i1 += ggml_metal_fusion_max(gf, i1);
                }
                i1 = MIN(i1, gf->n_nodes);

                ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(ctx->dev);

                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                        ctx->use_concurrency, false, ctx->debug_graph);

                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    if (res == 0) {
                        break;
                    }

                    idx += res - 1;
                }

                ggml_metal_op_free(ctx_op);

                ggml_metal_cmd_buf_end(cmd_buf);
                const bool is_last = (i1 >= gf->n_nodes);
                ggml_metal_cmd_buf_commit(ctx->dev, cmd_buf, is_last);

                ggml_metal_ctx_add_cmd_buf_ext(ctx, cmd_buf);
                ctx->cmd_buf_last = cmd_buf;

                i0 = i1;
            }

            return GGML_STATUS_SUCCESS;
        }

        // the main thread encodes and commits the first chunk immediately
        // cmd_buf[n_cb]
        {
            if (ctx->cmd_bufs[n_cb].obj) {
                ggml_metal_cmd_buf_free(ctx->cmd_bufs[n_cb].obj);
            }

            ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(ctx->dev);
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            ctx->encode_async(n_cb);

            ggml_metal_cmd_buf_commit(ctx->dev, cmd_buf, true);
            ctx->cmd_buf_last = cmd_buf;
        }

        // prepare the remaining command buffers in parallel, then commit in order on MTL4CommandQueue
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            if (ctx->cmd_bufs[cb_idx].obj) {
                ggml_metal_cmd_buf_free(ctx->cmd_bufs[cb_idx].obj);
            }
            ctx->cmd_bufs[cb_idx].obj = ggml_metal_cmd_buf_init(ctx->dev);
        }

        if (n_cb > 0) {
            dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

            const int n_commit_now = ctx->abort_callback == NULL ? n_cb : MIN(2, n_cb);
            ggml_metal_cmd_buf_t batch[GGML_METAL_MAX_COMMAND_BUFFERS];
            for (int cb_idx = 0; cb_idx < n_commit_now; ++cb_idx) {
                batch[cb_idx] = ctx->cmd_bufs[cb_idx].obj;
            }
            ggml_metal_cmd_buf_commit_n(ctx->dev, batch, (size_t) n_commit_now, true);
            ctx->cmd_buf_last = ctx->cmd_bufs[n_commit_now - 1].obj;
        }

        // wait for completion when capturing or when abort polling is active with uncommitted buffers
        if ((use_capture && ctx->capture_started) || (ctx->abort_callback != NULL && n_cb > 2)) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            if (!ggml_metal_cmd_buf_wait(ctx->cmd_bufs[n_cb].obj)) {
                GGML_LOG_ERROR("%s: command buffer %d failed\n", __func__, n_cb);
                res = GGML_STATUS_FAILED;
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                ggml_metal_cmd_buf_t cmd_buf = ctx->cmd_bufs[i].obj;
                if (!ggml_metal_cmd_buf_wait(cmd_buf)) {
                    GGML_LOG_ERROR("%s: command buffer %d failed\n", __func__, i);
                    res = GGML_STATUS_FAILED;
                    break;
                }

                ggml_metal_cmd_buf_t next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : NULL);
                if (!next_buffer || ggml_metal_cmd_buf_is_committed(next_buffer)) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted\n", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                ggml_metal_cmd_buf_commit(ctx->dev, next_buffer, true);
                ctx->cmd_buf_last = next_buffer;
            }

            if (use_capture && ctx->capture_started) {
                [ctx->capture_scope endScope];
                [[MTLCaptureManager sharedCaptureManager] stopCapture];

                [ctx->capture_scope release];
                ctx->capture_scope = nil;

                ctx->capture_started = false;
            }

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(ctx->dev);
    ggml_metal_event_encode_signal(ev, cmd_buf);
    ggml_metal_cmd_buf_end(cmd_buf);
    ggml_metal_cmd_buf_commit(ctx->dev, cmd_buf, true);

    ggml_metal_ctx_add_cmd_buf_ext(ctx, cmd_buf);
    ctx->cmd_buf_last = cmd_buf;
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(ctx->dev);
    ggml_metal_event_encode_wait(ev, cmd_buf);
    ggml_metal_cmd_buf_end(cmd_buf);
    ggml_metal_cmd_buf_commit(ctx->dev, cmd_buf, true);

    ggml_metal_ctx_add_cmd_buf_ext(ctx, cmd_buf);
    ctx->cmd_buf_last = cmd_buf;
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo)) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        ggml_metal_cmd_buf_t cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        ggml_metal_cmd_buf_end(cmd_buf);
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
