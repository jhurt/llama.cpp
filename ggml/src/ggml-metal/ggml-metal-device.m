#import "ggml-metal-device.h"
#import "ggml-metal-fusion.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"
#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"

#include <Foundation/Foundation.h>

#include <Metal/Metal.h>

#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/time.h>

#if !TARGET_OS_OSX || !TARGET_CPU_ARM64
#error "ggml-metal Metal 4.1 backend requires macOS 26.5+ on arm64"
#endif

static const MTLStages GGML_METAL_ALL_STAGES =
    MTLStageDispatch | MTLStageBlit | MTLStageMachineLearning;

static const NSUInteger GGML_METAL_MAX_ARG_BUFFERS  = 31;
static const size_t     GGML_METAL_CONST_CHUNK_SIZE = 256 * 1024;
static const size_t     GGML_METAL_CONST_ALIGN      = 16;

static MTLLanguageVersion ggml_metal_language_version(void) {
    if (@available(macOS 27.0, *)) {
        return MTLLanguageVersion4_1;
    }
    return MTLLanguageVersion4_0;
}

#if !GGML_METAL_EMBED_LIBRARY
// Here to assist with NSBundle Path Hack
@interface GGMLMetalClass : NSObject
@end
@implementation GGMLMetalClass
@end
#endif

//
// MTLFunctionConstantValues wrapper
//

struct ggml_metal_cv {
    MTLFunctionConstantValues * obj;
};

ggml_metal_cv_t ggml_metal_cv_init(void) {
    ggml_metal_cv_t res = calloc(1, sizeof(struct ggml_metal_cv));

    res->obj = [[MTLFunctionConstantValues alloc] init];

    return res;
}

void ggml_metal_cv_free(ggml_metal_cv_t cv) {
    [cv->obj release];
    free(cv);
}

void ggml_metal_cv_set_int16(ggml_metal_cv_t cv, int16_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeShort atIndex:idx];
}

void ggml_metal_cv_set_int32(ggml_metal_cv_t cv, int32_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeInt atIndex:idx];
}

void ggml_metal_cv_set_bool(ggml_metal_cv_t cv, bool value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeBool atIndex:idx];
}

//
// MTLComputePipelineState wrapper
//

struct ggml_metal_pipeline {
    id<MTLComputePipelineState> obj;
};

ggml_metal_pipeline_t ggml_metal_pipeline_init(void) {
    ggml_metal_pipeline_t res = calloc(1, sizeof(struct ggml_metal_pipeline));

    *res = (struct ggml_metal_pipeline) {
        /*.obj  =*/ nil,
    };

    return res;
}

void ggml_metal_pipeline_free(ggml_metal_pipeline_t pipeline) {
    [pipeline->obj release];

    free(pipeline);
}

int ggml_metal_pipeline_max_theads_per_threadgroup(struct ggml_metal_pipeline_with_params pipeline) {
    return pipeline.pipeline->obj.maxTotalThreadsPerThreadgroup;
}

//
// MTLLibrary collection (one library per op-source, compiled separately)
//

// Single source of truth for the per-kind metal libraries. The order here
// defines the enum values and every per-kind table below, so adding a library
// is a one-line change here (plus adding its source to CMakeLists.txt).
//   X(suffix, name): name is both the kernels/<name>.metal basename and the
//   ggml_metallib_<name>_{start,end} embed-symbol stem.
#define GGML_METAL_LIBS \
    X(FA_AUX,          fa_aux)         \
    X(FA_F8_E4M3,      fa_f8_e4m3)     \
    X(FA_F16,          fa_f16)         \
    X(FA_F32,          fa_f32)         \
    X(FA_Q4_0,         fa_q4_0)        \
    X(FA_Q4_1,         fa_q4_1)        \
    X(FA_Q5_0,         fa_q5_0)        \
    X(FA_Q5_1,         fa_q5_1)        \
    X(FA_Q8_0,         fa_q8_0)        \
    X(FA_TENSOR,       fa_tensor)      \
    X(FA_VEC_F8_E4M3,  fa_vec_f8_e4m3) \
    X(FA_VEC_F16,      fa_vec_f16)     \
    X(FA_VEC_F32,      fa_vec_f32)     \
    X(FA_VEC_Q4_0,     fa_vec_q4_0)    \
    X(FA_VEC_Q4_1,     fa_vec_q4_1)    \
    X(FA_VEC_Q5_0,     fa_vec_q5_0)    \
    X(FA_VEC_Q5_1,     fa_vec_q5_1)    \
    X(FA_VEC_Q8_0,     fa_vec_q8_0)    \
    X(MUL_MV,          mul_mv)         \
    X(MUL_MV_MMA,      mul_mv_mma)     \
    X(MUL_MM,          mul_mm)         \
    X(MUL_MM_TENSOR,   mul_mm_tensor)  \
    X(QUANTIZE,        quantize)       \
    X(SOFTMAX,         softmax)        \
    X(NORM,            norm)           \
    X(UNARY,           unary)          \
    X(BINBCAST,        binbcast)       \
    X(REDUCE,          reduce)         \
    X(TRI,             tri)            \
    X(SSM,             ssm)            \
    X(WKV,             wkv)            \
    X(GATED_DELTA_NET, gated_delta_net)\
    X(SOLVE_TRI,       solve_tri)      \
    X(ROPE,            rope)           \
    X(CONV,            conv)           \
    X(UPSCALE,         upscale)        \
    X(ARGSORT,         argsort)        \
    X(POOL,            pool)           \
    X(MISC,            misc)

enum ggml_metal_lib_kind {
#define X(e, s) GGML_METAL_LIB_##e,
    GGML_METAL_LIBS
#undef X
    GGML_METAL_LIB_COUNT,
};

static const char * const k_lib_names[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = #s,
    GGML_METAL_LIBS
#undef X
};

struct ggml_metal_library {
    // Per-kind compiled libraries. When single_library is true, the whole library
    // (e.g. a pre-compiled default.metallib or a from-source build) lives at
    // objs[0] and the remaining slots are nil.
    id<MTLLibrary> objs[GGML_METAL_LIB_COUNT];
    bool single_library; // true: combined library at objs[0]; false: per-kind libs in objs[*]

    // Routing table: kernel function name -> objs[] index, populated from each
    // compiled library's -[MTLLibrary functionNames]. The actual compiled
    // libraries are the single source of truth for which library owns a kernel,
    // so adding kernels later requires no manual routing maintenance.
    // nil in single_library mode (everything resolves to objs[0]).
    NSMutableDictionary<NSString *, NSNumber *> * fn_to_lib;

    // kernels from a second metallib, resolved ahead of the combined library
    NSSet<NSString *> * override_fns;

    ggml_metal_device_t dev;
    ggml_metal_pipelines_t pipelines; // cache of compiled pipelines

    NSLock * lock;
};

// Build the fn_to_lib routing table by querying each compiled library's public
// function names. Call once after all per-kind libraries have been compiled.
static void ggml_metal_library_build_index(ggml_metal_library_t lib) {
    @autoreleasepool {
        NSMutableDictionary<NSString *, NSNumber *> * index = [[NSMutableDictionary alloc] init];
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            for (NSString * fname in [lib->objs[kind] functionNames]) {
                index[fname] = @(kind);
            }
        }
        lib->fn_to_lib = index;
    }
}

#if !GGML_METAL_EMBED_LIBRARY
// note: defined below, after struct ggml_metal_device
static void ggml_metal_device_disable_tensor(ggml_metal_device_t dev);

// Parse a `#include "name"` line. Returns the quoted name in *include_name on
// success. Whitespace-tolerant; ignores `#include <...>` (system headers).
static bool ggml_metal_library_parse_quoted_include(NSString * line, NSString ** include_name) {
    NSScanner * scanner = [NSScanner scannerWithString:line];
    scanner.charactersToBeSkipped = [NSCharacterSet whitespaceCharacterSet];

    if (![scanner scanString:@"#" intoString:NULL] ||
        ![scanner scanString:@"include" intoString:NULL] ||
        ![scanner scanString:@"\"" intoString:NULL]) {
        return false;
    }

    NSString * name = nil;
    if (![scanner scanUpToString:@"\"" intoString:&name]) {
        return false;
    }

    if (include_name) {
        *include_name = name;
    }
    return true;
}

// Recursively inline `#include "name"` directives. System includes (<...>),
// `#if/#else/#endif`, and other preprocessor lines are passed through to the
// Metal compiler unchanged. `#pragma once` is dropped since `seen` already
// guards against double-inclusion.
static bool ggml_metal_library_flatten_file(NSMutableString * dst, NSString * path,
                                            NSArray<NSString *> * search_paths,
                                            NSMutableSet<NSString *> * seen, NSError ** error) {
    NSString * key = [path stringByStandardizingPath];
    if ([seen containsObject:key]) {
        return true;
    }
    [seen addObject:key];

    NSString * src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:error];
    if (!src) {
        return false;
    }

    NSFileManager * fm = [NSFileManager defaultManager];
    for (NSString * line in [src componentsSeparatedByString:@"\n"]) {
        NSString * trimmed = [line stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        if ([trimmed isEqualToString:@"#pragma once"]) {
            continue;
        }

        NSString * include_name = nil;
        if (ggml_metal_library_parse_quoted_include(line, &include_name)) {
            NSString * resolved = nil;
            for (NSString * dir in search_paths) {
                NSString * candidate = [dir stringByAppendingPathComponent:include_name];
                if ([fm isReadableFileAtPath:candidate]) {
                    resolved = candidate;
                    break;
                }
            }
            if (!resolved) {
                if (error) {
                    NSString * msg = [NSString stringWithFormat:@"could not resolve include \"%@\" from '%@'", include_name, path];
                    *error = [NSError errorWithDomain:@"ggml-metal-source-flatten" code:1
                                             userInfo:@{NSLocalizedDescriptionKey: msg}];
                }
                return false;
            }
            if (!ggml_metal_library_flatten_file(dst, resolved, search_paths, seen, error)) {
                return false;
            }
            continue;
        }

        [dst appendString:line];
        [dst appendString:@"\n"];
    }

    return true;
}

static NSString * ggml_metal_library_flatten_source(NSString * path_source, NSError ** error) {
    // Search paths cover both runtime layout (build/bin/kernels + build/bin)
    // and source-tree layout (ggml/src/ggml-metal/kernels + ggml/src/ggml-metal + ggml/src).
    NSString * path_kernels = [path_source stringByDeletingLastPathComponent];
    NSString * path_base    = [path_kernels stringByDeletingLastPathComponent];
    NSArray<NSString *> * search_paths = @[
        path_kernels,
        path_base,
        [path_base stringByDeletingLastPathComponent],
    ];

    NSMutableString * src = [[NSMutableString alloc] init];
    NSMutableSet<NSString *> * seen = [NSMutableSet set];

    if (!ggml_metal_library_flatten_file(src, path_source, search_paths, seen, error)) {
        [src release];
        return nil;
    }
    return src;
}
#endif // !GGML_METAL_EMBED_LIBRARY

// Compile all per-kind libraries in parallel via MTL4Compiler. `source_for_kind` returns the MSL
// source for a kind (the helper takes ownership and releases it), or nil with
// *err set on failure. On success the objs[] slots are populated and the routing
// index is built; on any failure every error is logged and false is returned
// (the caller is responsible for freeing `res`).
static bool ggml_metal_library_compile_all(
        ggml_metal_library_t res,
        id<MTL4Compiler> compiler,
        NSDictionary * prep,
        NSString * (^source_for_kind)(int kind, NSError ** err),
        const char * origin) {
    const int64_t t_start = ggml_time_us();

    int64_t  * t_per_lib   = calloc(GGML_METAL_LIB_COUNT, sizeof(int64_t));
    NSError ** err_per_lib = calloc(GGML_METAL_LIB_COUNT, sizeof(NSError *));
    __block atomic_bool any_failure = false;

    dispatch_group_t group = dispatch_group_create();
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        dispatch_group_async(group, queue, ^{

            const int64_t t0 = ggml_time_us();

            NSError * error = nil;

            NSString * src = source_for_kind(kind, &error);
            if (!src) {
                err_per_lib[kind] = [error retain];
                atomic_store(&any_failure, true);
                return;
            }

            id<MTLLibrary> lib = nil;

            @autoreleasepool {
                MTLCompileOptions * options = [MTLCompileOptions new];
                options.preprocessorMacros = prep;
                options.optimizationLevel = MTLLibraryOptimizationLevelDefault;
                options.mathMode = MTLMathModeFast;
                options.languageVersion = ggml_metal_language_version();

                MTL4LibraryDescriptor * lib_desc = [MTL4LibraryDescriptor new];
                lib_desc.source  = src;
                lib_desc.options = options;
                lib_desc.name    = [NSString stringWithUTF8String:k_lib_names[kind]];

                lib = [compiler newLibraryWithDescriptor:lib_desc error:&error];

                [lib_desc release];
                [options release];

                // retain the error before the autorelease pool drains it
                if (!lib) {
                    err_per_lib[kind] = [error retain];
                }
            }

            [src release];

            t_per_lib[kind] = ggml_time_us() - t0;

            if (!lib) {
                atomic_store(&any_failure, true);
                return;
            }

            res->objs[kind] = lib;
        });
    }
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    dispatch_release(group);

    const bool ok = !atomic_load(&any_failure);

    if (ok) {
        const int64_t t_total = ggml_time_us() - t_start;
        int64_t t_max = 0;
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            GGML_LOG_DEBUG("%s: compiled '%s' library in %.3f sec\n",
                           __func__, k_lib_names[kind], t_per_lib[kind] / 1e6);
            if (t_per_lib[kind] > t_max) t_max = t_per_lib[kind];
        }
        GGML_LOG_INFO("%s: loaded %d libraries from %s in %.3f sec (max single = %.3f sec)\n",
                      __func__, GGML_METAL_LIB_COUNT, origin, t_total / 1e6, t_max / 1e6);

        ggml_metal_library_build_index(res);
    } else {
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            if (err_per_lib[kind]) {
                GGML_LOG_ERROR("%s: failed to build '%s' library: %s\n", __func__,
                               k_lib_names[kind], [[err_per_lib[kind] description] UTF8String]);
                [err_per_lib[kind] release];
            }
        }
    }

    free(err_per_lib);
    free(t_per_lib);

    return ok;
}

#if !GGML_METAL_EMBED_LIBRARY
// look for <name>.metallib as a bundle resource, then next to the running binary
static NSString * ggml_metal_find_metallib(NSBundle * bundle, NSString * name) {
    NSError * error = nil;

    NSString * path_lib = [bundle pathForResource:name ofType:@"metallib"];
    if (path_lib == nil) {
        // Try to find the resource in the directory where the current binary located.
        NSString * bin_cur = [[NSProcessInfo processInfo] arguments][0];
        NSString * bin_dir = [bin_cur stringByDeletingLastPathComponent];

        NSString * path_lib_default = [NSString pathWithComponents:@[bin_dir, [name stringByAppendingPathExtension:@"metallib"]]];
        if ([[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
            GGML_LOG_INFO("%s: found '%s'\n", __func__, [path_lib_default UTF8String]);

            NSDictionary * atts = [[NSFileManager defaultManager] attributesOfItemAtPath:path_lib_default error:&error];
            if (atts && atts[NSFileType] == NSFileTypeSymbolicLink) {
                // Optionally, if this is a symlink, try to resolve it.
                path_lib_default = [[NSFileManager defaultManager] destinationOfSymbolicLinkAtPath:path_lib_default error:&error];
                if (path_lib_default && [path_lib_default length] > 0 && ![[path_lib_default substringToIndex:1] isEqualToString:@"/"]) {
                    // It is a relative path, adding the binary directory as directory prefix.
                    path_lib_default = [NSString pathWithComponents:@[bin_dir, path_lib_default]];
                }
                if (!path_lib_default || ![[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
                    // Link to the resource could not be resolved.
                    path_lib_default = nil;
                } else {
                    GGML_LOG_INFO("%s: symlink resolved '%s'\n", __func__, [path_lib_default UTF8String]);
                }
            }
        } else {
            // The resource couldn't be found in the binary's directory.
            path_lib_default = nil;
        }

        path_lib = path_lib_default;
    }

    return path_lib;
}
#endif // !GGML_METAL_EMBED_LIBRARY

ggml_metal_library_t ggml_metal_library_init(ggml_metal_device_t dev) {
    id<MTLDevice> device = ggml_metal_device_get_obj(dev);
    id<MTL4Compiler> compiler = ggml_metal_device_get_compiler(dev);
    GGML_UNUSED(device);

    ggml_metal_library_t res = calloc(1, sizeof(struct ggml_metal_library));
    res->dev       = dev;
    res->pipelines = ggml_metal_pipelines_init();
    res->lock      = [NSLock new];

    // shared MTLCompileOptions preprocessor macros (matches the build-time defines)
    NSMutableDictionary * prep = [NSMutableDictionary dictionary];
    if (ggml_metal_device_get_props(dev)->has_bfloat) {
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_BF16"];
    }
    if (ggml_metal_device_get_props(dev)->has_tensor) {
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_TENSOR"];
    }
#if GGML_METAL_EMBED_LIBRARY
    [prep setObject:@"1" forKey:@"GGML_METAL_EMBED_LIBRARY"];
#endif

#if GGML_METAL_EMBED_LIBRARY
    GGML_LOG_INFO("%s: using embedded metal library\n", __func__);

    // start/end symbols emitted by CMake (see CMakeLists.txt), one pair per kind
#define X(e, s) extern const char ggml_metallib_##s##_start[]; extern const char ggml_metallib_##s##_end[];
    GGML_METAL_LIBS
#undef X

    static const char * const lib_start[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = ggml_metallib_##s##_start,
    GGML_METAL_LIBS
#undef X
    };
    static const char * const lib_end[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = ggml_metallib_##s##_end,
    GGML_METAL_LIBS
#undef X
    };

    const bool ok = ggml_metal_library_compile_all(res, compiler, prep,
        ^NSString * (int kind, NSError ** err) {
            (void) err;
            return [[NSString alloc] initWithBytes:lib_start[kind]
                                            length:(lib_end[kind] - lib_start[kind])
                                          encoding:NSUTF8StringEncoding];
        }, "embedded data");

    if (!ok) {
        ggml_metal_library_free(res);
        return NULL;
    }

    return res;
#else
#ifdef SWIFT_PACKAGE
    NSBundle * bundle = SWIFTPM_MODULE_BUNDLE;
#else
    NSBundle * bundle = [NSBundle bundleForClass:[GGMLMetalClass class]];
#endif

    const int64_t t_start = ggml_time_us();

    NSError * error = nil;
    NSString * path_lib = ggml_metal_find_metallib(bundle, @"default");

    if (path_lib != nil) {
        // pre-compiled library found: a single combined default.metallib
        NSURL * libURL = [NSURL fileURLWithPath:path_lib];
        GGML_LOG_INFO("%s: loading '%s'\n", __func__, [path_lib UTF8String]);

        res->objs[0]        = [device newLibraryWithURL:libURL error:&error];
        res->single_library = true;
        if (!res->objs[0]) {
            GGML_LOG_ERROR("%s: error: %s\n", __func__, [[error description] UTF8String]);
            ggml_metal_library_free(res);
            return NULL;
        }

        // the tensor API kernels are built into a separate metallib
        if (ggml_metal_device_get_props(dev)->has_tensor) {
            NSString * path_mm = ggml_metal_find_metallib(bundle, @"ggml-tensor");

            id<MTLLibrary> lib_mm = nil;
            if (path_mm != nil) {
                lib_mm = [device newLibraryWithURL:[NSURL fileURLWithPath:path_mm] error:&error];
                if (!lib_mm && error) {
                    GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
                }
            }

            if (lib_mm) {
                GGML_LOG_INFO("%s: loaded '%s'\n", __func__, [path_mm UTF8String]);

                res->objs[GGML_METAL_LIB_MUL_MM] = [lib_mm retain];
                res->override_fns                = [[NSSet setWithArray:[lib_mm functionNames]] retain];
            } else {
                GGML_LOG_INFO("%s: ggml-tensor.metallib not found - disabling the tensor API\n", __func__);

                ggml_metal_device_disable_tensor(dev);
            }
        }

        GGML_LOG_INFO("%s: loaded in %.3f sec\n", __func__, (ggml_time_us() - t_start) / 1e6);
        return res;
    }

    // no pre-compiled metallib: fall back to compiling each kernel source separately
    GGML_LOG_INFO("%s: default.metallib not found, loading kernel sources\n", __func__);

    NSString * path_resource = [[NSProcessInfo processInfo].environment objectForKey:@"GGML_METAL_PATH_RESOURCES"];
    if (path_resource) {
        GGML_LOG_INFO("%s: GGML_METAL_PATH_RESOURCES = %s\n", __func__, [path_resource UTF8String]);
    }

    // resolve each kind's source path up front (file lookup/logging stays on the calling thread)
    NSString ** path_per_kind = calloc(GGML_METAL_LIB_COUNT, sizeof(NSString *));
    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        NSString * rel = [NSString stringWithFormat:@"kernels/%s.metal", k_lib_names[kind]];

        NSString * path_source = nil;
        if (path_resource) {
            path_source = [path_resource stringByAppendingPathComponent:rel];
        } else {
            NSString * stem = [NSString stringWithFormat:@"kernels/%s", k_lib_names[kind]];
            path_source = [bundle pathForResource:stem ofType:@"metal"];
        }

        if (path_source == nil || ![[NSFileManager defaultManager] isReadableFileAtPath:path_source]) {
            GGML_LOG_WARN("%s: could not locate %s in bundle, falling back to cwd\n", __func__, [rel UTF8String]);
            path_source = rel;
        }

        GGML_LOG_DEBUG("%s: loading '%s'\n", __func__, [path_source UTF8String]);

        path_per_kind[kind] = [path_source retain];
    }

    const bool ok = ggml_metal_library_compile_all(res, compiler, prep,
        ^NSString * (int kind, NSError ** err) {
            return ggml_metal_library_flatten_source(path_per_kind[kind], err);
        }, "source");

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        [path_per_kind[kind] release];
    }
    free(path_per_kind);

    if (!ok) {
        ggml_metal_library_free(res);
        return NULL;
    }

    return res;
#endif
}

ggml_metal_library_t ggml_metal_library_init_from_source(ggml_metal_device_t dev, const char * source, bool verbose) {
    if (source == NULL) {
        GGML_LOG_ERROR("%s: source is NULL\n", __func__);
        return NULL;
    }

    id<MTL4Compiler> compiler = ggml_metal_device_get_compiler(dev);
    id<MTLLibrary> library = nil;
    NSError * error = nil;

    const int64_t t_start = ggml_time_us();

    NSString * src = [[NSString alloc] initWithBytes:source
                                              length:strlen(source)
                                            encoding:NSUTF8StringEncoding];
    if (!src) {
        GGML_LOG_ERROR("%s: failed to create NSString from source\n", __func__);
        return NULL;
    }

    @autoreleasepool {
        NSMutableDictionary * prep = [NSMutableDictionary dictionary];

        MTLCompileOptions * options = [MTLCompileOptions new];
        options.preprocessorMacros = prep;
        options.optimizationLevel = MTLLibraryOptimizationLevelDefault;
        options.mathMode = MTLMathModeFast;
        options.languageVersion = ggml_metal_language_version();

        MTL4LibraryDescriptor * lib_desc = [MTL4LibraryDescriptor new];
        lib_desc.source  = src;
        lib_desc.options = options;

        library = [compiler newLibraryWithDescriptor:lib_desc error:&error];
        if (error) {
            if (verbose) {
                GGML_LOG_ERROR("%s: error compiling source: %s\n", __func__, [[error description] UTF8String]);
            } else {
                GGML_LOG_ERROR("%s: error compiling source\n", __func__);
            }
            library = nil;
        }

        [lib_desc release];
        [options release];
    }

    [src release];

    if (!library) {
        if (verbose) {
            GGML_LOG_ERROR("%s: failed to create Metal library from source\n", __func__);
        }

        return NULL;
    }

    if (verbose) {
        GGML_LOG_INFO("%s: compiled in %.3f sec\n", __func__, (ggml_time_us() - t_start) / 1e6);
    }

    ggml_metal_library_t res = calloc(1, sizeof(struct ggml_metal_library));
    if (!res) {
        GGML_LOG_ERROR("%s: calloc failed\n", __func__);
        return NULL;
    }

    res->objs[0]        = library;
    res->single_library = true;
    res->dev            = dev;
    res->pipelines      = ggml_metal_pipelines_init();
    res->lock           = [NSLock new];

    return res;
}

void ggml_metal_library_free(ggml_metal_library_t lib) {
    if (!lib) {
        return;
    }

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        if (lib->objs[kind]) {
            [lib->objs[kind] release];
        }
    }

    if (lib->fn_to_lib) {
        [lib->fn_to_lib release];
    }

    if (lib->override_fns) {
        [lib->override_fns release];
    }

    ggml_metal_pipelines_free(lib->pipelines);

    [lib->lock release];

    free(lib);
}

ggml_metal_device_t ggml_metal_library_get_device(ggml_metal_library_t lib) {
    return lib->dev;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline(ggml_metal_library_t lib, const char * name) {
    [lib->lock lock];

    struct ggml_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    res.pipeline = ggml_metal_pipelines_get(lib->pipelines, name);

    [lib->lock unlock];

    return res;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_compile_pipeline(ggml_metal_library_t lib, const char * base, const char * name, ggml_metal_cv_t cv) {
    struct ggml_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    [lib->lock lock];

    res.pipeline = ggml_metal_pipelines_get(lib->pipelines, name);
    if (res.pipeline) {
        [lib->lock unlock];

        return res;
    }

    @autoreleasepool {
        NSError * error = nil;

        NSString * base_func = [NSString stringWithUTF8String:base];

        GGML_LOG_DEBUG("%s: compiling pipeline: base = '%s', name = '%s'\n", __func__, base, name);

        // route to the library that actually defines this kernel; fn_to_lib is
        // built from -[MTLLibrary functionNames] so it's always in sync
        int lib_idx = 0;
        if (lib->override_fns && [lib->override_fns containsObject:base_func]) {
            lib_idx = GGML_METAL_LIB_MUL_MM;
        } else if (!lib->single_library) {
            NSNumber * idx = lib->fn_to_lib[base_func];
            if (!idx) {
                [lib->lock unlock];

                GGML_LOG_ERROR("%s: kernel not found in any metal library: base = '%s', name = '%s'\n", __func__, base, name);

                return res;
            }
            lib_idx = [idx intValue];
        }

        id<MTLLibrary> mtl_lib = lib->objs[lib_idx];
        id<MTL4Compiler> compiler = ggml_metal_device_get_compiler(lib->dev);

        MTL4LibraryFunctionDescriptor * fn_desc = [MTL4LibraryFunctionDescriptor new];
        fn_desc.library = mtl_lib;
        fn_desc.name    = base_func;

        MTL4FunctionDescriptor * compute_fn_desc = fn_desc;
        MTL4SpecializedFunctionDescriptor * spec_desc = nil;
        if (cv) {
            spec_desc = [MTL4SpecializedFunctionDescriptor new];
            spec_desc.functionDescriptor = fn_desc;
            spec_desc.constantValues     = cv->obj;
            compute_fn_desc = spec_desc;
        }

        MTL4ComputePipelineDescriptor * ppl_desc = [MTL4ComputePipelineDescriptor new];
        ppl_desc.label                     = [NSString stringWithUTF8String:name];
        ppl_desc.computeFunctionDescriptor = compute_fn_desc;

        id<MTLComputePipelineState> obj = [compiler newComputePipelineStateWithDescriptor:ppl_desc
                                                                      compilerTaskOptions:nil
                                                                                    error:&error];

        [ppl_desc release];
        [spec_desc release];
        [fn_desc release];

        if (!obj) {
            [lib->lock unlock];

            GGML_LOG_ERROR("%s: failed to create pipeline state: base = '%s', name = '%s'\n", __func__, base, name);
            if (error) {
                GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
            }

            return res;
        }

        GGML_LOG_DEBUG("%s: loaded %-40s %16p | th_max = %4d | th_width = %4d\n", __func__, name,
                (void *) obj,
                (int)    obj.maxTotalThreadsPerThreadgroup,
                (int)    obj.threadExecutionWidth);

        if (obj.maxTotalThreadsPerThreadgroup == 0 || obj.threadExecutionWidth == 0) {
            [obj release];

            [lib->lock unlock];

            GGML_LOG_ERROR("%s: incompatible pipeline %s\n", __func__, name);

            return res;
        }

        res.pipeline = ggml_metal_pipeline_init();
        res.pipeline->obj = obj;

        ggml_metal_pipelines_add(lib->pipelines, name, res.pipeline);
    }

    [lib->lock unlock];

    return res;
}

struct ggml_metal_device {
    id<MTLDevice>        mtl_device;
    id<MTL4CommandQueue> mtl_queue;
    id<MTL4Compiler>     mtl_compiler;

    // unified Metal 4 residency set attached to mtl_queue (avoids the 32-set per-queue limit)
    id<MTLResidencySet> mtl_rset;
    os_unfair_lock      rset_lock;

    // reusable pools for Metal 4 command encoding resources
    os_unfair_lock pool_lock;
    NSMutableArray<id<MTL4CommandBuffer>>    * cmd_buf_pool;
    NSMutableArray<id<MTL4CommandAllocator>> * alloc_pool;
    NSMutableArray<id<MTL4ArgumentTable>>    * arg_table_pool;
    NSMutableArray<id<MTLBuffer>>            * const_buf_pool;

    ggml_metal_rsets_t rsets;

    ggml_metal_library_t library;

    struct ggml_metal_device_props props;

    // shared fusion debugging context
    struct ggml_metal_fusion_info * finfo;

    // virtual address for GPU memory allocations
    atomic_uintptr_t addr_virt;
};

static void ggml_metal_device_acquire_cmd_resources(
        ggml_metal_device_t        dev,
        id<MTL4CommandBuffer>    * out_cb,
        id<MTL4CommandAllocator> * out_alloc,
        id<MTL4ArgumentTable>    * out_table) {
    id<MTL4CommandBuffer>    cb    = nil;
    id<MTL4CommandAllocator> alloc = nil;
    id<MTL4ArgumentTable>    table = nil;

    os_unfair_lock_lock(&dev->pool_lock);
    if (dev->cmd_buf_pool.count > 0) {
        cb = [[dev->cmd_buf_pool lastObject] retain];
        [dev->cmd_buf_pool removeLastObject];
    }
    if (dev->alloc_pool.count > 0) {
        alloc = [[dev->alloc_pool lastObject] retain];
        [dev->alloc_pool removeLastObject];
    }
    if (dev->arg_table_pool.count > 0) {
        table = [[dev->arg_table_pool lastObject] retain];
        [dev->arg_table_pool removeLastObject];
    }
    os_unfair_lock_unlock(&dev->pool_lock);

    if (!cb) {
        cb = [dev->mtl_device newCommandBuffer];
    }
    if (!alloc) {
        alloc = [dev->mtl_device newCommandAllocator];
    }
    if (!table) {
        @autoreleasepool {
            MTL4ArgumentTableDescriptor * desc = [MTL4ArgumentTableDescriptor new];
            desc.maxBufferBindCount = GGML_METAL_MAX_ARG_BUFFERS;
            desc.initializeBindings = YES;

            NSError * error = nil;
            table = [dev->mtl_device newArgumentTableWithDescriptor:desc error:&error];
            [desc release];

            if (!table) {
                GGML_ABORT("%s: failed to create MTL4ArgumentTable: %s\n", __func__,
                           error ? [[error description] UTF8String] : "unknown error");
            }
        }
    }

    *out_cb    = cb;
    *out_alloc = alloc;
    *out_table = table;
}

static id<MTLBuffer> ggml_metal_device_acquire_const_buf(ggml_metal_device_t dev, size_t min_size) {
    const size_t chunk_size = min_size > GGML_METAL_CONST_CHUNK_SIZE ? min_size : GGML_METAL_CONST_CHUNK_SIZE;

    if (chunk_size == GGML_METAL_CONST_CHUNK_SIZE) {
        os_unfair_lock_lock(&dev->pool_lock);
        id<MTLBuffer> buf = nil;
        if (dev->const_buf_pool.count > 0) {
            buf = [[dev->const_buf_pool lastObject] retain];
            [dev->const_buf_pool removeLastObject];
        }
        os_unfair_lock_unlock(&dev->pool_lock);

        if (buf) {
            return buf;
        }
    }

    id<MTLBuffer> buf = [dev->mtl_device newBufferWithLength:chunk_size options:MTLResourceStorageModeShared];
    if (!buf) {
        GGML_ABORT("%s: failed to allocate Metal 4 constant staging buffer (size = %zu)\n", __func__, chunk_size);
    }

    ggml_metal_device_rset_add_alloc(dev, buf);

    return buf;
}

static void ggml_metal_device_release_cmd_resources(
        ggml_metal_device_t      dev,
        id<MTL4CommandBuffer>    cb,
        id<MTL4CommandAllocator> alloc,
        id<MTL4ArgumentTable>    table,
        id<MTLBuffer>          * const_inline,
        size_t                   n_inline,
        id<MTLBuffer>          * const_heap,
        size_t                   n_heap) {
    if (alloc) {
        [alloc reset];
    }

    // collect oversized buffers to remove from residency set outside pool_lock
    id<MTLBuffer> oversized_inline[8];
    size_t n_oversized = 0;

    os_unfair_lock_lock(&dev->pool_lock);
    if (cb) {
        [dev->cmd_buf_pool addObject:cb];
    }
    if (alloc) {
        [dev->alloc_pool addObject:alloc];
    }
    if (table) {
        [dev->arg_table_pool addObject:table];
    }
    for (size_t i = 0; i < n_inline; ++i) {
        if (const_inline[i].length == GGML_METAL_CONST_CHUNK_SIZE) {
            [dev->const_buf_pool addObject:const_inline[i]];
        } else if (n_oversized < 8) {
            oversized_inline[n_oversized++] = const_inline[i];
        } else {
            os_unfair_lock_unlock(&dev->pool_lock);
            ggml_metal_device_rset_rm_alloc(dev, const_inline[i]);
            os_unfair_lock_lock(&dev->pool_lock);
        }
    }
    for (size_t i = 0; i < n_heap; ++i) {
        if (const_heap[i].length == GGML_METAL_CONST_CHUNK_SIZE) {
            [dev->const_buf_pool addObject:const_heap[i]];
        } else if (n_oversized < 8) {
            oversized_inline[n_oversized++] = const_heap[i];
        } else {
            os_unfair_lock_unlock(&dev->pool_lock);
            ggml_metal_device_rset_rm_alloc(dev, const_heap[i]);
            os_unfair_lock_lock(&dev->pool_lock);
        }
    }
    os_unfair_lock_unlock(&dev->pool_lock);

    for (size_t i = 0; i < n_oversized; ++i) {
        ggml_metal_device_rset_rm_alloc(dev, oversized_inline[i]);
    }
    for (size_t i = 0; i < n_inline; ++i) {
        [const_inline[i] release];
    }
    for (size_t i = 0; i < n_heap; ++i) {
        [const_heap[i] release];
    }

    [table release];
    [alloc release];
    [cb release];
}

//
// Producer/consumer barrier event (replaces MTLEvent / MTLSharedEvent)
//

struct ggml_metal_event {
    ggml_metal_device_t dev;

    pthread_mutex_t lock;
    pthread_cond_t  cond;

    uint64_t signaled_value;
    uint64_t completed_value;
};

struct ggml_metal_event_signal {
    ggml_metal_event_t ev;
    uint64_t           target;
};

static void ggml_metal_event_complete_signals(struct ggml_metal_event_signal * signals, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        ggml_metal_event_t ev = signals[i].ev;
        pthread_mutex_lock(&ev->lock);
        if (signals[i].target > ev->completed_value) {
            ev->completed_value = signals[i].target;
        }
        pthread_cond_broadcast(&ev->cond);
        pthread_mutex_unlock(&ev->lock);
    }
}

//
// MTL4CommandBuffer & commit feedback wrapper
//

struct ggml_metal_commit_state {
    atomic_int      refcount;
    pthread_mutex_t lock;
    pthread_cond_t  cond;
    bool            completed;
    NSError *       error;
};

static struct ggml_metal_commit_state * ggml_metal_commit_state_init(int initial_refs) {
    struct ggml_metal_commit_state * st = calloc(1, sizeof(struct ggml_metal_commit_state));
    atomic_init(&st->refcount, initial_refs);
    pthread_mutex_init(&st->lock, NULL);
    pthread_cond_init(&st->cond, NULL);
    st->completed = false;
    st->error     = nil;
    return st;
}

static void ggml_metal_commit_state_release(struct ggml_metal_commit_state * st) {
    if (!st) {
        return;
    }

    if (atomic_fetch_sub_explicit(&st->refcount, 1, memory_order_acq_rel) == 1) {
        if (st->error) {
            [st->error release];
        }
        pthread_cond_destroy(&st->cond);
        pthread_mutex_destroy(&st->lock);
        free(st);
    }
}

#define GGML_METAL_CMD_BUF_INLINE_CONST 4

struct ggml_metal_cmd_buf {
    ggml_metal_device_t      dev;
    id<MTL4CommandBuffer>    obj;
    id<MTL4CommandAllocator> allocator;
    id<MTL4ArgumentTable>    arg_table;

    // transient constant-argument staging buffers (sub-allocated for encoder set_bytes)
    id<MTLBuffer>   const_bufs_inline[GGML_METAL_CMD_BUF_INLINE_CONST];
    id<MTLBuffer> * const_bufs_heap;
    size_t          n_const_bufs;
    size_t          cap_const_bufs;
    uint8_t *       const_buf_ptr;
    MTLGPUAddress   const_buf_gpu_addr;
    size_t          const_buf_len;
    size_t          const_offs;

    // producer-barrier events signaled by this command buffer upon GPU completion
    struct ggml_metal_event_signal * signals;
    size_t                           n_signals;
    size_t                           cap_signals;

    bool ended;
    bool committed;

    struct ggml_metal_commit_state * commit_state;
};

static void ggml_metal_cmd_buf_track_const_buf(ggml_metal_cmd_buf_t cb, id<MTLBuffer> buf) {
    if (cb->n_const_bufs < GGML_METAL_CMD_BUF_INLINE_CONST) {
        cb->const_bufs_inline[cb->n_const_bufs++] = buf;
        return;
    }

    const size_t heap_idx = cb->n_const_bufs - GGML_METAL_CMD_BUF_INLINE_CONST;
    if (heap_idx == cb->cap_const_bufs) {
        cb->cap_const_bufs = cb->cap_const_bufs ? cb->cap_const_bufs * 2 : 4;
        cb->const_bufs_heap = realloc(cb->const_bufs_heap, cb->cap_const_bufs * sizeof(id<MTLBuffer>));
    }
    cb->const_bufs_heap[heap_idx] = buf;
    cb->n_const_bufs++;
}

static MTLGPUAddress ggml_metal_cmd_buf_alloc_const(ggml_metal_cmd_buf_t cb, const void * data, size_t size) {
    const size_t aligned = (size + GGML_METAL_CONST_ALIGN - 1) & ~(GGML_METAL_CONST_ALIGN - 1);
    const size_t alloc_sz = aligned > 0 ? aligned : GGML_METAL_CONST_ALIGN;

    if (!cb->const_buf_ptr || cb->const_offs + alloc_sz > cb->const_buf_len) {
        id<MTLBuffer> buf = ggml_metal_device_acquire_const_buf(cb->dev, alloc_sz);
        ggml_metal_cmd_buf_track_const_buf(cb, buf);
        cb->const_buf_ptr      = (uint8_t *) buf.contents;
        cb->const_buf_gpu_addr = buf.gpuAddress;
        cb->const_buf_len      = buf.length;
        cb->const_offs         = 0;
    }

    if (size > 0) {
        memcpy(cb->const_buf_ptr + cb->const_offs, data, size);
    }

    const MTLGPUAddress addr = cb->const_buf_gpu_addr + cb->const_offs;
    cb->const_offs += alloc_sz;

    return addr;
}

static void ggml_metal_cmd_buf_add_signal(ggml_metal_cmd_buf_t cb, ggml_metal_event_t ev, uint64_t target) {
    if (cb->n_signals == cb->cap_signals) {
        cb->cap_signals = cb->cap_signals ? cb->cap_signals * 2 : 4;
        cb->signals = realloc(cb->signals, cb->cap_signals * sizeof(struct ggml_metal_event_signal));
    }
    cb->signals[cb->n_signals++] = (struct ggml_metal_event_signal) { ev, target };
}

ggml_metal_cmd_buf_t ggml_metal_cmd_buf_init(ggml_metal_device_t dev) {
    ggml_metal_cmd_buf_t cb = calloc(1, sizeof(struct ggml_metal_cmd_buf));

    cb->dev = dev;
    ggml_metal_device_acquire_cmd_resources(dev, &cb->obj, &cb->allocator, &cb->arg_table);

    [cb->obj beginCommandBufferWithAllocator:cb->allocator];

    return cb;
}

void ggml_metal_cmd_buf_end(ggml_metal_cmd_buf_t cmd_buf) {
    if (!cmd_buf || cmd_buf->ended) {
        return;
    }

    [cmd_buf->obj endCommandBuffer];
    cmd_buf->ended = true;
}

void ggml_metal_cmd_buf_commit_n(ggml_metal_device_t dev, ggml_metal_cmd_buf_t * cmd_bufs, size_t count, bool with_feedback) {
    if (count == 0) {
        return;
    }

    id<MTL4CommandBuffer> raw_cbs_inline[16];
    id<MTL4CommandBuffer> * raw_cbs = count <= 16 ? raw_cbs_inline : malloc(count * sizeof(id<MTL4CommandBuffer>));

    size_t total_signals = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!cmd_bufs[i]->ended) {
            ggml_metal_cmd_buf_end(cmd_bufs[i]);
        }
        raw_cbs[i] = cmd_bufs[i]->obj;
        total_signals += cmd_bufs[i]->n_signals;
    }

    // fast path: commit without MTL4CommitOptions when neither feedback nor event signals are needed
    if (!with_feedback && total_signals == 0) {
        for (size_t i = 0; i < count; ++i) {
            cmd_bufs[i]->committed = true;
        }
        [dev->mtl_queue commit:raw_cbs count:count];
        if (raw_cbs != raw_cbs_inline) {
            free(raw_cbs);
        }
        return;
    }

    @autoreleasepool {
        struct ggml_metal_event_signal * all_signals = NULL;
        if (total_signals > 0) {
            all_signals = malloc(total_signals * sizeof(struct ggml_metal_event_signal));
            size_t pos = 0;
            for (size_t i = 0; i < count; ++i) {
                if (cmd_bufs[i]->n_signals > 0) {
                    memcpy(all_signals + pos, cmd_bufs[i]->signals,
                           cmd_bufs[i]->n_signals * sizeof(struct ggml_metal_event_signal));
                    pos += cmd_bufs[i]->n_signals;
                }
            }
        }

        struct ggml_metal_commit_state * state = ggml_metal_commit_state_init((int) count + 1);
        for (size_t i = 0; i < count; ++i) {
            cmd_bufs[i]->commit_state = state;
            cmd_bufs[i]->committed    = true;
        }

        MTL4CommitOptions * options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            if (all_signals) {
                ggml_metal_event_complete_signals(all_signals, total_signals);
                free(all_signals);
            }

            pthread_mutex_lock(&state->lock);
            if (feedback.error) {
                state->error = [feedback.error retain];
            }
            state->completed = true;
            pthread_cond_broadcast(&state->cond);
            pthread_mutex_unlock(&state->lock);

            ggml_metal_commit_state_release(state);
        }];

        [dev->mtl_queue commit:raw_cbs count:count options:options];

        [options release];
    }

    if (raw_cbs != raw_cbs_inline) {
        free(raw_cbs);
    }
}

void ggml_metal_cmd_buf_commit(ggml_metal_device_t dev, ggml_metal_cmd_buf_t cmd_buf, bool with_feedback) {
    ggml_metal_cmd_buf_commit_n(dev, &cmd_buf, 1, with_feedback);
}

bool ggml_metal_cmd_buf_wait(ggml_metal_cmd_buf_t cmd_buf) {
    if (!cmd_buf || !cmd_buf->commit_state) {
        return true;
    }

    struct ggml_metal_commit_state * state = cmd_buf->commit_state;
    pthread_mutex_lock(&state->lock);
    while (!state->completed) {
        pthread_cond_wait(&state->cond, &state->lock);
    }
    NSError * err = state->error;
    pthread_mutex_unlock(&state->lock);

    if (err) {
        GGML_LOG_ERROR("%s: Metal 4 command buffer error: %s\n", __func__, [[err localizedDescription] UTF8String]);
        return false;
    }

    return true;
}

bool ggml_metal_cmd_buf_is_committed(ggml_metal_cmd_buf_t cmd_buf) {
    return cmd_buf && cmd_buf->committed;
}

void ggml_metal_cmd_buf_free(ggml_metal_cmd_buf_t cmd_buf) {
    if (!cmd_buf) {
        return;
    }

    if (cmd_buf->committed) {
        ggml_metal_cmd_buf_wait(cmd_buf);
    } else if (!cmd_buf->ended) {
        [cmd_buf->obj endCommandBuffer];
    }

    const size_t n_inline = cmd_buf->n_const_bufs < GGML_METAL_CMD_BUF_INLINE_CONST
        ? cmd_buf->n_const_bufs
        : GGML_METAL_CMD_BUF_INLINE_CONST;
    const size_t n_heap = cmd_buf->n_const_bufs > GGML_METAL_CMD_BUF_INLINE_CONST
        ? cmd_buf->n_const_bufs - GGML_METAL_CMD_BUF_INLINE_CONST
        : 0;

    ggml_metal_device_release_cmd_resources(
            cmd_buf->dev,
            cmd_buf->obj,
            cmd_buf->allocator,
            cmd_buf->arg_table,
            cmd_buf->const_bufs_inline,
            n_inline,
            cmd_buf->const_bufs_heap,
            n_heap);

    free(cmd_buf->const_bufs_heap);

    ggml_metal_commit_state_release(cmd_buf->commit_state);

    free(cmd_buf->signals);
    free(cmd_buf);
}

void * ggml_metal_cmd_buf_get_obj(ggml_metal_cmd_buf_t cmd_buf) {
    return cmd_buf ? cmd_buf->obj : nil;
}

void ggml_metal_cmd_buf_blit_copy(
        ggml_metal_cmd_buf_t cmd_buf,
        void * src_metal, size_t src_offs,
        void * dst_metal, size_t dst_offs,
        size_t size) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> encoder = [cmd_buf->obj computeCommandEncoder];

        [encoder barrierAfterQueueStages:GGML_METAL_ALL_STAGES
                            beforeStages:MTLStageBlit
                       visibilityOptions:MTL4VisibilityOptionDevice];

        [encoder copyFromBuffer:(id<MTLBuffer>) src_metal
                   sourceOffset:src_offs
                       toBuffer:(id<MTLBuffer>) dst_metal
              destinationOffset:dst_offs
                           size:size];

        [encoder barrierAfterStages:MTLStageBlit
                  beforeQueueStages:GGML_METAL_ALL_STAGES
                  visibilityOptions:MTL4VisibilityOptionDevice];

        [encoder endEncoding];
    }
}

void ggml_metal_cmd_buf_blit_fill(
        ggml_metal_cmd_buf_t cmd_buf,
        void * dst_metal, size_t dst_offs,
        size_t size, uint8_t value) {
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> encoder = [cmd_buf->obj computeCommandEncoder];

        [encoder barrierAfterQueueStages:GGML_METAL_ALL_STAGES
                            beforeStages:MTLStageBlit
                       visibilityOptions:MTL4VisibilityOptionDevice];

        [encoder fillBuffer:(id<MTLBuffer>) dst_metal
                      range:NSMakeRange(dst_offs, size)
                      value:value];

        [encoder barrierAfterStages:MTLStageBlit
                  beforeQueueStages:GGML_METAL_ALL_STAGES
                  visibilityOptions:MTL4VisibilityOptionDevice];

        [encoder endEncoding];
    }
}

//
// MTLTensor wrapper (Metal 4 inline ML & ML pass tensor resource)
//

struct ggml_metal_tensor {
    ggml_metal_device_t dev;
    id<MTLTensor>       obj;
};

static MTLTensorDataType ggml_metal_tensor_data_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return MTLTensorDataTypeFloat32;
        case GGML_TYPE_F16:  return MTLTensorDataTypeFloat16;
        case GGML_TYPE_BF16: return MTLTensorDataTypeBFloat16;
        case GGML_TYPE_I8:   return MTLTensorDataTypeInt8;
        case GGML_TYPE_I16:  return MTLTensorDataTypeInt16;
        case GGML_TYPE_I32:  return MTLTensorDataTypeInt32;
        case GGML_TYPE_F8_E4M3:
            if (@available(macOS 27.0, *)) {
                return MTLTensorDataTypeMetalFloat8E4M3;
            }
            return MTLTensorDataTypeNone;
        default:
            return MTLTensorDataTypeNone;
    }
}

static MTLTensorExtents * ggml_metal_tensor_extents(const int64_t * values, size_t rank) {
    if (rank > MTL_TENSOR_MAX_RANK) {
        return nil;
    }

    NSInteger ns_vals[MTL_TENSOR_MAX_RANK];
    for (size_t i = 0; i < rank; ++i) {
        ns_vals[i] = (NSInteger) values[i];
    }

    return [[MTLTensorExtents alloc] initWithRank:rank values:(rank > 0 ? ns_vals : NULL)];
}

ggml_metal_tensor_t ggml_metal_tensor_init(
        ggml_metal_device_t dev,
        enum ggml_type type,
        const int64_t * dims,
        size_t rank,
        bool for_ml) {
    const MTLTensorDataType dtype = ggml_metal_tensor_data_type(type);
    if (dtype == MTLTensorDataTypeNone) {
        GGML_LOG_ERROR("%s: unsupported tensor data type %s\n", __func__, ggml_type_name(type));
        return NULL;
    }

    id<MTLTensor> tensor = nil;

    @autoreleasepool {
        MTLTensorExtents * extents = ggml_metal_tensor_extents(dims, rank);
        if (!extents) {
            return NULL;
        }

        MTLTensorDescriptor * desc = [MTLTensorDescriptor new];
        desc.dimensions  = extents;
        desc.dataType    = dtype;
        desc.usage       = MTLTensorUsageCompute | (for_ml ? MTLTensorUsageMachineLearning : 0);
        desc.storageMode = dev->props.use_shared_buffers ? MTLStorageModeShared : MTLStorageModePrivate;

        NSError * error = nil;
        tensor = [dev->mtl_device newTensorWithDescriptor:desc error:&error];

        [desc release];
        [extents release];

        if (!tensor) {
            GGML_LOG_ERROR("%s: failed to create MTLTensor: %s\n", __func__,
                           error ? [[error description] UTF8String] : "unknown error");
            return NULL;
        }
    }

    ggml_metal_device_rset_add_alloc(dev, tensor);

    ggml_metal_tensor_t res = calloc(1, sizeof(struct ggml_metal_tensor));
    res->dev = dev;
    res->obj = tensor;
    return res;
}

ggml_metal_tensor_t ggml_metal_tensor_init_from_buffer(
        ggml_metal_device_t dev,
        struct ggml_metal_buffer_id buffer,
        enum ggml_type type,
        const int64_t * dims,
        const int64_t * strides,
        size_t rank,
        bool for_ml) {
    if (!buffer.metal) {
        return NULL;
    }

    const MTLTensorDataType dtype = ggml_metal_tensor_data_type(type);
    if (dtype == MTLTensorDataTypeNone) {
        GGML_LOG_ERROR("%s: unsupported tensor data type %s\n", __func__, ggml_type_name(type));
        return NULL;
    }

    id<MTLTensor> tensor = nil;

    @autoreleasepool {
        MTLTensorExtents * dim_extents = ggml_metal_tensor_extents(dims, rank);
        if (!dim_extents) {
            return NULL;
        }

        MTLTensorExtents * stride_extents = nil;
        if (strides) {
            stride_extents = ggml_metal_tensor_extents(strides, rank);
            if (!stride_extents) {
                [dim_extents release];
                return NULL;
            }
        }

        id<MTLBuffer> mtl_buf = (id<MTLBuffer>) buffer.metal;

        MTLTensorDescriptor * desc = [MTLTensorDescriptor new];
        desc.dimensions  = dim_extents;
        desc.strides     = stride_extents;
        desc.dataType    = dtype;
        desc.usage       = MTLTensorUsageCompute | (for_ml ? MTLTensorUsageMachineLearning : 0);
        desc.storageMode = mtl_buf.storageMode;

        NSError * error = nil;
        tensor = [mtl_buf newTensorWithDescriptor:desc offset:buffer.offs error:&error];

        [desc release];
        [stride_extents release];
        [dim_extents release];

        if (!tensor) {
            GGML_LOG_ERROR("%s: failed to create buffer-backed MTLTensor: %s\n", __func__,
                           error ? [[error description] UTF8String] : "unknown error");
            return NULL;
        }
    }

    ggml_metal_device_rset_add_alloc(dev, tensor);

    ggml_metal_tensor_t res = calloc(1, sizeof(struct ggml_metal_tensor));
    res->dev = dev;
    res->obj = tensor;
    return res;
}

void ggml_metal_tensor_free(ggml_metal_tensor_t tensor) {
    if (!tensor) {
        return;
    }

    ggml_metal_device_rset_rm_alloc(tensor->dev, tensor->obj);
    [tensor->obj release];
    free(tensor);
}

void * ggml_metal_tensor_get_obj(ggml_metal_tensor_t tensor) {
    return tensor ? tensor->obj : nil;
}

//
// MTL4ComputeCommandEncoder wrapper
//

struct ggml_metal_encoder {
    ggml_metal_cmd_buf_t          cmd_buf;
    id<MTL4ComputeCommandEncoder> obj;
    id<MTL4ArgumentTable>         arg_table;
    bool                          concurrent;
    bool                          has_dispatched;
};

ggml_metal_encoder_t ggml_metal_encoder_init(ggml_metal_cmd_buf_t cmd_buf, bool concurrent) {
    ggml_metal_encoder_t res = calloc(1, sizeof(struct ggml_metal_encoder));

    res->cmd_buf        = cmd_buf;
    res->arg_table      = cmd_buf->arg_table;
    res->concurrent     = concurrent;
    res->has_dispatched = false;

    @autoreleasepool {
        res->obj = [[cmd_buf->obj computeCommandEncoder] retain];
        [res->obj setArgumentTable:res->arg_table];

        // narrow consumer barrier: prior blit/ML passes emit producer barriers, so compute only waits on prior dispatch
        [res->obj barrierAfterQueueStages:MTLStageDispatch
                             beforeStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }

    return res;
}

void ggml_metal_encoder_free(ggml_metal_encoder_t encoder) {
    [encoder->obj release];
    free(encoder);
}

void ggml_metal_encoder_debug_group_push(ggml_metal_encoder_t encoder, const char * name) {
    @autoreleasepool {
        [encoder->obj pushDebugGroup:[NSString stringWithCString:name encoding:NSUTF8StringEncoding]];
    }
}

void ggml_metal_encoder_debug_group_pop(ggml_metal_encoder_t encoder) {
    [encoder->obj popDebugGroup];
}

void ggml_metal_encoder_set_pipeline(ggml_metal_encoder_t encoder, struct ggml_metal_pipeline_with_params pipeline) {
    if (!pipeline.pipeline) {
        GGML_ABORT("%s: nil Metal pipeline (missing kernel; see compile_pipeline log above)\n", __func__);
    }

    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];
}

void ggml_metal_encoder_set_bytes(ggml_metal_encoder_t encoder, void * data, size_t size, int idx) {
    const MTLGPUAddress addr = ggml_metal_cmd_buf_alloc_const(encoder->cmd_buf, data, size);
    [encoder->arg_table setAddress:addr atIndex:idx];
}

void ggml_metal_encoder_set_buffer(ggml_metal_encoder_t encoder, struct ggml_metal_buffer_id buffer, int idx) {
    if (buffer.gpu_addr) {
        [encoder->arg_table setAddress:(buffer.gpu_addr + buffer.offs) atIndex:idx];
    } else if (buffer.metal) {
        id<MTLBuffer> mtl_buf = (id<MTLBuffer>) buffer.metal;
        [encoder->arg_table setAddress:(mtl_buf.gpuAddress + buffer.offs) atIndex:idx];
    } else {
        [encoder->arg_table setAddress:0 atIndex:idx];
    }
}

void ggml_metal_encoder_set_tensor(ggml_metal_encoder_t encoder, ggml_metal_tensor_t tensor, int idx) {
    if (tensor && tensor->obj) {
        [encoder->arg_table setResource:tensor->obj.gpuResourceID atBufferIndex:idx];
    } else {
        [encoder->arg_table setAddress:0 atIndex:idx];
    }
}

void ggml_metal_encoder_set_threadgroup_memory_size(ggml_metal_encoder_t encoder, size_t size, int idx) {
    GGML_ASSERT(size % 16 == 0);

    [encoder->obj setThreadgroupMemoryLength:size atIndex:idx];
}

void ggml_metal_encoder_dispatch_threadgroups(ggml_metal_encoder_t encoder, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2) {
    // Metal 4 compute encoders dispatch concurrently by default; serialize explicitly when concurrency is disabled
    if (!encoder->concurrent && encoder->has_dispatched) {
        [encoder->obj barrierAfterEncoderStages:MTLStageDispatch
                            beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
    }

    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2) threadsPerThreadgroup:MTLSizeMake(tptg0, tptg1, tptg2)];
    encoder->has_dispatched = true;
}

void ggml_metal_encoder_copy_tensor(
        ggml_metal_encoder_t encoder,
        ggml_metal_tensor_t src, const int64_t * src_origin, const int64_t * src_dims,
        ggml_metal_tensor_t dst, const int64_t * dst_origin, const int64_t * dst_dims,
        size_t rank) {
    @autoreleasepool {
        MTLTensorExtents * e_src_orig = ggml_metal_tensor_extents(src_origin, rank);
        MTLTensorExtents * e_src_dims = ggml_metal_tensor_extents(src_dims,   rank);
        MTLTensorExtents * e_dst_orig = ggml_metal_tensor_extents(dst_origin, rank);
        MTLTensorExtents * e_dst_dims = ggml_metal_tensor_extents(dst_dims,   rank);

        [encoder->obj barrierAfterEncoderStages:MTLStageDispatch
                            beforeEncoderStages:MTLStageBlit
                              visibilityOptions:MTL4VisibilityOptionDevice];

        [encoder->obj copyFromTensor:src->obj
                        sourceOrigin:e_src_orig
                    sourceDimensions:e_src_dims
                            toTensor:dst->obj
                   destinationOrigin:e_dst_orig
               destinationDimensions:e_dst_dims];

        [encoder->obj barrierAfterEncoderStages:MTLStageBlit
                            beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];

        [e_src_orig release];
        [e_src_dims release];
        [e_dst_orig release];
        [e_dst_dims release];
    }
}

void ggml_metal_encoder_memory_barrier(ggml_metal_encoder_t encoder) {
    [encoder->obj barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
}

void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder) {
    // subsequent compute/blit/ML encoders emit their own consumer barriers against MTLStageDispatch
    [encoder->obj endEncoding];
}

//
// MTL4MachineLearningPipelineState & MTL4MachineLearningCommandEncoder wrappers
//

struct ggml_metal_ml_pipeline {
    ggml_metal_device_t                 dev;
    id<MTL4MachineLearningPipelineState> obj;
    id<MTLHeap>                         intermediates_heap;
};

ggml_metal_ml_pipeline_t ggml_metal_ml_pipeline_init_from_library(
        ggml_metal_device_t dev,
        void * mtl_library,
        const char * func_name,
        const int64_t * const * input_dims,
        const size_t * input_ranks,
        size_t n_inputs) {
    if (!mtl_library || !func_name) {
        return NULL;
    }

    id<MTL4MachineLearningPipelineState> state = nil;
    id<MTLHeap> heap = nil;

    @autoreleasepool {
        MTL4LibraryFunctionDescriptor * fn_desc = [MTL4LibraryFunctionDescriptor new];
        fn_desc.library = (id<MTLLibrary>) mtl_library;
        fn_desc.name    = [NSString stringWithUTF8String:func_name];

        MTL4PipelineOptions * ppl_opts = [MTL4PipelineOptions new];
        ppl_opts.shaderReflection = MTL4ShaderReflectionBindingInfo;

        MTL4MachineLearningPipelineDescriptor * ml_desc = [MTL4MachineLearningPipelineDescriptor new];
        ml_desc.label                             = fn_desc.name;
        ml_desc.machineLearningFunctionDescriptor = fn_desc;
        ml_desc.options                           = ppl_opts;

        for (size_t i = 0; i < n_inputs; ++i) {
            if (input_dims && input_dims[i] && input_ranks) {
                MTLTensorExtents * ext = ggml_metal_tensor_extents(input_dims[i], input_ranks[i]);
                if (ext) {
                    [ml_desc setInputDimensions:ext atBufferIndex:(NSInteger) i];
                    [ext release];
                }
            }
        }

        NSError * error = nil;
        state = [dev->mtl_compiler newMachineLearningPipelineStateWithDescriptor:ml_desc error:&error];

        [ml_desc release];
        [ppl_opts release];
        [fn_desc release];

        if (!state) {
            GGML_LOG_ERROR("%s: failed to create MTL4MachineLearningPipelineState '%s': %s\n",
                           __func__, func_name, error ? [[error description] UTF8String] : "unknown error");
            return NULL;
        }

        const NSUInteger heap_size = state.intermediatesHeapSize;
        if (heap_size > 0) {
            MTLHeapDescriptor * heap_desc = [MTLHeapDescriptor new];
            heap_desc.type        = MTLHeapTypePlacement;
            heap_desc.storageMode = MTLStorageModePrivate;
            heap_desc.size        = heap_size;

            heap = [dev->mtl_device newHeapWithDescriptor:heap_desc];
            [heap_desc release];

            if (!heap) {
                GGML_LOG_ERROR("%s: failed to allocate ML intermediates heap (size = %lu)\n",
                               __func__, (unsigned long) heap_size);
                [state release];
                return NULL;
            }
        }
    }

    ggml_metal_device_rset_add_alloc(dev, state);
    if (heap) {
        ggml_metal_device_rset_add_alloc(dev, heap);
    }

    ggml_metal_ml_pipeline_t res = calloc(1, sizeof(struct ggml_metal_ml_pipeline));
    res->dev                = dev;
    res->obj                = state;
    res->intermediates_heap = heap;
    return res;
}

ggml_metal_ml_pipeline_t ggml_metal_ml_pipeline_init_from_url(
        ggml_metal_device_t dev,
        const char * path,
        const char * func_name,
        const int64_t * const * input_dims,
        const size_t * input_ranks,
        size_t n_inputs) {
    if (!path || !func_name) {
        return NULL;
    }

    ggml_metal_ml_pipeline_t res = NULL;

    @autoreleasepool {
        NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError * error = nil;
        id<MTLLibrary> lib = [dev->mtl_device newLibraryWithURL:url error:&error];
        if (!lib) {
            GGML_LOG_ERROR("%s: failed to load ML library '%s': %s\n",
                           __func__, path, error ? [[error description] UTF8String] : "unknown error");
            return NULL;
        }

        res = ggml_metal_ml_pipeline_init_from_library(dev, lib, func_name, input_dims, input_ranks, n_inputs);
        [lib release];
    }

    return res;
}

void ggml_metal_ml_pipeline_free(ggml_metal_ml_pipeline_t ml_ppl) {
    if (!ml_ppl) {
        return;
    }

    if (ml_ppl->intermediates_heap) {
        ggml_metal_device_rset_rm_alloc(ml_ppl->dev, ml_ppl->intermediates_heap);
        [ml_ppl->intermediates_heap release];
    }

    if (ml_ppl->obj) {
        ggml_metal_device_rset_rm_alloc(ml_ppl->dev, ml_ppl->obj);
        [ml_ppl->obj release];
    }

    free(ml_ppl);
}

size_t ggml_metal_ml_pipeline_intermediates_heap_size(ggml_metal_ml_pipeline_t ml_ppl) {
    return ml_ppl && ml_ppl->obj ? (size_t) ml_ppl->obj.intermediatesHeapSize : 0;
}

struct ggml_metal_ml_encoder {
    ggml_metal_cmd_buf_t                 cmd_buf;
    id<MTL4MachineLearningCommandEncoder> obj;
    id<MTL4ArgumentTable>                arg_table;
};

ggml_metal_ml_encoder_t ggml_metal_ml_encoder_init(ggml_metal_cmd_buf_t cmd_buf) {
    ggml_metal_ml_encoder_t res = calloc(1, sizeof(struct ggml_metal_ml_encoder));

    res->cmd_buf   = cmd_buf;
    res->arg_table = cmd_buf->arg_table;

    @autoreleasepool {
        res->obj = [[cmd_buf->obj machineLearningCommandEncoder] retain];
        if (!res->obj) {
            GGML_ABORT("%s: failed to create MTL4MachineLearningCommandEncoder\n", __func__);
        }

        [res->obj setArgumentTable:res->arg_table];

        // consumer barrier: wait for prior compute, blit, and ML passes on the queue
        [res->obj barrierAfterQueueStages:GGML_METAL_ALL_STAGES
                             beforeStages:MTLStageMachineLearning
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }

    return res;
}

void ggml_metal_ml_encoder_free(ggml_metal_ml_encoder_t encoder) {
    if (!encoder) {
        return;
    }

    [encoder->obj release];
    free(encoder);
}

void ggml_metal_ml_encoder_debug_group_push(ggml_metal_ml_encoder_t encoder, const char * name) {
    @autoreleasepool {
        [encoder->obj pushDebugGroup:[NSString stringWithCString:name encoding:NSUTF8StringEncoding]];
    }
}

void ggml_metal_ml_encoder_debug_group_pop(ggml_metal_ml_encoder_t encoder) {
    [encoder->obj popDebugGroup];
}

void ggml_metal_ml_encoder_set_pipeline(ggml_metal_ml_encoder_t encoder, ggml_metal_ml_pipeline_t pipeline) {
    GGML_ASSERT(pipeline && pipeline->obj);
    [encoder->obj setPipelineState:pipeline->obj];
}

void ggml_metal_ml_encoder_set_tensor(ggml_metal_ml_encoder_t encoder, ggml_metal_tensor_t tensor, int idx) {
    if (tensor && tensor->obj) {
        [encoder->arg_table setResource:tensor->obj.gpuResourceID atBufferIndex:idx];
    } else {
        [encoder->arg_table setAddress:0 atIndex:idx];
    }
}

void ggml_metal_ml_encoder_set_buffer(ggml_metal_ml_encoder_t encoder, struct ggml_metal_buffer_id buffer, int idx) {
    if (buffer.metal) {
        id<MTLBuffer> mtl_buf = (id<MTLBuffer>) buffer.metal;
        [encoder->arg_table setAddress:(mtl_buf.gpuAddress + buffer.offs) atIndex:idx];
    } else {
        [encoder->arg_table setAddress:0 atIndex:idx];
    }
}

void ggml_metal_ml_encoder_dispatch_network(ggml_metal_ml_encoder_t encoder, ggml_metal_ml_pipeline_t pipeline) {
    GGML_ASSERT(pipeline && pipeline->obj);
    [encoder->obj dispatchNetworkWithIntermediatesHeap:pipeline->intermediates_heap];
}

void ggml_metal_ml_encoder_barrier(ggml_metal_ml_encoder_t encoder) {
    [encoder->obj barrierAfterEncoderStages:MTLStageMachineLearning
                        beforeEncoderStages:MTLStageMachineLearning
                          visibilityOptions:MTL4VisibilityOptionDevice];
}

void ggml_metal_ml_encoder_end_encoding(ggml_metal_ml_encoder_t encoder) {
    // producer barrier: make ML outputs visible to subsequent compute, blit, and ML passes
    [encoder->obj barrierAfterStages:MTLStageMachineLearning
                   beforeQueueStages:GGML_METAL_ALL_STAGES
                   visibilityOptions:MTL4VisibilityOptionDevice];

    [encoder->obj endEncoding];
}

//
// MTLResidenceSet wrapper
//

struct ggml_metal_rsets {
    NSLock * lock;

    NSMutableArray * data;

    // number of seconds since the last graph computation
    // keep the residency sets wired for that amount of time to avoid being collected by the OS
    int keep_alive_s;
    int loops_per_s;
    int time_per_loop_ms;

    // background heartbeat thread to keep the residency sets alive
    atomic_bool d_stop;
    atomic_int  d_loop;

    dispatch_group_t d_group;
};

static void ggml_metal_dummy_work(ggml_metal_device_t dev) {
    if (dev->mtl_queue == nil) {
        return;
    }

    @autoreleasepool {
        // perform a minimal dummy operation on the GPU via Metal 4 compute/blit encoder
        id<MTLBuffer> buf = [dev->mtl_device newBufferWithLength:1 options:MTLResourceStorageModePrivate];
        ggml_metal_device_rset_add_alloc(dev, buf);

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(dev);
        ggml_metal_cmd_buf_blit_fill(cmd_buf, buf, 0, 1, 0);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);

        ggml_metal_device_rset_rm_alloc(dev, buf);
        [buf release];
    }
}

ggml_metal_rsets_t ggml_metal_rsets_init(ggml_metal_device_t dev) {
    ggml_metal_rsets_t res = calloc(1, sizeof(struct ggml_metal_rsets));

    res->lock = [[NSLock alloc] init];
    res->data = [[NSMutableArray alloc] init];

    // by default keep the memory wired for 3 minutes
    res->keep_alive_s = 3*60;

    const char * GGML_METAL_RESIDENCY_KEEP_ALIVE_S = getenv("GGML_METAL_RESIDENCY_KEEP_ALIVE_S");
    if (GGML_METAL_RESIDENCY_KEEP_ALIVE_S) {
        res->keep_alive_s = atoi(GGML_METAL_RESIDENCY_KEEP_ALIVE_S);
    }

    if (res->keep_alive_s <= 0) {
        res->keep_alive_s = 3*60;
    }

    res->time_per_loop_ms = 5;
    res->loops_per_s = 1000/res->time_per_loop_ms;

    GGML_LOG_INFO("%s: creating a residency set collection (keep_alive = %d s)\n", __func__, res->keep_alive_s);

    atomic_store_explicit(&res->d_stop, false, memory_order_relaxed);
    atomic_store_explicit(&res->d_loop, res->loops_per_s*res->keep_alive_s, memory_order_relaxed);

    res->d_group = dispatch_group_create();

    // start a background thread that periodically requests residency for all the currently active sets in the collection
    // the requests stop after a certain amount of time (keep_alive_s) of inactivity
    dispatch_queue_t d_queue = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    dispatch_group_async(res->d_group, d_queue, ^{
        while (!atomic_load_explicit(&res->d_stop, memory_order_relaxed)) {
            if (atomic_load_explicit(&res->d_loop, memory_order_relaxed) > 0) {
                [res->lock lock];

                for (int i = 0; i < (int) res->data.count; ++i) {
                    [res->data[i] requestResidency];
                }

                atomic_fetch_sub_explicit(&res->d_loop, 1, memory_order_relaxed);

                [res->lock unlock];
            }

            usleep(res->time_per_loop_ms * 1000);
        }
    });

    // workaround for residency set memory not being released if no GPU operation occurs
    // https://developer.apple.com/forums/thread/839089
    // https://github.com/ggml-org/llama.cpp/issues/25937
    ggml_metal_dummy_work(dev);

    return res;
}

void ggml_metal_rsets_free(ggml_metal_rsets_t rsets) {
    if (rsets == NULL) {
        return;
    }

    // note: if you hit this assert, most likely you haven't deallocated all Metal resources before exiting
    GGML_ASSERT([rsets->data count] == 0);

    atomic_store_explicit(&rsets->d_stop, true, memory_order_relaxed);

    dispatch_group_wait(rsets->d_group, DISPATCH_TIME_FOREVER);
    dispatch_release(rsets->d_group);

    [rsets->data release];
    [rsets->lock release];

    free(rsets);
}

static const struct {
    const char *              name;
    const char *              token;
    enum ggml_metal_device_id id;
} k_metal_devices[] = {
#define DEV(name, id) { name, #id, id }
    DEV("M1",       GGML_METAL_DEVICE_M1),
    DEV("M1 Pro",   GGML_METAL_DEVICE_M1_PRO),
    DEV("M1 Max",   GGML_METAL_DEVICE_M1_MAX),
    DEV("M1 Ultra", GGML_METAL_DEVICE_M1_ULTRA),
    DEV("M2",       GGML_METAL_DEVICE_M2),
    DEV("M2 Pro",   GGML_METAL_DEVICE_M2_PRO),
    DEV("M2 Max",   GGML_METAL_DEVICE_M2_MAX),
    DEV("M2 Ultra", GGML_METAL_DEVICE_M2_ULTRA),
    DEV("M3",       GGML_METAL_DEVICE_M3),
    DEV("M3 Pro",   GGML_METAL_DEVICE_M3_PRO),
    DEV("M3 Max",   GGML_METAL_DEVICE_M3_MAX),
    DEV("M3 Ultra", GGML_METAL_DEVICE_M3_ULTRA),
    DEV("M4",       GGML_METAL_DEVICE_M4),
    DEV("M4 Pro",   GGML_METAL_DEVICE_M4_PRO),
    DEV("M4 Max",   GGML_METAL_DEVICE_M4_MAX),
    DEV("M5",       GGML_METAL_DEVICE_M5),
    DEV("M5 Pro",   GGML_METAL_DEVICE_M5_PRO),
    DEV("M5 Max",   GGML_METAL_DEVICE_M5_MAX),
    DEV("M5 Ultra", GGML_METAL_DEVICE_M5_ULTRA),
    DEV("A18 Pro",  GGML_METAL_DEVICE_A18_PRO),
#undef DEV
};

static enum ggml_metal_device_id ggml_metal_device_id_parse(const char * name) {
    if (!name) {
        return GGML_METAL_DEVICE_GENERIC;
    }

    static const char prefix[] = "Apple ";
    if (strncmp(name, prefix, sizeof(prefix) - 1) != 0) {
        return GGML_METAL_DEVICE_GENERIC;
    }
    const char * suffix = name + sizeof(prefix) - 1;

    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (strcmp(suffix, k_metal_devices[i].name) == 0) {
            return k_metal_devices[i].id;
        }
    }
    return GGML_METAL_DEVICE_GENERIC;
}

const char * ggml_metal_device_id_token(enum ggml_metal_device_id id) {
    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (k_metal_devices[i].id == id) {
            return k_metal_devices[i].token;
        }
    }
    return "GGML_METAL_DEVICE_GENERIC";
}

static bool ggml_metal_has_tensor(id<MTLDevice> device) {
    if (![device supportsFamily:MTLGPUFamilyMetal4]) {
        return false;
    }

    if (getenv("GGML_METAL_TENSOR_DISABLE") != NULL) {
        return false;
    }

    if (getenv("GGML_METAL_TENSOR_ENABLE") != NULL) {
        return true;
    }

    // enable the tensor API by default for M5+ and A19+
    // disable it for older chips because with the current implementation it is not useful
    // - M2 Ultra:   ~5% slower
    // - M4, M4 Max: no significant difference
    //
    // TODO: try to update the tensor API kernels to at least match the simdgroup performance
    if ([device supportsFamily:MTLGPUFamilyApple10]) {
        return true;
    }

    GGML_LOG_INFO("%s: tensor API disabled for pre-M5 and pre-A19 devices\n", __func__);
    return false;
}

// run a 16x16 inline ML matmul2d test using MTLTensor + MTL4ArgumentTable + MTL4ComputeCommandEncoder
static bool ggml_metal_test_inline_ml(ggml_metal_device_t dev, const char * source, enum ggml_type elem_type) {
    ggml_metal_library_t lib = ggml_metal_library_init_from_source(dev, source, false);
    if (lib == NULL) {
        return false;
    }

    struct ggml_metal_pipeline_with_params ppl = ggml_metal_library_compile_pipeline(lib, "dummy_kernel", "dummy_kernel", nil);
    if (!ppl.pipeline) {
        ggml_metal_library_free(lib);
        return false;
    }

    bool ok = false;

    const int64_t dims[2] = { 16, 16 };
    ggml_metal_tensor_t tA = ggml_metal_tensor_init(dev, elem_type, dims, 2, false);
    ggml_metal_tensor_t tB = ggml_metal_tensor_init(dev, elem_type, dims, 2, false);

    id<MTLBuffer> bufC = [dev->mtl_device newBufferWithLength:(16 * 16 * sizeof(float))
                                                     options:MTLResourceStorageModePrivate];
    if (bufC) {
        ggml_metal_device_rset_add_alloc(dev, bufC);
    }

    if (tA && tB && bufC) {
        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(dev);
        ggml_metal_encoder_t enc = ggml_metal_encoder_init(cmd_buf, true);

        ggml_metal_encoder_set_pipeline(enc, ppl);
        ggml_metal_encoder_set_tensor(enc, tA, 0);
        ggml_metal_encoder_set_tensor(enc, tB, 1);
        ggml_metal_encoder_set_buffer(enc, (struct ggml_metal_buffer_id) { bufC, 0, bufC.gpuAddress }, 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 32, 4, 1);
        ggml_metal_encoder_end_encoding(enc);
        ggml_metal_encoder_free(enc);

        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(dev, cmd_buf, true);
        ok = ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);
    }

    if (bufC) {
        ggml_metal_device_rset_rm_alloc(dev, bufC);
        [bufC release];
    }
    ggml_metal_tensor_free(tB);
    ggml_metal_tensor_free(tA);
    ggml_metal_library_free(lib);

    return ok;
}

ggml_metal_device_t ggml_metal_device_init(int device, int n_devices) {
    ggml_metal_device_t dev = calloc(1, sizeof(struct ggml_metal_device));

    assert(dev != NULL);

    @autoreleasepool {
        if (dev->mtl_device == nil) {
            dev->mtl_device = MTLCreateSystemDefaultDevice();

            if (dev->mtl_device) {
                NSError * error = nil;

                MTL4CommandQueueDescriptor * queue_desc = [MTL4CommandQueueDescriptor new];
                queue_desc.label = @"ggml_metal4_queue";

                dev->mtl_queue = [dev->mtl_device newMTL4CommandQueueWithDescriptor:queue_desc error:&error];
                [queue_desc release];

                if (dev->mtl_queue == nil) {
                    GGML_LOG_ERROR("%s: error: failed to create MTL4CommandQueue: %s\n", __func__,
                                   error ? [[error description] UTF8String] : "unknown error");
                }

                MTL4CompilerDescriptor * compiler_desc = [MTL4CompilerDescriptor new];
                compiler_desc.label = @"ggml_metal4_compiler";

                dev->mtl_compiler = [dev->mtl_device newCompilerWithDescriptor:compiler_desc error:&error];
                [compiler_desc release];

                if (dev->mtl_compiler == nil) {
                    GGML_LOG_ERROR("%s: error: failed to create MTL4Compiler: %s\n", __func__,
                                   error ? [[error description] UTF8String] : "unknown error");
                }

                // unified residency set attached to MTL4CommandQueue
                dev->rset_lock = OS_UNFAIR_LOCK_INIT;
                MTLResidencySetDescriptor * rset_desc = [MTLResidencySetDescriptor new];
                rset_desc.label           = @"ggml_metal4_device_rset";
                rset_desc.initialCapacity = 64;

                dev->mtl_rset = [dev->mtl_device newResidencySetWithDescriptor:rset_desc error:&error];
                [rset_desc release];

                if (dev->mtl_rset == nil) {
                    GGML_LOG_ERROR("%s: error: failed to create device MTLResidencySet: %s\n", __func__,
                                   error ? [[error description] UTF8String] : "unknown error");
                } else {
                    [dev->mtl_rset commit];
                    [dev->mtl_rset requestResidency];
                    if (dev->mtl_queue) {
                        [dev->mtl_queue addResidencySet:dev->mtl_rset];
                    }
                }

                dev->pool_lock      = OS_UNFAIR_LOCK_INIT;
                dev->cmd_buf_pool   = [[NSMutableArray alloc] init];
                dev->alloc_pool     = [[NSMutableArray alloc] init];
                dev->arg_table_pool = [[NSMutableArray alloc] init];
                dev->const_buf_pool = [[NSMutableArray alloc] init];

                dev->addr_virt = 0x000000400ULL;

                dev->props.device = device;

                // the Metal backend uses the system default device as the single physical device;
                // additional (virtual) devices are emulated on top of it via GGML_METAL_DEVICES
                dev->props.device_phys = 0;
                dev->props.device_virt = device;

                dev->props.has_simdgroup_reduction  = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_simdgroup_reduction |= [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3];

                dev->props.has_simdgroup_mm   = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_unified_memory = dev->mtl_device.hasUnifiedMemory;

                dev->props.has_bfloat  = [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3];
                dev->props.has_bfloat |= [dev->mtl_device supportsFamily:MTLGPUFamilyApple6];
                if (getenv("GGML_METAL_BF16_DISABLE") != NULL) {
                    dev->props.has_bfloat = false;
                }

                dev->props.use_residency_sets = getenv("GGML_METAL_NO_RESIDENCY") == nil;

                dev->props.use_shared_buffers = dev->props.has_unified_memory;
                if (getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") != NULL) {
                    dev->props.use_shared_buffers = false;
                }
                if (getenv("GGML_METAL_SHARED_BUFFERS_ENABLE") != NULL) {
                    dev->props.use_shared_buffers = true;
                }

                dev->props.has_tensor = ggml_metal_has_tensor(dev->mtl_device);

                // verify inline ML tensor operations (mpp::tensor_ops::matmul2d + MTLTensor)
                if (dev->props.has_tensor) {
                    const char * src_tensor_f16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device  half, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device  half, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    GGML_LOG_INFO("%s: testing Metal 4 inline ML tensor API for f16 support\n", __func__);
                    if (!ggml_metal_test_inline_ml(dev, src_tensor_f16, GGML_TYPE_F16)) {
                        GGML_LOG_WARN("%s: - the tensor API is not supported in this environment - disabling\n", __func__);
                        dev->props.has_tensor = false;
                    }
                }

                if (dev->props.has_tensor && dev->props.has_bfloat) {
                    const char * src_tensor_bf16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    GGML_LOG_INFO("%s: testing Metal 4 inline ML tensor API for bfloat support\n", __func__);
                    if (!ggml_metal_test_inline_ml(dev, src_tensor_bf16, GGML_TYPE_BF16)) {
                        GGML_LOG_WARN("%s: - the tensor API does not support bfloat - disabling bfloat support\n", __func__);
                        dev->props.has_bfloat = false;
                    }
                }

                dev->props.device_id = ggml_metal_device_id_parse([[dev->mtl_device name] UTF8String]);

                dev->props.op_offload_min_batch_size  = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

                dev->props.max_buffer_size            = dev->mtl_device.maxBufferLength;
                dev->props.max_theadgroup_memory_size = dev->mtl_device.maxThreadgroupMemoryLength;
                dev->props.max_working_set_size       = dev->mtl_device.recommendedMaxWorkingSetSize;

                {
                    const char * val = getenv("GGML_METAL_FUSION_DEBUG");
                    dev->finfo = ggml_metal_fusion_info_init(
                            getenv("GGML_METAL_FUSION_DISABLE") == nil,
                            val ? atoi(val) : 0);
                }

                snprintf(dev->props.name, sizeof(dev->props.name), "%s%d", "MTL", device);
                const char * gpu_name = [[dev->mtl_device name] UTF8String];
                if (n_devices > 1) {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s (dev p%d/v%d)",
                             gpu_name, dev->props.device_phys, dev->props.device_virt);
                } else {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s", gpu_name);
                }

                dev->library = ggml_metal_library_init(dev);
                if (!dev->library) {
                    GGML_LOG_ERROR("%s: error: failed to create library\n", __func__);
                }

                if (dev->props.use_residency_sets) {
                    dev->rsets = ggml_metal_rsets_init(dev);
                    ggml_metal_device_rsets_add(dev, dev->mtl_rset);
                } else {
                    dev->rsets = nil;
                }

                // print MTL GPU family:
                GGML_LOG_INFO("%s: GPU name:   %s (%s)\n", __func__, dev->props.name, dev->props.desc);

                {
                    for (int i = MTLGPUFamilyApple1 + 20; i >= MTLGPUFamilyApple1; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            dev->props.gpu_family = i - (int) MTLGPUFamilyApple1 + 1;
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyApple%d  (%d)\n", __func__, dev->props.gpu_family, i);
                            break;
                        }
                    }

                    for (int i = MTLGPUFamilyMetal3 + 5; i >= MTLGPUFamilyMetal3; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyMetal%d  (%d)\n", __func__, i - (int) MTLGPUFamilyMetal3 + 3, i);
                            break;
                        }
                    }
                }

                GGML_LOG_INFO("%s: simdgroup reduction   = %s\n", __func__, dev->props.has_simdgroup_reduction ? "true" : "false");
                GGML_LOG_INFO("%s: simdgroup matrix mul. = %s\n", __func__, dev->props.has_simdgroup_mm        ? "true" : "false");
                GGML_LOG_INFO("%s: has unified memory    = %s\n", __func__, dev->props.has_unified_memory      ? "true" : "false");
                GGML_LOG_INFO("%s: has bfloat            = %s\n", __func__, dev->props.has_bfloat              ? "true" : "false");
                GGML_LOG_INFO("%s: has tensor            = %s\n", __func__, dev->props.has_tensor              ? "true" : "false");
                GGML_LOG_INFO("%s: use residency sets    = %s\n", __func__, dev->props.use_residency_sets      ? "true" : "false");
                GGML_LOG_INFO("%s: use shared buffers    = %s\n", __func__, dev->props.use_shared_buffers      ? "true" : "false");
                GGML_LOG_INFO("%s: recommendedMaxWorkingSetSize  = %8.2f MB\n", __func__, dev->props.max_working_set_size / 1e6);
            }
        }
    }

    return dev;
}

void ggml_metal_device_free(ggml_metal_device_t dev) {
    assert(dev != NULL);

    @autoreleasepool {
        ggml_metal_fusion_info_free(dev->finfo);

        if (dev->rsets) {
            ggml_metal_device_rsets_rm(dev, dev->mtl_rset);
            ggml_metal_rsets_free(dev->rsets);
            dev->rsets = NULL;
        }

        if (dev->const_buf_pool) {
            for (id<MTLBuffer> buf in dev->const_buf_pool) {
                ggml_metal_device_rset_rm_alloc(dev, buf);
            }
            [dev->const_buf_pool removeAllObjects];
            [dev->const_buf_pool release];
            dev->const_buf_pool = nil;
        }

        if (dev->arg_table_pool) {
            [dev->arg_table_pool removeAllObjects];
            [dev->arg_table_pool release];
            dev->arg_table_pool = nil;
        }

        if (dev->alloc_pool) {
            [dev->alloc_pool removeAllObjects];
            [dev->alloc_pool release];
            dev->alloc_pool = nil;
        }

        if (dev->cmd_buf_pool) {
            [dev->cmd_buf_pool removeAllObjects];
            [dev->cmd_buf_pool release];
            dev->cmd_buf_pool = nil;
        }

        ggml_metal_library_free(dev->library);
        dev->library = NULL;

        if (dev->mtl_rset) {
            if (dev->mtl_queue) {
                [dev->mtl_queue removeResidencySet:dev->mtl_rset];
            }
            [dev->mtl_rset endResidency];
            [dev->mtl_rset removeAllAllocations];
            [dev->mtl_rset commit];
            [dev->mtl_rset release];
            dev->mtl_rset = nil;
        }

        if (dev->mtl_compiler) {
            [dev->mtl_compiler release];
            dev->mtl_compiler = nil;
        }

        if (dev->mtl_queue) {
            [dev->mtl_queue release];
            dev->mtl_queue = nil;
        }

        if (dev->mtl_device) {
            [dev->mtl_device release];
            dev->mtl_device = nil;
        }
    }

    free(dev);
}

void * ggml_metal_device_get_obj(ggml_metal_device_t dev) {
    return dev->mtl_device;
}

void * ggml_metal_device_get_queue(ggml_metal_device_t dev) {
    return dev->mtl_queue;
}

void * ggml_metal_device_get_compiler(ggml_metal_device_t dev) {
    return dev->mtl_compiler;
}

ggml_metal_library_t ggml_metal_device_get_library(ggml_metal_device_t dev) {
    return dev->library;
}

void ggml_metal_device_rsets_add(ggml_metal_device_t dev, ggml_metal_rset_t rset) {
    if (rset == nil || dev->rsets == NULL) {
        return;
    }

    [dev->rsets->lock lock];

    [dev->rsets->data addObject:rset];

    [dev->rsets->lock unlock];
}

void ggml_metal_device_rsets_rm(ggml_metal_device_t dev, ggml_metal_rset_t rset) {
    if (rset == nil || dev->rsets == NULL) {
        return;
    }

    [dev->rsets->lock lock];

    [dev->rsets->data removeObject:rset];

    [dev->rsets->lock unlock];
}

void ggml_metal_device_rset_add_alloc(ggml_metal_device_t dev, void * alloc) {
    if (!dev || !dev->mtl_rset || !alloc) {
        return;
    }

    os_unfair_lock_lock(&dev->rset_lock);
    [dev->mtl_rset addAllocation:(id<MTLAllocation>) alloc];
    [dev->mtl_rset commit];
    os_unfair_lock_unlock(&dev->rset_lock);
}

void ggml_metal_device_rset_rm_alloc(ggml_metal_device_t dev, void * alloc) {
    if (!dev || !dev->mtl_rset || !alloc) {
        return;
    }

    os_unfair_lock_lock(&dev->rset_lock);
    [dev->mtl_rset removeAllocation:(id<MTLAllocation>) alloc];
    [dev->mtl_rset commit];
    os_unfair_lock_unlock(&dev->rset_lock);
}

void ggml_metal_device_rsets_keep_alive(ggml_metal_device_t dev) {
    if (dev->rsets == NULL) {
        return;
    }

    atomic_store_explicit(&dev->rsets->d_loop, dev->rsets->loops_per_s*dev->rsets->keep_alive_s, memory_order_relaxed);
}

void ggml_metal_event_encode_signal(ggml_metal_event_t ev, ggml_metal_cmd_buf_t cmd_buf) {
    pthread_mutex_lock(&ev->lock);
    const uint64_t target = ++ev->signaled_value;
    ev->dev = cmd_buf->dev;
    pthread_mutex_unlock(&ev->lock);

    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> encoder = [cmd_buf->obj computeCommandEncoder];

        // producer barrier on the Metal 4 command queue
        [encoder barrierAfterStages:GGML_METAL_ALL_STAGES
                  beforeQueueStages:GGML_METAL_ALL_STAGES
                  visibilityOptions:MTL4VisibilityOptionDevice];

        [encoder endEncoding];
    }

    ggml_metal_cmd_buf_add_signal(cmd_buf, ev, target);
}

void ggml_metal_event_encode_wait(ggml_metal_event_t ev, ggml_metal_cmd_buf_t cmd_buf) {
    pthread_mutex_lock(&ev->lock);
    ggml_metal_device_t src_dev = ev->dev;
    pthread_mutex_unlock(&ev->lock);

    // cross-queue wait synchronizes on commit feedback before encoding the consumer barrier
    if (src_dev != NULL && src_dev != cmd_buf->dev) {
        ggml_metal_device_event_synchronize(src_dev, ev);
    }

    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> encoder = [cmd_buf->obj computeCommandEncoder];

        // consumer barrier on the Metal 4 command queue
        [encoder barrierAfterQueueStages:GGML_METAL_ALL_STAGES
                            beforeStages:GGML_METAL_ALL_STAGES
                       visibilityOptions:MTL4VisibilityOptionDevice];

        [encoder endEncoding];
    }
}

ggml_metal_event_t ggml_metal_device_event_init(ggml_metal_device_t dev) {
    ggml_metal_event_t ev = calloc(1, sizeof(struct ggml_metal_event));

    ev->dev             = dev;
    ev->signaled_value  = 0;
    ev->completed_value = 0;

    pthread_mutex_init(&ev->lock, NULL);
    pthread_cond_init(&ev->cond, NULL);

    return ev;
}

void ggml_metal_device_event_free(ggml_metal_device_t dev, ggml_metal_event_t ev) {
    if (!ev) {
        return;
    }

    // wait for any in-flight commit feedback referencing this event
    ggml_metal_device_event_synchronize(dev, ev);

    pthread_cond_destroy(&ev->cond);
    pthread_mutex_destroy(&ev->lock);

    free(ev);
}

void ggml_metal_device_event_synchronize(ggml_metal_device_t dev, ggml_metal_event_t ev) {
    GGML_UNUSED(dev);

    pthread_mutex_lock(&ev->lock);
    const uint64_t target = ev->signaled_value;

    if (ev->completed_value < target) {
        struct timeval tv;
        gettimeofday(&tv, NULL);

        struct timespec ts;
        ts.tv_sec  = tv.tv_sec + 60;
        ts.tv_nsec = tv.tv_usec * 1000L;

        while (ev->completed_value < target) {
            const int rc = pthread_cond_timedwait(&ev->cond, &ev->lock, &ts);
            if (rc == ETIMEDOUT) {
                pthread_mutex_unlock(&ev->lock);
                GGML_ABORT("%s: failed to wait for event\n", __func__);
            }
        }
    }

    pthread_mutex_unlock(&ev->lock);
}

void ggml_metal_device_get_memory(ggml_metal_device_t dev, size_t * free, size_t * total) {
    *total     = dev->mtl_device.recommendedMaxWorkingSetSize;
    size_t cur = dev->mtl_device.currentAllocatedSize;
    // it's possible to allocate more than `recommendedMaxWorkingSetSize`
    *free      = *total > cur ? *total - cur : 0;
}

static bool ggml_metal_supports_mul_mat_src1_prec(const struct ggml_tensor * op, bool has_bfloat) {
    GGML_ASSERT(op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID);

    const enum ggml_prec prec = ggml_prec_get_src(op, 1);

    if (prec == GGML_PREC_F32) {
        return true;
    }
    if (prec == GGML_PREC_BF16) {
        return has_bfloat && op->src[1]->type == GGML_TYPE_F32;
    }
    return true;
}

static bool ggml_metal_supports_mul_mat_op(
        bool has_simdgroup_reduction,
        const struct ggml_tensor * op,
        bool src0_f16_has_mv,
        bool mm_path) {
    if (!has_simdgroup_reduction ||
        op->src[0]->type == GGML_TYPE_TQ1_0 ||
        op->src[0]->type == GGML_TYPE_PTQ1_0) {
        return false;
    }

    if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
        return true;
    }

    // BF16 src1 kernels: mul_mv for F32 and BF16 src0, mul_mm for BF16 src0
    if (op->src[1]->type == GGML_TYPE_BF16) {
        return op->op == GGML_OP_MUL_MAT && (op->src[0]->type == GGML_TYPE_BF16 || (op->src[0]->type == GGML_TYPE_F32 && !mm_path));
    }

    if (op->src[1]->type != GGML_TYPE_F16) {
        return true;
    }

    if (op->src[0]->type == GGML_TYPE_BF16) {
        return false;
    }

    if (src0_f16_has_mv && op->src[0]->type == GGML_TYPE_F16) {
        return true;
    }

    return mm_path;
}

static bool ggml_metal_supports_cpy_type(enum ggml_type tsrc, enum ggml_type tdst) {
    if (tsrc == GGML_TYPE_F8_E4M3) {
        return tdst == GGML_TYPE_F8_E4M3 ||
            tdst == GGML_TYPE_F32 ||
            tdst == GGML_TYPE_F16 ||
            tdst == GGML_TYPE_BF16;
    }
    if (tdst == GGML_TYPE_F8_E4M3) {
        return tsrc == GGML_TYPE_F32 ||
            tsrc == GGML_TYPE_F16 ||
            tsrc == GGML_TYPE_BF16;
    }
    switch (tsrc) {
        case GGML_TYPE_F32:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q1_0:
                case GGML_TYPE_Q2_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_TQ2_0:
                case GGML_TYPE_I32:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_F16:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_BF16:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_BF16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_NVFP4:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_I32:
            return tdst == GGML_TYPE_F32 || tdst == GGML_TYPE_I32;
        default:
            return false;
    }
}

bool ggml_metal_device_supports_op(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    const bool has_simdgroup_mm        = dev->props.has_simdgroup_mm;
    const bool has_simdgroup_reduction = dev->props.has_simdgroup_reduction;
    const bool has_bfloat              = dev->props.has_bfloat;

    if (!has_bfloat) {
        if (op->type == GGML_TYPE_BF16) {
            return false;
        }

        for (size_t i = 0, n = 3; i < n; ++i) {
            if (op->src[i] != NULL && op->src[i]->type == GGML_TYPE_BF16) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_SCALE:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_XIELU:
                    return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
                default:
                    return false;
            }
        case GGML_OP_SILU_BACK:
            return (op->src[0]->type == GGML_TYPE_F32) &&
                (op->src[1]->type == GGML_TYPE_F32) &&
                (op->type == GGML_TYPE_F32) &&
                ggml_is_contiguous(op->src[0]) &&
                ggml_is_contiguous(op->src[1]) &&
                ggml_is_contiguous(op) &&
                ggml_are_same_shape(op->src[0], op->src[1]);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
               default:
                    return false;
            }
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;
        case GGML_OP_CONCAT:
            {
                const enum ggml_type src0_type = op->src[0]->type;
                const enum ggml_type src1_type = op->src[1]->type;
                if (src0_type != src1_type || src0_type != op->type) {
                    return false;
                }
                switch (src0_type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_I8:
                    case GGML_TYPE_I16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_I64:
                        return true;
                    case GGML_TYPE_BF16:
                        return has_bfloat;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (!ggml_is_contiguous_rows(op->src[0]) || !ggml_is_contiguous_rows(op->src[1])) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
                return op->type == GGML_TYPE_F8_E4M3 &&
                    (op->src[1]->type == GGML_TYPE_F32 ||
                     op->src[1]->type == GGML_TYPE_F16 ||
                     (op->src[1]->type == GGML_TYPE_BF16 && has_bfloat));
            }
            return op->src[0]->type == op->src[1]->type &&
                op->src[0]->type == op->type &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD_ID:
            return ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_I32;
        case GGML_OP_ACC:
            return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_REPEAT:
        case GGML_OP_CONV_TRANSPOSE_1D:
            return true;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_COL2IM_1D:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                op->type == op->src[0]->type &&
                ggml_is_contiguous(op->src[0]) &&
                ggml_is_contiguous(op);
        case GGML_OP_CONV_3D:
            return ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_SUM:
            return has_simdgroup_reduction && ggml_is_contiguous(op->src[0]);
        case GGML_OP_TRI:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CUMSUM:
        case GGML_OP_MEAN:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_L2_NORM:
            return has_simdgroup_reduction && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_COUNT_EQUAL:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_I32 &&
                op->src[1]->type == GGML_TYPE_I32 &&
                op->type == GGML_TYPE_I64;
        case GGML_OP_ARGMAX:
            return has_simdgroup_reduction;
        case GGML_OP_NORM:
            return has_simdgroup_reduction && (ggml_is_contiguous_rows(op->src[0]));
        case GGML_OP_RMS_NORM:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && (ggml_is_contiguous_rows(op->src[0]));
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return ggml_rope_get_truncate(op) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_IM2COL:
            return ggml_is_contiguous(op->src[1]) && op->src[1]->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16);
        case GGML_OP_CONV_2D:
            return ggml_is_contiguous(op->src[0]) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
        case GGML_OP_CONV_2D_DW:
            return op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F32);
        case GGML_OP_UPSCALE:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_ROLL:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_FLASH_ATTN_EXT:
            if (ggml_flash_attn_ext_has_bias(op)) {
                return false;
            }
            // K/V row lists (ggml_flash_attn_ext_rows): one list of cache rows per q slice
            if (op->src[5] != NULL) {
                const struct ggml_tensor * kv_rows = op->src[5];

                if (kv_rows->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(kv_rows) ||
                    kv_rows->ne[2] != 1 || kv_rows->ne[3] != 1 ||
                    kv_rows->ne[1] != op->src[0]->ne[3] ||
                    !op->src[3] || op->src[1]->ne[3] != 1 || op->src[2]->ne[3] != 1) {
                    return false;
                }

                // the non-vec kernels attend over a contiguous copy of the referenced rows:
                // - F16/BF16/F8_E4M3 K/V is gathered directly in the K/V cache type
                // - quantized K/V is first dequantized with kernel_flash_attn_ext_kv_*_f16
                // - other types keep attending to the whole cache (dense mask)
                switch (op->src[1]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                        break;
                    case GGML_TYPE_BF16:
                        if (!has_bfloat) {
                            return false;
                        }
                        break;
                    default:
                        return false;
                }

                // the row gather copies 4 values at a time
                if (op->src[2]->ne[0] % 4 != 0) {
                    return false;
                }
            }
            // for new head sizes, add checks here
            if (op->src[0]->ne[0] != 32 &&
                op->src[0]->ne[0] != 40 &&
                op->src[0]->ne[0] != 48 &&
                op->src[0]->ne[0] != 64 &&
                op->src[0]->ne[0] != 72 &&
                op->src[0]->ne[0] != 80 &&
                op->src[0]->ne[0] != 96 &&
                op->src[0]->ne[0] != 112 &&
                op->src[0]->ne[0] != 128 &&
                op->src[0]->ne[0] != 192 &&
                op->src[0]->ne[0] != 256 &&
                op->src[0]->ne[0] != 320 &&
                op->src[0]->ne[0] != 512 &&
                op->src[0]->ne[0] != 576) {
                return false;
            }
            // the kernels exist for K == V and for these K > V pairs only
            if (op->src[1]->ne[0] != op->src[2]->ne[0] &&
                !(op->src[1]->ne[0] ==  96 && op->src[2]->ne[0] ==  64) &&
                !(op->src[1]->ne[0] == 128 && op->src[2]->ne[0] ==  96) &&
                !(op->src[1]->ne[0] == 192 && op->src[2]->ne[0] == 128) &&
                !(op->src[1]->ne[0] == 320 && op->src[2]->ne[0] == 256) &&
                !(op->src[1]->ne[0] == 576 && op->src[2]->ne[0] == 512)) {
                return false;
            }
            if (op->src[1]->type != op->src[2]->type) {
                return false;
            }
            switch (op->src[1]->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                    break;
                case GGML_TYPE_F8_E4M3:
                    if (op->src[1]->ne[0] % 32 != 0 || op->src[2]->ne[0] % 32 != 0) {
                        return false;
                    }
                    break;
                case GGML_TYPE_BF16:
                    if (!has_bfloat) {
                        return false;
                    }
                    break;
                default:
                    return false;
            }
            return has_simdgroup_mm; // TODO: over-restricted for vec-kernels
        case GGML_OP_LIGHTNING_INDEXER:
            if (op->src[0]->ne[0] != OP_LIGHTNING_INDEXER_DK) {
                return false;
            }
            if (!has_simdgroup_mm ||
                op->src[0]->type != GGML_TYPE_F32 ||
                op->src[2]->type != GGML_TYPE_F32 ||
                op->src[3]->type != GGML_TYPE_F16 ||
                op->type         != GGML_TYPE_F32 ||
                !ggml_is_contiguous_rows(op->src[0]) ||
                !ggml_is_contiguous_rows(op->src[1]) ||
                !ggml_is_contiguous_rows(op->src[2]) ||
                !ggml_is_contiguous_rows(op->src[3])) {
                return false;
            }
            switch (op->src[1]->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_F8_E4M3:
                    return true;
                case GGML_TYPE_BF16:
                    return has_bfloat;
                default:
                    return false;
            }
        case GGML_OP_DSV4_HC_COMB:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                op->src[0]->ne[0] == 24 &&
                op->src[1]->ne[0] >= 3 &&
                op->src[2]->ne[0] == 24 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous_rows(op->src[2]);
        case GGML_OP_DSV4_HC_PRE:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]);
        case GGML_OP_DSV4_HC_POST:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                (op->src[3] == NULL || op->src[3]->type == GGML_TYPE_F32) &&
                op->type         == GGML_TYPE_F32 &&
                op->src[1]->ne[1] == 4 &&
                op->src[2]->ne[0] == 4 &&
                (op->src[3] == NULL || (op->src[3]->ne[0] == 4 && op->src[3]->ne[1] == 4)) &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous_rows(op->src[2]) &&
                (op->src[3] == NULL || ggml_is_contiguous_rows(op->src[3]));
        case GGML_OP_TOP_K_MASK:
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                op->src[0]->type == op->type &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                op->nb[0] == ggml_type_size(op->type) &&
                op->src[1]->type == GGML_TYPE_I32 &&
                (op->src[2] == NULL || op->src[2]->type == GGML_TYPE_F32) &&
                (op->src[3] == NULL || op->src[3]->type == GGML_TYPE_I32) &&
                (op->src[4] == NULL || op->src[4]->type == GGML_TYPE_I32);
        case GGML_OP_SSM_SCAN:
            return has_simdgroup_reduction;
        case GGML_OP_SSM_CONV:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && op->src[2]->ne[0] % 32 == 0;
        case GGML_OP_SOLVE_TRI:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!ggml_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            // the FWHT kernels read an F16 source directly; every other F16 src1 path
            // still goes through ggml_metal_supports_mul_mat_op
            if (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F16 &&
                ggml_metal_op_mul_mat_use_fwht(op, dev->props.max_theadgroup_memory_size)) {
                return has_simdgroup_reduction;
            }
            return ggml_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, true,
                    ggml_metal_op_mul_mat_use_mm(op, has_simdgroup_mm));
        case GGML_OP_MUL_MAT_ID:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!ggml_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            return ggml_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, false,
                    ggml_metal_op_mul_mat_id_use_mm(op, has_simdgroup_mm));
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            return ggml_metal_supports_cpy_type(op->src[0]->type, op->type);
        case GGML_OP_SET:
            return ggml_metal_supports_cpy_type(op->src[0]->type, op->type) &&
                   ggml_metal_supports_cpy_type(op->src[1]->type, op->type);
        case GGML_OP_GET_ROWS:
            return op->src[0]->type != GGML_TYPE_TQ1_0 &&
                   op->src[0]->type != GGML_TYPE_PTQ1_0;
        case GGML_OP_SET_ROWS:
            {
                if (op->src[0]->type == GGML_TYPE_F16) {
                    return op->type == GGML_TYPE_F16 ||
                        op->type == GGML_TYPE_F8_E4M3;
                }

                if (op->src[0]->type == GGML_TYPE_BF16) {
                    return op->type == GGML_TYPE_F8_E4M3;
                }

                if (op->src[0]->type != GGML_TYPE_F32) {
                    return false;
                }

                switch (op->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_TQ2_0:
                        return true;
                    default:
                        return false;
                };
            }
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return has_simdgroup_reduction;
        default:
            return false;
    }
}

const struct ggml_metal_device_props * ggml_metal_device_get_props(ggml_metal_device_t dev) {
    return &dev->props;
}

#if !GGML_METAL_EMBED_LIBRARY
static void ggml_metal_device_disable_tensor(ggml_metal_device_t dev) {
    dev->props.has_tensor = false;
}
#endif

struct ggml_metal_fusion_info * ggml_metal_device_get_fusion_info(ggml_metal_device_t dev) {
    return dev->finfo;
}

//
// device buffers
//

// max memory buffers that can be mapped to the device
#define GGML_METAL_MAX_BUFFERS 64

struct ggml_metal_buffer_wrapper {
    void   * data;
    size_t   size;

    id<MTLBuffer> metal;
    uint64_t      gpu_addr;
};

struct ggml_metal_buffer {
    void * all_data;
    size_t all_size;

    // if false, the Metal buffer data is allocated in private GPU memory and is not shared with the host
    bool is_shared;
    bool owned;

    // multiple buffers are used only to avoid the maximum buffer size limitation when using mmap
    int n_buffers;
    struct ggml_metal_buffer_wrapper buffers[GGML_METAL_MAX_BUFFERS];

    bool use_residency_sets;

    id<MTLResidencySet> rset;

    // pointers to global device
    ggml_metal_device_t dev;
};

static void ggml_metal_log_allocated_size(id<MTLDevice> device, size_t size_aligned) {
#ifndef GGML_METAL_NDEBUG
    GGML_LOG_DEBUG("%s: allocated buffer, size = %8.2f MiB, (%8.2f / %8.2f)\n",
            __func__,
            size_aligned / 1024.0 / 1024.0,
            device.currentAllocatedSize / 1024.0 / 1024.0,
            device.recommendedMaxWorkingSetSize / 1024.0 / 1024.0);

    if (device.currentAllocatedSize > device.recommendedMaxWorkingSetSize) {
        GGML_LOG_WARN("%s: warning: current allocated size is greater than the recommended max working set size\n", __func__);
    }
#endif
    GGML_UNUSED(device);
    GGML_UNUSED(size_aligned);
}

// register buffer allocations in the device's unified Metal 4 residency set
static bool ggml_metal_buffer_rset_init(ggml_metal_buffer_t buf) {
    buf->rset = nil;

    if (buf->dev->mtl_rset) {
        os_unfair_lock_lock(&buf->dev->rset_lock);
        for (int i = 0; i < buf->n_buffers; i++) {
            if (buf->buffers[i].metal) {
                buf->buffers[i].gpu_addr = buf->buffers[i].metal.gpuAddress;
                [buf->dev->mtl_rset addAllocation:buf->buffers[i].metal];
            }
        }
        [buf->dev->mtl_rset commit];
        os_unfair_lock_unlock(&buf->dev->rset_lock);
    }

    return true;
}

// unregister buffer allocations from the device's unified Metal 4 residency set
static void ggml_metal_buffer_rset_free(ggml_metal_buffer_t buf) {
    if (buf->dev->mtl_rset) {
        os_unfair_lock_lock(&buf->dev->rset_lock);
        for (int i = 0; i < buf->n_buffers; i++) {
            if (buf->buffers[i].metal) {
                [buf->dev->mtl_rset removeAllocation:buf->buffers[i].metal];
            }
        }
        [buf->dev->mtl_rset commit];
        os_unfair_lock_unlock(&buf->dev->rset_lock);
    }
}

static void * ggml_metal_host_malloc(size_t n) {
    void * data = NULL;

    kern_return_t err = vm_allocate((vm_map_t) mach_task_self(), (void *) &data, n, VM_FLAGS_ANYWHERE);
    if (err != KERN_SUCCESS) {
        GGML_LOG_ERROR("%s: error: vm_allocate failed\n", __func__);
        return NULL;
    }

    return data;
}

ggml_metal_buffer_t ggml_metal_buffer_init(ggml_metal_device_t dev, size_t size, bool shared) {
    ggml_metal_buffer_t res = calloc(1, sizeof(struct ggml_metal_buffer));

    res->dev = dev;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    shared = shared && props_dev->use_shared_buffers;

    // allocate shared buffer if the device supports it and it is required by the buffer type
    if (shared) {
        res->all_data = ggml_metal_host_malloc(size_aligned);
        res->is_shared = true;
    } else {
        // use virtual address
        res->all_data = (void *) atomic_fetch_add_explicit(&dev->addr_virt, size_aligned, memory_order_relaxed);
        res->is_shared = false;
    }
    res->all_size = size_aligned;

    res->owned = true;

    res->n_buffers = 1;

    if (res->all_data != NULL) {
        res->buffers[0].size  = size;
        res->buffers[0].metal = nil;

        if (size_aligned > 0) {
            if (props_dev->use_shared_buffers && shared) {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:res->all_data
                                                                  length:size_aligned
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
            } else {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithLength:size_aligned options:MTLResourceStorageModePrivate];
            }
        }

        res->buffers[0].data = res->all_data;
    }

    if (size_aligned > 0 && (res->all_data == NULL || res->buffers[0].metal == nil)) {
        GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
        free(res);
        return NULL;
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!ggml_metal_buffer_rset_init(res)) {
        GGML_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        free(res);
        return NULL;
    }

    ggml_metal_device_rsets_add(dev, res->rset);

    //ggml_metal_log_allocated_size(device, size_aligned);

    return res;
}

ggml_metal_buffer_t ggml_metal_buffer_map(ggml_metal_device_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    ggml_metal_buffer_t res = calloc(1, sizeof(struct ggml_metal_buffer));

    res->dev = dev;

    res->all_data = ptr;
    res->all_size = size;

    res->is_shared = true;
    res->owned = false;

    res->n_buffers = 0;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    // page-align the data ptr
    {
        const uintptr_t offs = (uintptr_t) ptr % size_page;
        ptr  = (void *) ((char *) ptr - offs);
        size += offs;
    }

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    // the buffer fits into the max buffer size allowed by the device
    if (size_aligned <= props_dev->max_buffer_size) {
        res->buffers[res->n_buffers].data  = ptr;
        res->buffers[res->n_buffers].size  = size;
        res->buffers[res->n_buffers].metal = nil;

        if (size_aligned > 0) {
            res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:ptr length:size_aligned options:MTLResourceStorageModeShared deallocator:nil];

            if (res->buffers[res->n_buffers].metal == nil) {
                GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
                free(res);
                return NULL;
            }
        }

        ggml_metal_log_allocated_size(res->dev->mtl_device, size_aligned);

        ++res->n_buffers;
    } else {
        // this overlap between the views will guarantee that the tensor with the maximum size will fully fit into
        // one of the views
        const size_t size_ovlp = ((max_tensor_size + size_page - 1) / size_page + 1) * size_page; // round-up 2 pages just in case
        const size_t size_step = props_dev->max_buffer_size - size_ovlp;
        const size_t size_view = props_dev->max_buffer_size;

        for (size_t i = 0; i < size; i += size_step) {
            const size_t size_step_aligned = (i + size_view <= size) ? size_view : (size_aligned - i);

            res->buffers[res->n_buffers].data  = (void *) ((uint8_t *) ptr + i);
            res->buffers[res->n_buffers].size  = size_step_aligned;
            res->buffers[res->n_buffers].metal = nil;

            if (size_step_aligned > 0) {
                res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:(void *) ((uint8_t *) ptr + i) length:size_step_aligned options:MTLResourceStorageModeShared deallocator:nil];

                if (res->buffers[res->n_buffers].metal == nil) {
                    GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_step_aligned / 1024.0 / 1024.0);
                    free(res);
                    return NULL;
                }
            }

            ggml_metal_log_allocated_size(res->dev->mtl_device, size_step_aligned);

            if (i + size_step < size) {
                GGML_LOG_INFO("\n");
            }

            ++res->n_buffers;
        }
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!ggml_metal_buffer_rset_init(res)) {
        GGML_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        free(res);
        return NULL;
    }

    ggml_metal_device_rsets_add(dev, res->rset);

    return res;
}

void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {
    @autoreleasepool {
        ggml_metal_device_rsets_rm(buf->dev, buf->rset);

        ggml_metal_buffer_rset_free(buf);

        for (int i = 0; i < buf->n_buffers; i++) {
            [buf->buffers[i].metal release];
        }
    }

    if (buf->is_shared && buf->owned) {
        vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)buf->all_data, buf->all_size);
    }

    free(buf);
}

void * ggml_metal_buffer_get_base(ggml_metal_buffer_t buf) {
    return buf->all_data;
}

bool ggml_metal_buffer_is_shared(ggml_metal_buffer_t buf) {
    return buf->is_shared;
}

void ggml_metal_buffer_memset_tensor(ggml_metal_buffer_t buf, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (buf->is_shared) {
        memset((char *) tensor->data + offset, value, size);
        return;
    }

    @autoreleasepool {
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf->dev);
        ggml_metal_cmd_buf_blit_fill(cmd_buf, bid_dst.metal, bid_dst.offs, size, value);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);
    }
}

void ggml_metal_buffer_set_tensor(ggml_metal_buffer_t buf, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    @autoreleasepool {
        void * data_ptr = (void *)(uintptr_t) data;
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_src);
        ggml_metal_device_rset_add_alloc(buf->dev, buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf->dev);
        ggml_metal_cmd_buf_blit_copy(cmd_buf, buf_src, 0, bid_dst.metal, bid_dst.offs, size);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);

        ggml_metal_device_rset_rm_alloc(buf->dev, buf_src);
        [buf_src release];
    }
}

void ggml_metal_buffer_get_tensor(ggml_metal_buffer_t buf, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy(data, (const char *) tensor->data + offset, size);
        return;
    }

    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(buf, tensor);
        bid_src.offs += offset;

        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:data
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_dst);
        ggml_metal_device_rset_add_alloc(buf->dev, buf_dst);

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf->dev);
        ggml_metal_cmd_buf_blit_copy(cmd_buf, bid_src.metal, bid_src.offs, buf_dst, 0, size);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);

        ggml_metal_device_rset_rm_alloc(buf->dev, buf_dst);
        [buf_dst release];
    }
}

static bool ggml_metal_buffer_data_span(const void * const * data, const size_t * sizes, size_t n_tensors, uintptr_t * min_data, uintptr_t * max_data) {
    bool found = false;

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }

        const uintptr_t start = (uintptr_t) data[i];
        const uintptr_t end   = start + sizes[i];
        if (!found) {
            *min_data = start;
            *max_data = end;
            found = true;
        } else {
            if (start < *min_data) {
                *min_data = start;
            }
            if (end > *max_data) {
                *max_data = end;
            }
        }
    }

    return found;
}

void ggml_metal_buffer_set_tensor_n(ggml_metal_buffer_t buf, struct ggml_tensor * const * tensors, const void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!ggml_metal_buffer_data_span(data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        void * data_ptr = (void *) min_data;
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_src);
        ggml_metal_device_rset_add_alloc(buf->dev, buf_src);

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf->dev);

        {
            id<MTL4ComputeCommandEncoder> encoder = [cmd_buf->obj computeCommandEncoder];

            [encoder barrierAfterQueueStages:GGML_METAL_ALL_STAGES
                                beforeStages:MTLStageBlit
                           visibilityOptions:MTL4VisibilityOptionDevice];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                ggml_backend_buffer_t tensor_buf_ggml = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                ggml_metal_buffer_t tensor_buf = (ggml_metal_buffer_t) tensor_buf_ggml->context;
                struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_dst.offs += offsets[i];

                [encoder copyFromBuffer:buf_src
                           sourceOffset:(uintptr_t) data[i] - min_data
                               toBuffer:(id<MTLBuffer>) bid_dst.metal
                      destinationOffset:bid_dst.offs
                                   size:sizes[i]];
            }

            [encoder barrierAfterStages:MTLStageBlit
                      beforeQueueStages:GGML_METAL_ALL_STAGES
                      visibilityOptions:MTL4VisibilityOptionDevice];

            [encoder endEncoding];
        }

        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);

        ggml_metal_device_rset_rm_alloc(buf->dev, buf_src);
        [buf_src release];
    }
}

void ggml_metal_buffer_get_tensor_n(ggml_metal_buffer_t buf, const struct ggml_tensor * const * tensors, void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy(data[i], (const char *) tensors[i]->data + offsets[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!ggml_metal_buffer_data_span((const void * const *) data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:(void *) min_data
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_dst);
        ggml_metal_device_rset_add_alloc(buf->dev, buf_dst);

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf->dev);

        {
            id<MTL4ComputeCommandEncoder> encoder = [cmd_buf->obj computeCommandEncoder];

            [encoder barrierAfterQueueStages:GGML_METAL_ALL_STAGES
                                beforeStages:MTLStageBlit
                           visibilityOptions:MTL4VisibilityOptionDevice];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                ggml_backend_buffer_t tensor_buf_ggml = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                ggml_metal_buffer_t tensor_buf = (ggml_metal_buffer_t) tensor_buf_ggml->context;
                struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_src.offs += offsets[i];

                [encoder copyFromBuffer:(id<MTLBuffer>) bid_src.metal
                           sourceOffset:bid_src.offs
                               toBuffer:buf_dst
                      destinationOffset:(uintptr_t) data[i] - min_data
                                   size:sizes[i]];
            }

            [encoder barrierAfterStages:MTLStageBlit
                      beforeQueueStages:GGML_METAL_ALL_STAGES
                      visibilityOptions:MTL4VisibilityOptionDevice];

            [encoder endEncoding];
        }

        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);

        ggml_metal_device_rset_rm_alloc(buf->dev, buf_dst);
        [buf_dst release];
    }
}

bool ggml_metal_buffer_cpy_tensor(ggml_metal_buffer_t buf_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t)src->buffer->context;

    const size_t size = ggml_nbytes(src);

    // if both buffers are shared, we can use memcpy directly
    if (buf_dst->is_shared && buf_src->is_shared) {
        memcpy(dst->data, src->data, size);
        return true;
    }

    // for private buffers, use Metal 4 unified compute/blit encoder
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(buf_src, src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf_dst, dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf_dst->dev);
        ggml_metal_cmd_buf_blit_copy(cmd_buf, bid_src.metal, bid_src.offs, bid_dst.metal, bid_dst.offs, size);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf_dst->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);
    }

    return true;
}

bool ggml_metal_buffer_cpy_tensor_n(ggml_metal_buffer_t buf_dst, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return true;
    }

    bool all_shared = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t) src_buf->context;
        if (!buf_dst->is_shared || !buf_src->is_shared) {
            all_shared = false;
            break;
        }
    }

    if (all_shared) {
        for (size_t i = 0; i < n_tensors; ++i) {
            memcpy(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]));
        }
        return true;
    }

    // for private buffers, use Metal 4 unified compute/blit encoder
    @autoreleasepool {
        struct ggml_metal_buffer_id * bid_srcs = malloc(n_tensors * sizeof(struct ggml_metal_buffer_id));
        struct ggml_metal_buffer_id * bid_dsts = malloc(n_tensors * sizeof(struct ggml_metal_buffer_id));

        for (size_t i = 0; i < n_tensors; ++i) {
            ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
            ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
            ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t) src_buf->context;
            ggml_metal_buffer_t buf_dst_i = (ggml_metal_buffer_t) dst_buf->context;
            bid_srcs[i] = ggml_metal_buffer_get_id(buf_src, srcs[i]);
            bid_dsts[i] = ggml_metal_buffer_get_id(buf_dst_i, dsts[i]);

            if (bid_srcs[i].metal == nil || bid_dsts[i].metal == nil) {
                free(bid_srcs);
                free(bid_dsts);
                return false;
            }
        }

        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf_dst->dev);

        {
            id<MTL4ComputeCommandEncoder> encoder = [cmd_buf->obj computeCommandEncoder];

            [encoder barrierAfterQueueStages:GGML_METAL_ALL_STAGES
                                beforeStages:MTLStageBlit
                           visibilityOptions:MTL4VisibilityOptionDevice];

            for (size_t i = 0; i < n_tensors; ++i) {
                [encoder copyFromBuffer:(id<MTLBuffer>) bid_srcs[i].metal
                           sourceOffset:bid_srcs[i].offs
                               toBuffer:(id<MTLBuffer>) bid_dsts[i].metal
                      destinationOffset:bid_dsts[i].offs
                                   size:ggml_nbytes(srcs[i])];
            }

            [encoder barrierAfterStages:MTLStageBlit
                      beforeQueueStages:GGML_METAL_ALL_STAGES
                      visibilityOptions:MTL4VisibilityOptionDevice];

            [encoder endEncoding];
        }

        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf_dst->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);

        free(bid_srcs);
        free(bid_dsts);
    }

    return true;
}

void ggml_metal_buffer_clear(ggml_metal_buffer_t buf, uint8_t value) {
    if (buf->is_shared) {
        memset(buf->all_data, value, buf->all_size);
        return;
    }

    @autoreleasepool {
        ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_init(buf->dev);
        ggml_metal_cmd_buf_blit_fill(cmd_buf, buf->buffers[0].metal, 0, buf->buffers[0].size, value);
        ggml_metal_cmd_buf_end(cmd_buf);
        ggml_metal_cmd_buf_commit(buf->dev, cmd_buf, true);
        ggml_metal_cmd_buf_wait(cmd_buf);
        ggml_metal_cmd_buf_free(cmd_buf);
    }
}

struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {
    struct ggml_metal_buffer_id res = { nil, 0, 0 };

    const int64_t tsize = ggml_nbytes(t);

    // find the view that contains the tensor fully
    for (int i = 0; i < buf->n_buffers; ++i) {
        const int64_t ioffs = (int64_t) t->data - (int64_t) buf->buffers[i].data;

        if (ioffs >= 0 && ioffs + tsize <= (int64_t) buf->buffers[i].size) {
            res.metal    = buf->buffers[i].metal;
            res.offs     = (size_t) ioffs;
            res.gpu_addr = buf->buffers[i].gpu_addr;

            return res;
        }
    }

    GGML_LOG_ERROR("%s: error: tensor '%s' buffer is nil\n", __func__, t->name);

    return res;
}
