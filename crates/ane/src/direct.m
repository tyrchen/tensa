// Direct AppleNeuralEngine.framework (_ANEInMemoryModel) wrapper for resident,
// zero-recompile multi-procedure execution and zero-copy IOSurface/Metal sharing on Apple Silicon.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const unsigned int kDefaultQoS = 21; // QOS_CLASS_USER_INITIATED

static Class gDescCls = Nil;
static Class gModelCls = Nil;
static Class gSurfCls = Nil;
static Class gReqCls = Nil;
static Class gClientCls = Nil;
static dispatch_once_t gInitOnce;

static double now_ms(void) {
    return NSProcessInfo.processInfo.systemUptime * 1000.0;
}

static void write_err(uint8_t *buf, const char *msg) {
    if (!buf) return;
    size_t n = strlen(msg);
    if (n > 511) n = 511;
    memcpy(buf, msg, n);
    buf[n] = '\0';
}

static int ensure_classes(uint8_t *err_buf) {
    dispatch_once(&gInitOnce, ^{
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        gDescCls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        gModelCls = NSClassFromString(@"_ANEInMemoryModel");
        gSurfCls = NSClassFromString(@"_ANEIOSurfaceObject");
        gReqCls = NSClassFromString(@"_ANERequest");
        gClientCls = NSClassFromString(@"_ANEClient");
    });
    if (!gDescCls || !gModelCls || !gSurfCls || !gReqCls || !gClientCls) {
        write_err(err_buf, "AppleNeuralEngine private classes unavailable");
        return 0;
    }
    return 1;
}

int32_t tensa_direct_is_available(void) {
    @autoreleasepool {
        return ensure_classes(NULL) ? 1 : 0;
    }
}

static BOOL link_or_copy(NSFileManager *fm, NSString *src, NSString *dst, NSError **err) {
    [fm removeItemAtPath:dst error:nil];
    if (link(src.fileSystemRepresentation, dst.fileSystemRepresentation) == 0) {
        return YES;
    }
    return [fm copyItemAtPath:src toPath:dst error:err];
}

typedef struct {
    void *client; // retained _ANEClient
} tensa_direct_client_t;

typedef struct {
    void *model; // retained _ANEInMemoryModel
    void *inner; // retained _ANEModel ([model model])
    void *td;    // retained NSString* (temp bundle dir)
    uint32_t owns_td;
} tensa_direct_model_t;

typedef struct {
    IOSurfaceRef surf;
    void *obj; // retained _ANEIOSurfaceObject
    size_t bytes;
} tensa_direct_surf_t;

typedef struct {
    void *model; // retained _ANEInMemoryModel
    void *inner; // retained _ANEModel
    void *req;   // retained _ANERequest
    void *in_obj;
    void *out_obj;
    uint32_t mapped;
} tensa_direct_req_t;

void *tensa_direct_client_new(uint8_t *err_buf) {
    @autoreleasepool {
        if (!ensure_classes(err_buf)) return NULL;
        id cli = [[gClientCls alloc] init];
        if (!cli) {
            cli = ((id (*)(id, SEL))objc_msgSend)(gClientCls, sel_registerName("sharedConnection"));
        }
        if (!cli) {
            write_err(err_buf, "failed to allocate _ANEClient");
            return NULL;
        }
        tensa_direct_client_t *out = calloc(1, sizeof(tensa_direct_client_t));
        if (!out) {
            write_err(err_buf, "oom");
            return NULL;
        }
        out->client = (__bridge_retained void *)cli;
        return out;
    }
}

void tensa_direct_client_free(void *ptr) {
    if (!ptr) return;
    @autoreleasepool {
        tensa_direct_client_t *c = (tensa_direct_client_t *)ptr;
        id cli = (__bridge_transfer id)c->client;
        (void)cli;
        free(c);
    }
}

void *tensa_direct_surf_new(size_t bytes, uint8_t *err_buf) {
    @autoreleasepool {
        if (!ensure_classes(err_buf)) return NULL;
        size_t aligned = ((bytes + 63) / 64) * 64;
        if (aligned == 0) aligned = 64;
        long page_raw = sysconf(_SC_PAGESIZE);
        size_t page_sz = page_raw > 0 ? (size_t)page_raw : 16384;
        size_t alloc_size = ((aligned + page_sz - 1) / page_sz) * page_sz;
        IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth: @(aligned),
            (id)kIOSurfaceHeight: @1,
            (id)kIOSurfaceBytesPerElement: @1,
            (id)kIOSurfaceBytesPerRow: @(aligned),
            (id)kIOSurfaceAllocSize: @(alloc_size),
            (id)kIOSurfacePixelFormat: @0,
        });
        if (!s) {
            write_err(err_buf, "IOSurfaceCreate failed");
            return NULL;
        }
        id obj = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)(
            gSurfCls, sel_registerName("objectWithIOSurface:"), s);
        if (!obj) {
            CFRelease(s);
            write_err(err_buf, "_ANEIOSurfaceObject creation failed");
            return NULL;
        }
        tensa_direct_surf_t *out = calloc(1, sizeof(tensa_direct_surf_t));
        if (!out) {
            CFRelease(s);
            write_err(err_buf, "oom");
            return NULL;
        }
        out->surf = s;
        out->obj = (__bridge_retained void *)obj;
        out->bytes = bytes;
        return out;
    }
}

int32_t tensa_direct_surf_write(void *ptr, const uint8_t *src, size_t len) {
    if (!ptr || !src) return 0;
    tensa_direct_surf_t *s = (tensa_direct_surf_t *)ptr;
    if (len != s->bytes) return 0;
    if (IOSurfaceLock(s->surf, 0, NULL) != kIOReturnSuccess) return 0;
    void *base = IOSurfaceGetBaseAddress(s->surf);
    if (base) memcpy(base, src, len);
    IOSurfaceUnlock(s->surf, 0, NULL);
    return base ? 1 : 0;
}

int32_t tensa_direct_surf_read(const void *ptr, uint8_t *dst, size_t len) {
    if (!ptr || !dst) return 0;
    const tensa_direct_surf_t *s = (const tensa_direct_surf_t *)ptr;
    if (len != s->bytes) return 0;
    if (IOSurfaceLock(s->surf, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) return 0;
    const void *base = IOSurfaceGetBaseAddress(s->surf);
    if (base) memcpy(dst, base, len);
    IOSurfaceUnlock(s->surf, kIOSurfaceLockReadOnly, NULL);
    return base ? 1 : 0;
}

void *tensa_direct_surf_lock(void *ptr, int32_t readonly) {
    if (!ptr) return NULL;
    tensa_direct_surf_t *s = (tensa_direct_surf_t *)ptr;
    IOSurfaceLockOptions opts = readonly ? kIOSurfaceLockReadOnly : 0;
    if (IOSurfaceLock(s->surf, opts, NULL) != kIOReturnSuccess) return NULL;
    void *base = IOSurfaceGetBaseAddress(s->surf);
    if (!base) {
        IOSurfaceUnlock(s->surf, opts, NULL);
        return NULL;
    }
    return base;
}

void tensa_direct_surf_unlock(void *ptr, int32_t readonly) {
    if (!ptr) return;
    tensa_direct_surf_t *s = (tensa_direct_surf_t *)ptr;
    IOSurfaceLockOptions opts = readonly ? kIOSurfaceLockReadOnly : 0;
    IOSurfaceUnlock(s->surf, opts, NULL);
}

uintptr_t tensa_direct_surf_base_addr(const void *ptr) {
    if (!ptr) return 0;
    const tensa_direct_surf_t *s = (const tensa_direct_surf_t *)ptr;
    return (uintptr_t)IOSurfaceGetBaseAddress(s->surf);
}

void *tensa_direct_surf_wrap_mtl_buffer(
    const void *surf_ptr,
    const void *mtl_device_ptr,
    uint8_t *err_buf
) {
    @autoreleasepool {
        if (!surf_ptr || !mtl_device_ptr) {
            write_err(err_buf, "null argument to tensa_direct_surf_wrap_mtl_buffer");
            return NULL;
        }
        const tensa_direct_surf_t *s = (const tensa_direct_surf_t *)surf_ptr;
        long page_raw = sysconf(_SC_PAGESIZE);
        size_t page_sz = page_raw > 0 ? (size_t)page_raw : 16384;
        void *base = IOSurfaceGetBaseAddress(s->surf);
        size_t alloc_size = IOSurfaceGetAllocSize(s->surf);
        if (!base) {
            write_err(err_buf, "IOSurfaceGetBaseAddress returned NULL");
            return NULL;
        }
        if (((uintptr_t)base % page_sz) != 0) {
            write_err(err_buf, "IOSurface base address is not page-aligned");
            return NULL;
        }
        if (alloc_size < s->bytes || (alloc_size % page_sz) != 0) {
            write_err(err_buf, "IOSurface alloc size is not page-aligned or too small");
            return NULL;
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device_ptr;
        IOSurfaceRef retained = s->surf;
        CFRetain(retained);
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:base
                                                   length:alloc_size
                                                  options:MTLResourceStorageModeShared
                                              deallocator:^(void *pointer, NSUInteger length) {
                                                  (void)pointer;
                                                  (void)length;
                                                  CFRelease(retained);
                                              }];
        if (!buf) {
            CFRelease(retained);
            write_err(err_buf, "MTLDevice newBufferWithBytesNoCopy failed on IOSurface");
            return NULL;
        }
        if (buf.contents != base) {
            write_err(err_buf, "MTLBuffer contents pointer does not match IOSurface base");
            return NULL;
        }
        return (__bridge_retained void *)buf;
    }
}

void tensa_direct_surf_free(void *ptr) {
    if (!ptr) return;
    @autoreleasepool {
        tensa_direct_surf_t *s = (tensa_direct_surf_t *)ptr;
        id obj = (__bridge_transfer id)s->obj;
        (void)obj;
        if (s->surf) CFRelease(s->surf);
        free(s);
    }
}

static BOOL populate_td_from_cache(NSFileManager *fm, NSString *cache_dir, NSString *td, NSError **err) {
    [fm removeItemAtPath:td error:nil];
    if (![fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
       withIntermediateDirectories:YES
                        attributes:nil
                             error:err]) {
        return NO;
    }
    NSArray<NSString *> *req_files = @[@"model.mil", @"net.plist"];
    for (NSString *rel in req_files) {
        NSString *src = [cache_dir stringByAppendingPathComponent:rel];
        if (![fm fileExistsAtPath:src]) return NO;
        NSString *dst = [td stringByAppendingPathComponent:rel];
        if (!link_or_copy(fm, src, dst, err)) return NO;
    }
    NSArray<NSString *> *opt_files = @[@"data", @"weights/w.bin"];
    for (NSString *rel in opt_files) {
        NSString *src = [cache_dir stringByAppendingPathComponent:rel];
        if ([fm fileExistsAtPath:src]) {
            NSString *dst = [td stringByAppendingPathComponent:rel];
            if (!link_or_copy(fm, src, dst, err)) return NO;
        }
    }
    return YES;
}

static BOOL save_td_to_cache(NSFileManager *fm, NSString *td, NSString *cache_dir, NSString *hex, NSError **err) {
    if (![fm createDirectoryAtPath:[cache_dir stringByAppendingPathComponent:@"weights"]
       withIntermediateDirectories:YES
                        attributes:nil
                             error:err]) {
        return NO;
    }
    NSArray<NSString *> *req_files = @[@"model.mil", @"net.plist"];
    for (NSString *rel in req_files) {
        NSString *src = [td stringByAppendingPathComponent:rel];
        if (![fm fileExistsAtPath:src]) return NO;
        NSString *dst = [cache_dir stringByAppendingPathComponent:rel];
        if (!link_or_copy(fm, src, dst, err)) return NO;
    }
    NSString *mil_dst = [cache_dir stringByAppendingPathComponent:@"model.mil"];
    NSString *plist_dst = [cache_dir stringByAppendingPathComponent:@"net.plist"];
    if ([fm contentsEqualAtPath:mil_dst andPath:plist_dst]) {
        [fm removeItemAtPath:plist_dst error:nil];
        link(mil_dst.fileSystemRepresentation, plist_dst.fileSystemRepresentation);
    }
    NSString *w_src = [td stringByAppendingPathComponent:@"weights/w.bin"];
    NSString *d_src = [td stringByAppendingPathComponent:@"data"];
    NSString *w_dst = [cache_dir stringByAppendingPathComponent:@"weights/w.bin"];
    NSString *d_dst = [cache_dir stringByAppendingPathComponent:@"data"];
    BOOL has_w = [fm fileExistsAtPath:w_src];
    BOOL has_d = [fm fileExistsAtPath:d_src];
    if (has_w) {
        if (!link_or_copy(fm, w_src, w_dst, err)) return NO;
    }
    if (has_d) {
        if (has_w && [fm contentsEqualAtPath:w_src andPath:d_src]) {
            [fm removeItemAtPath:d_dst error:nil];
            link(w_dst.fileSystemRepresentation, d_dst.fileSystemRepresentation);
        } else {
            if (!link_or_copy(fm, d_src, d_dst, err)) return NO;
        }
    }
    if (![hex writeToFile:[cache_dir stringByAppendingPathComponent:@"hex.txt"]
               atomically:YES
                 encoding:NSUTF8StringEncoding
                    error:err]) {
        return NO;
    }
    return [@"ok\n" writeToFile:[cache_dir stringByAppendingPathComponent:@"ready"]
                     atomically:YES
                       encoding:NSUTF8StringEncoding
                          error:err];
}

// Try loading an already-compiled model bundle from cache_dir (zero compileWithQoS:).
void *tensa_direct_model_try_load_cached(
    const char *cache_dir_c,
    double *load_ms_out,
    uint8_t *err_buf
) {
    @autoreleasepool {
        if (!ensure_classes(err_buf)) return NULL;
        if (!cache_dir_c) {
            write_err(err_buf, "null cache_dir");
            return NULL;
        }
        NSFileManager *fm = [[NSFileManager alloc] init];
        NSString *cache_dir = [NSString stringWithUTF8String:cache_dir_c];
        NSString *ready = [cache_dir stringByAppendingPathComponent:@"ready"];
        if (![fm fileExistsAtPath:ready]) return NULL;

        NSString *hex = [[NSString stringWithContentsOfFile:[cache_dir stringByAppendingPathComponent:@"hex.txt"]
                                                  encoding:NSUTF8StringEncoding
                                                     error:nil]
            stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
        NSData *milData = [NSData dataWithContentsOfFile:[cache_dir stringByAppendingPathComponent:@"model.mil"]];
        NSString *wpath = [cache_dir stringByAppendingPathComponent:@"weights/w.bin"];
        NSData *wData = [fm fileExistsAtPath:wpath]
            ? [NSData dataWithContentsOfFile:wpath options:NSDataReadingMappedIfSafe error:nil]
            : nil;
        if (!hex.length || !milData.length) return NULL;

        NSDictionary *weights = wData.length
            ? @{@"@model_path/weights/w.bin": @{@"offset": @0, @"data": wData}}
            : @{};
        id desc = ((id (*)(id, SEL, id, id, id))objc_msgSend)(
            gDescCls, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, weights, nil);
        if (!desc) return NULL;
        id model = ((id (*)(id, SEL, id))objc_msgSend)(
            gModelCls, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!model) return NULL;
        NSString *actual_hex = ((id (*)(id, SEL))objc_msgSend)(model, sel_registerName("hexStringIdentifier"));
        if (![actual_hex isEqualToString:hex]) return NULL;

        NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSError *err = nil;
        if (!populate_td_from_cache(fm, cache_dir, td, &err)) {
            [fm removeItemAtPath:td error:nil];
            return NULL;
        }
        err = nil;
        double t0 = now_ms();
        BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, sel_registerName("loadWithQoS:options:error:"), kDefaultQoS, @{}, &err);
        if (load_ms_out) *load_ms_out = now_ms() - t0;
        if (!ok || err) {
            [fm removeItemAtPath:td error:nil];
            if (err) write_err(err_buf, err.description.UTF8String);
            return NULL;
        }
        id inner = ((id (*)(id, SEL))objc_msgSend)(model, sel_registerName("model"));
        tensa_direct_model_t *out = calloc(1, sizeof(tensa_direct_model_t));
        if (!out) {
            [fm removeItemAtPath:td error:nil];
            write_err(err_buf, "oom");
            return NULL;
        }
        out->model = (__bridge_retained void *)model;
        out->inner = inner ? (__bridge_retained void *)inner : NULL;
        out->td = (__bridge_retained void *)td;
        out->owns_td = 1;
        return out;
    }
}

void *tensa_direct_model_compile_and_load(
    const char *cache_dir_c,
    const uint8_t *mil_ptr,
    size_t mil_len,
    const uint8_t *weights_ptr,
    size_t weights_len,
    double *compile_ms_out,
    double *load_ms_out,
    uint8_t *err_buf
) {
    @autoreleasepool {
        if (!ensure_classes(err_buf)) return NULL;
        NSData *milData = [NSData dataWithBytes:mil_ptr length:mil_len];
        NSData *wData = (weights_ptr && weights_len > 0)
            ? [NSData dataWithBytes:weights_ptr length:weights_len]
            : nil;
        NSDictionary *weights = wData
            ? @{@"@model_path/weights/w.bin": @{@"offset": @0, @"data": wData}}
            : @{};
        id desc = ((id (*)(id, SEL, id, id, id))objc_msgSend)(
            gDescCls, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, weights, nil);
        if (!desc) {
            write_err(err_buf, "_ANEInMemoryModelDescriptor creation failed");
            return NULL;
        }
        id model = ((id (*)(id, SEL, id))objc_msgSend)(
            gModelCls, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!model) {
            write_err(err_buf, "_ANEInMemoryModel creation failed");
            return NULL;
        }
        NSString *hex = ((id (*)(id, SEL))objc_msgSend)(model, sel_registerName("hexStringIdentifier"));
        NSFileManager *fm = [[NSFileManager alloc] init];
        NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSError *err = nil;
        [fm removeItemAtPath:td error:nil];
        if (![fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
           withIntermediateDirectories:YES
                            attributes:nil
                                 error:&err]) {
            write_err(err_buf, err ? err.description.UTF8String : "mkdir td failed");
            return NULL;
        }
        if (![milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES]) {
            [fm removeItemAtPath:td error:nil];
            write_err(err_buf, "write model.mil failed");
            return NULL;
        }
        if (wData) {
            if (![wData writeToFile:[td stringByAppendingPathComponent:@"weights/w.bin"] atomically:YES]) {
                [fm removeItemAtPath:td error:nil];
                write_err(err_buf, "write weights/w.bin failed");
                return NULL;
            }
        }
        double t0 = now_ms();
        BOOL ok_c = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, sel_registerName("compileWithQoS:options:error:"), kDefaultQoS, @{}, &err);
        if (compile_ms_out) *compile_ms_out = now_ms() - t0;
        if (!ok_c || err) {
            write_err(err_buf, err ? err.description.UTF8String : "compileWithQoS failed");
            [fm removeItemAtPath:td error:nil];
            return NULL;
        }
        err = nil;
        double t1 = now_ms();
        BOOL ok_l = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            model, sel_registerName("loadWithQoS:options:error:"), kDefaultQoS, @{}, &err);
        if (load_ms_out) *load_ms_out = now_ms() - t1;
        if (!ok_l || err) {
            write_err(err_buf, err ? err.description.UTF8String : "loadWithQoS failed");
            [fm removeItemAtPath:td error:nil];
            return NULL;
        }
        if (cache_dir_c && cache_dir_c[0] != '\0') {
            NSString *cache_dir = [NSString stringWithUTF8String:cache_dir_c];
            NSError *cerr = nil;
            save_td_to_cache(fm, td, cache_dir, hex, &cerr);
        } else {
            // Uncached mode: remove temp bundle immediately after loadWithQoS:.
            [fm removeItemAtPath:td error:nil];
            td = nil;
        }
        id inner = ((id (*)(id, SEL))objc_msgSend)(model, sel_registerName("model"));
        tensa_direct_model_t *out = calloc(1, sizeof(tensa_direct_model_t));
        if (!out) {
            if (td) [fm removeItemAtPath:td error:nil];
            write_err(err_buf, "oom");
            return NULL;
        }
        out->model = (__bridge_retained void *)model;
        out->inner = inner ? (__bridge_retained void *)inner : NULL;
        out->td = td ? (__bridge_retained void *)td : NULL;
        out->owns_td = td ? 1 : 0;
        return out;
    }
}

void tensa_direct_model_free(void *ptr) {
    if (!ptr) return;
    @autoreleasepool {
        tensa_direct_model_t *m = (tensa_direct_model_t *)ptr;
        id model = (__bridge_transfer id)m->model;
        id inner = m->inner ? (__bridge_transfer id)m->inner : nil;
        NSString *td = m->td ? (__bridge_transfer NSString *)m->td : nil;
        (void)inner;
        if (model) {
            NSError *err = nil;
            ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
                model, sel_registerName("unloadWithQoS:error:"), kDefaultQoS, &err);
        }
        if (m->owns_td && td.length) {
            NSFileManager *fm = [[NSFileManager alloc] init];
            [fm removeItemAtPath:td error:nil];
        }
        free(m);
    }
}

void *tensa_direct_req_map(
    void *model_ptr,
    uint32_t proc_idx,
    void *in_surf_ptr,
    void *out_surf_ptr,
    uint8_t *err_buf
) {
    @autoreleasepool {
        if (!model_ptr || !in_surf_ptr || !out_surf_ptr) {
            write_err(err_buf, "null argument to tensa_direct_req_map");
            return NULL;
        }
        tensa_direct_model_t *m = (tensa_direct_model_t *)model_ptr;
        tensa_direct_surf_t *sx = (tensa_direct_surf_t *)in_surf_ptr;
        tensa_direct_surf_t *sy = (tensa_direct_surf_t *)out_surf_ptr;
        id model = (__bridge id)m->model;
        id inner = m->inner ? (__bridge id)m->inner : nil;
        id in_obj = (__bridge id)sx->obj;
        id out_obj = (__bridge id)sy->obj;
        NSNumber *pn = @(proc_idx);
        id req = ((id (*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            gReqCls,
            sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            @[in_obj], @[pn], @[out_obj], @[pn], nil, nil, pn);
        if (!req) {
            write_err(err_buf, "_ANERequest creation failed");
            return NULL;
        }
        NSError *err = nil;
        BOOL ok = ((BOOL (*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(
            model, sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:"), req, YES, &err);
        if (!ok || err) {
            NSString *msg = [NSString stringWithFormat:@"map proc=%u in=%zu out=%zu: %@",
                proc_idx, sx->bytes, sy->bytes, err ? err.description : @"failed"];
            write_err(err_buf, msg.UTF8String);
            return NULL;
        }
        tensa_direct_req_t *out = calloc(1, sizeof(tensa_direct_req_t));
        if (!out) {
            ((void (*)(id, SEL, id))objc_msgSend)(model, sel_registerName("unmapIOSurfacesWithRequest:"), req);
            write_err(err_buf, "oom");
            return NULL;
        }
        out->model = (__bridge_retained void *)model;
        out->inner = inner ? (__bridge_retained void *)inner : NULL;
        out->req = (__bridge_retained void *)req;
        out->in_obj = (__bridge_retained void *)in_obj;
        out->out_obj = (__bridge_retained void *)out_obj;
        out->mapped = 1;
        return out;
    }
}

int32_t tensa_direct_req_eval_direct(
    void *req_ptr,
    void *client_ptr,
    double *elapsed_ms_out,
    uint8_t *err_buf
) {
    @autoreleasepool {
        if (!req_ptr || !client_ptr) return 0;
        tensa_direct_req_t *r = (tensa_direct_req_t *)req_ptr;
        tensa_direct_client_t *c = (tensa_direct_client_t *)client_ptr;
        id inner = r->inner ? (__bridge id)r->inner : nil;
        id cli = (__bridge id)c->client;
        id req = (__bridge id)r->req;
        if (!inner) {
            write_err(err_buf, "model has no inner _ANEModel");
            return 0;
        }
        NSError *err = nil;
        double t0 = now_ms();
        BOOL ok = ((BOOL (*)(id, SEL, id, id, id, unsigned int, NSError **))objc_msgSend)(
            cli, sel_registerName("doEvaluateDirectWithModel:options:request:qos:error:"),
            inner, @{}, req, kDefaultQoS, &err);
        if (elapsed_ms_out) *elapsed_ms_out = now_ms() - t0;
        if (!ok || err) {
            write_err(err_buf, err ? err.description.UTF8String : "doEvaluateDirectWithModel failed");
            return 0;
        }
        return 1;
    }
}

int32_t tensa_direct_req_eval_qos(
    void *req_ptr,
    double *elapsed_ms_out,
    uint8_t *err_buf
) {
    @autoreleasepool {
        if (!req_ptr) return 0;
        tensa_direct_req_t *r = (tensa_direct_req_t *)req_ptr;
        id model = (__bridge id)r->model;
        id req = (__bridge id)r->req;
        NSError *err = nil;
        double t0 = now_ms();
        BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            model, sel_registerName("evaluateWithQoS:options:request:error:"),
            kDefaultQoS, @{}, req, &err);
        if (elapsed_ms_out) *elapsed_ms_out = now_ms() - t0;
        if (!ok || err) {
            write_err(err_buf, err ? err.description.UTF8String : "evaluateWithQoS failed");
            return 0;
        }
        return 1;
    }
}

void tensa_direct_req_free(void *ptr) {
    if (!ptr) return;
    @autoreleasepool {
        tensa_direct_req_t *r = (tensa_direct_req_t *)ptr;
        id model = (__bridge_transfer id)r->model;
        id inner = r->inner ? (__bridge_transfer id)r->inner : nil;
        id req = (__bridge_transfer id)r->req;
        id in_obj = (__bridge_transfer id)r->in_obj;
        id out_obj = (__bridge_transfer id)r->out_obj;
        (void)inner; (void)in_obj; (void)out_obj;
        if (r->mapped && model && req) {
            ((void (*)(id, SEL, id))objc_msgSend)(model, sel_registerName("unmapIOSurfacesWithRequest:"), req);
        }
        free(r);
    }
}
