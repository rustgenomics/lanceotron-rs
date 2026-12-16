// Apple Metal GPU (MPSGraphExecutable) backend for LanceOtron v5_03 Wide & Deep 1D CNN.
// Compiles the entire folded-BN 1D CNN + Dense graph once per session and runs
// double-buffered async batches on Apple Silicon GPU unified memory with zero
// intermediate CPU<->GPU copies and zero inter-batch pipeline stalls.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    float leaky_alpha;
    const float *conv1_w;     // (9, 1, 70)
    const float *conv1_b;     // (70,)
    const float *conv2_w;     // (6, 70, 120)
    const float *conv2_b;     // (120,)
    const float *conv3_w;     // (6, 120, 120)
    const float *conv3_b;     // (120,)
    const float *conv4_w;     // (6, 120, 120)
    const float *conv4_b;     // (120,)
    const float *conv5_w;     // (6, 120, 120)
    const float *conv5_b;     // (120,)
    const float *deep_dense_w;// (120, 10)
    const float *deep_dense_b;// (10,)
    const float *shape_w;     // (1250, 2)
    const float *shape_b;     // (2,)
    const float *pvalue_w;    // (12, 2)
    const float *pvalue_b;    // (2,)
    const float *wd1_w;       // (1264, 70)
    const float *wd1_b;       // (70,)
    const float *wd2_w;       // (70, 70)
    const float *wd2_b;       // (70,)
    const float *overall_w;   // (70, 2)
    const float *overall_b;   // (2,)
} LtronMetalWeights;

@interface LtronMetalEngine : NSObject {
@public
    id<MTLBuffer> _deepBuf[2];
    id<MTLBuffer> _wideBuf[2];
    id<MTLBuffer> _outBuf[2];
    MPSGraphTensorData *_deepTD[2];
    MPSGraphTensorData *_wideTD[2];
    MPSGraphTensorData *_outTD[2];
    dispatch_semaphore_t _doneSem[2];
    uint32_t _pendingCount[2];
    int _slotActive[2];
    int _slotErr[2];
}
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) MPSGraphExecutable *executable;
@property (nonatomic, assign) BOOL deepFirst;
@property (nonatomic, assign) uint32_t batchSize;
@property (nonatomic, assign) BOOL useFp16;
@end

@implementation LtronMetalEngine
@end

static MPSGraphTensor *makeConst(
    MPSGraph *g,
    const float *ptr,
    size_t count,
    MPSShape *shape,
    MPSDataType computeType
) {
    NSData *data = [NSData dataWithBytes:ptr length:count * sizeof(float)];
    MPSGraphTensor *t = [g constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
    if (computeType != MPSDataTypeFloat32) {
        t = [g castTensor:t toType:computeType name:nil];
    }
    return t;
}

static MPSGraphTensor *leakyRelu(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *alphaScalar) {
    MPSGraphTensor *scaled = [g multiplicationWithPrimaryTensor:x secondaryTensor:alphaScalar name:nil];
    return [g maximumWithPrimaryTensor:x secondaryTensor:scaled name:nil];
}

static MPSGraphTensor *conv1dBlock(
    MPSGraph *g,
    MPSGraphTensor *x,
    const float *wPtr,
    const float *bPtr,
    NSUInteger kSize,
    NSUInteger cIn,
    NSUInteger cOut,
    NSUInteger padLeft,
    NSUInteger padRight,
    BOOL doPool,
    MPSGraphTensor *alphaScalar,
    MPSDataType computeType
) {
    MPSGraphTensor *w = makeConst(
        g, wPtr, kSize * cIn * cOut,
        @[@1, @(kSize), @(cIn), @(cOut)],
        computeType
    );
    MPSGraphTensor *b = makeConst(g, bPtr, cOut, @[@1, @1, @1, @(cOut)], computeType);

    MPSGraphConvolution2DOpDescriptor *desc =
        [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                          strideInY:1
                                                    dilationRateInX:1
                                                    dilationRateInY:1
                                                             groups:1
                                                        paddingLeft:padLeft
                                                       paddingRight:padRight
                                                         paddingTop:0
                                                      paddingBottom:0
                                                       paddingStyle:MPSGraphPaddingStyleExplicit
                                                         dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                      weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];

    MPSGraphTensor *y = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
    y = [g additionWithPrimaryTensor:y secondaryTensor:b name:nil];
    y = leakyRelu(g, y, alphaScalar);

    if (doPool) {
        MPSGraphPooling2DOpDescriptor *pdesc = [[MPSGraphPooling2DOpDescriptor alloc] init];
        pdesc.kernelWidth = 2;
        pdesc.kernelHeight = 1;
        pdesc.strideInX = 2;
        pdesc.strideInY = 1;
        pdesc.dilationRateInX = 1;
        pdesc.dilationRateInY = 1;
        pdesc.paddingLeft = 0;
        pdesc.paddingRight = 0;
        pdesc.paddingTop = 0;
        pdesc.paddingBottom = 0;
        pdesc.paddingStyle = MPSGraphPaddingStyleExplicit;
        pdesc.dataLayout = MPSGraphTensorNamedDataLayoutNHWC;
        y = [g maxPooling2DWithSourceTensor:y descriptor:pdesc name:nil];
    }
    return y;
}

static MPSGraphTensor *denseLayer(
    MPSGraph *g,
    MPSGraphTensor *x,
    const float *wPtr,
    const float *bPtr,
    NSUInteger cIn,
    NSUInteger cOut,
    MPSDataType computeType
) {
    MPSGraphTensor *w = makeConst(g, wPtr, cIn * cOut, @[@(cIn), @(cOut)], computeType);
    MPSGraphTensor *b = makeConst(g, bPtr, cOut, @[@1, @(cOut)], computeType);
    MPSGraphTensor *y = [g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil];
    return [g additionWithPrimaryTensor:y secondaryTensor:b name:nil];
}

int ltron_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

void *ltron_metal_create(
    const LtronMetalWeights *w,
    uint32_t batch_size,
    int use_fp16,
    char *device_name_out,
    size_t device_name_cap
) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return NULL;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            return NULL;
        }

        if (device_name_out && device_name_cap > 0) {
            const char *name = [[device name] UTF8String];
            if (name) {
                strncpy(device_name_out, name, device_name_cap - 1);
                device_name_out[device_name_cap - 1] = '\0';
            }
        }

        MPSDataType computeType = use_fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        NSNumber *B = @(batch_size);

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *deepPH = [g placeholderWithShape:@[B, @1, @2000, @1]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"deep_in"];
        MPSGraphTensor *widePH = [g placeholderWithShape:@[B, @12]
                                                dataType:MPSDataTypeFloat32
                                                    name:@"wide_in"];

        MPSGraphTensor *x = deepPH;
        if (computeType != MPSDataTypeFloat32) {
            x = [g castTensor:x toType:computeType name:nil];
        }

        MPSGraphTensor *alphaScalar = [g constantWithScalar:(double)w->leaky_alpha dataType:computeType];

        // Conv1..Conv5 (all 5 BN layers already folded into weights/biases)
        x = conv1dBlock(g, x, w->conv1_w, w->conv1_b, 9, 1, 70, 4, 4, NO, alphaScalar, computeType);
        x = conv1dBlock(g, x, w->conv2_w, w->conv2_b, 6, 70, 120, 2, 3, YES, alphaScalar, computeType);
        x = conv1dBlock(g, x, w->conv3_w, w->conv3_b, 6, 120, 120, 2, 3, YES, alphaScalar, computeType);
        x = conv1dBlock(g, x, w->conv4_w, w->conv4_b, 6, 120, 120, 2, 3, YES, alphaScalar, computeType);
        x = conv1dBlock(g, x, w->conv5_w, w->conv5_b, 6, 120, 120, 2, 3, YES, alphaScalar, computeType);

        // x is (B, 1, 125, 120) -> reshape (B*125, 120) -> Dense(10) + LeakyReLU -> reshape (B, 1250)
        MPSGraphTensor *x2d = [g reshapeTensor:x withShape:@[@(batch_size * 125), @120] name:nil];
        MPSGraphTensor *dd = denseLayer(g, x2d, w->deep_dense_w, w->deep_dense_b, 120, 10, computeType);
        dd = leakyRelu(g, dd, alphaScalar);
        MPSGraphTensor *deepFlat = [g reshapeTensor:dd withShape:@[B, @1250] name:nil];

        // Heads & wide-and-deep fusion in FP32 for precision
        MPSGraphTensor *deepFlat32 = (computeType == MPSDataTypeFloat32)
            ? deepFlat : [g castTensor:deepFlat toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *wide32 = widePH;

        MPSGraphTensor *shapeLogits = denseLayer(g, deepFlat32, w->shape_w, w->shape_b, 1250, 2, MPSDataTypeFloat32);
        MPSGraphTensor *shapeProbs = [g softMaxWithTensor:shapeLogits axis:1 name:nil];

        MPSGraphTensor *pvLogits = denseLayer(g, wide32, w->pvalue_w, w->pvalue_b, 12, 2, MPSDataTypeFloat32);
        MPSGraphTensor *pvProbs = [g softMaxWithTensor:pvLogits axis:1 name:nil];

        // Concat [wide(12), deepFlat(1250), pvProbs(2)] = (B, 1264)
        MPSGraphTensor *c1 = [g concatTensor:wide32 withTensor:deepFlat32 dimension:1 name:nil];
        MPSGraphTensor *concat = [g concatTensor:c1 withTensor:pvProbs dimension:1 name:nil];

        MPSGraphTensor *alpha32 = [g constantWithScalar:(double)w->leaky_alpha dataType:MPSDataTypeFloat32];
        MPSGraphTensor *wd1 = denseLayer(g, concat, w->wd1_w, w->wd1_b, 1264, 70, MPSDataTypeFloat32);
        wd1 = leakyRelu(g, wd1, alpha32);
        MPSGraphTensor *wd2 = denseLayer(g, wd1, w->wd2_w, w->wd2_b, 70, 70, MPSDataTypeFloat32);
        wd2 = leakyRelu(g, wd2, alpha32);
        MPSGraphTensor *ovLogits = denseLayer(g, wd2, w->overall_w, w->overall_b, 70, 2, MPSDataTypeFloat32);
        MPSGraphTensor *ovProbs = [g softMaxWithTensor:ovLogits axis:1 name:nil];

        // Pack class-0 probabilities [overall, shape, enrichment] into (B, 3)
        MPSGraphTensor *ov0 = [g sliceTensor:ovProbs dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *sh0 = [g sliceTensor:shapeProbs dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *pv0 = [g sliceTensor:pvProbs dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *out12 = [g concatTensor:ov0 withTensor:sh0 dimension:1 name:nil];
        MPSGraphTensor *outAll = [g concatTensor:out12 withTensor:pv0 dimension:1 name:nil];

        MPSGraphDevice *mpsDevice = [MPSGraphDevice deviceWithMTLDevice:device];
        MPSGraphShapedType *deepType = [[MPSGraphShapedType alloc] initWithShape:@[B, @1, @2000, @1]
                                                                        dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *wideType = [[MPSGraphShapedType alloc] initWithShape:@[B, @12]
                                                                        dataType:MPSDataTypeFloat32];
        MPSGraphCompilationDescriptor *compDesc = [[MPSGraphCompilationDescriptor alloc] init];
        compDesc.optimizationLevel = MPSGraphOptimizationLevel1;

        MPSGraphExecutable *exec = [g compileWithDevice:mpsDevice
                                                  feeds:@{deepPH: deepType, widePH: wideType}
                                          targetTensors:@[outAll]
                                       targetOperations:nil
                                  compilationDescriptor:compDesc];
        if (!exec) {
            return NULL;
        }

        LtronMetalEngine *eng = [[LtronMetalEngine alloc] init];
        eng.device = device;
        eng.queue = queue;
        eng.executable = exec;
        eng.deepFirst = ([exec.feedTensors count] >= 1 && [exec.feedTensors[0] isEqual:deepPH]);
        eng.batchSize = batch_size;
        eng.useFp16 = use_fp16 ? YES : NO;

        for (int s = 0; s < 2; s++) {
            eng->_deepBuf[s] = [device newBufferWithLength:(size_t)batch_size * 2000 * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
            eng->_wideBuf[s] = [device newBufferWithLength:(size_t)batch_size * 12 * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
            eng->_outBuf[s] = [device newBufferWithLength:(size_t)batch_size * 3 * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
            if (!eng->_deepBuf[s] || !eng->_wideBuf[s] || !eng->_outBuf[s]) {
                return NULL;
            }
            eng->_deepTD[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:eng->_deepBuf[s]
                                                                      shape:@[B, @1, @2000, @1]
                                                                   dataType:MPSDataTypeFloat32];
            eng->_wideTD[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:eng->_wideBuf[s]
                                                                      shape:@[B, @12]
                                                                   dataType:MPSDataTypeFloat32];
            eng->_outTD[s] = [[MPSGraphTensorData alloc] initWithMTLBuffer:eng->_outBuf[s]
                                                                     shape:@[B, @3]
                                                                  dataType:MPSDataTypeFloat32];
            eng->_doneSem[s] = dispatch_semaphore_create(0);
            eng->_pendingCount[s] = 0;
            eng->_slotActive[s] = 0;
            eng->_slotErr[s] = 0;
        }

        return (__bridge_retained void *)eng;
    }
}

/// Submit a batch asynchronously into ping-pong slot `slot` (0 or 1).
int ltron_metal_submit_async(
    void *handle,
    uint32_t slot,
    const float *deep_in,
    const float *wide_in,
    uint32_t valid_count
) {
    if (!handle || slot > 1 || valid_count == 0) {
        return -1;
    }
    @autoreleasepool {
        LtronMetalEngine *eng = (__bridge LtronMetalEngine *)handle;
        uint32_t bs = eng.batchSize;
        if (valid_count > bs) {
            return -1;
        }

        float *deepDst = (float *)[eng->_deepBuf[slot] contents];
        float *wideDst = (float *)[eng->_wideBuf[slot] contents];
        memcpy(deepDst, deep_in, (size_t)valid_count * 2000 * sizeof(float));
        memcpy(wideDst, wide_in, (size_t)valid_count * 12 * sizeof(float));
        if (valid_count < bs) {
            memset(deepDst + (size_t)valid_count * 2000, 0, (size_t)(bs - valid_count) * 2000 * sizeof(float));
            memset(wideDst + (size_t)valid_count * 12, 0, (size_t)(bs - valid_count) * 12 * sizeof(float));
        }

        eng->_pendingCount[slot] = valid_count;
        eng->_slotActive[slot] = 1;
        eng->_slotErr[slot] = 0;

        NSArray<MPSGraphTensorData *> *inputs = eng.deepFirst
            ? @[eng->_deepTD[slot], eng->_wideTD[slot]]
            : @[eng->_wideTD[slot], eng->_deepTD[slot]];

        dispatch_semaphore_t sem = eng->_doneSem[slot];
        MPSGraphExecutableExecutionDescriptor *execDesc = [[MPSGraphExecutableExecutionDescriptor alloc] init];
        execDesc.waitUntilCompleted = NO;
        execDesc.completionHandler = ^(NSArray<MPSGraphTensorData *> *results, NSError *error) {
            (void)results;
            if (error) {
                eng->_slotErr[slot] = -2;
            }
            dispatch_semaphore_signal(sem);
        };

        [eng.executable runAsyncWithMTLCommandQueue:eng.queue
                                        inputsArray:inputs
                                       resultsArray:@[eng->_outTD[slot]]
                                executionDescriptor:execDesc];
        return 0;
    }
}

/// Wait for an async slot to finish and copy out its `[overall, shape, enrichment]` scores.
int ltron_metal_wait_slot(void *handle, uint32_t slot, float *scores_out) {
    if (!handle || slot > 1) {
        return -1;
    }
    @autoreleasepool {
        LtronMetalEngine *eng = (__bridge LtronMetalEngine *)handle;
        if (!eng->_slotActive[slot]) {
            return 0;
        }
        dispatch_semaphore_wait(eng->_doneSem[slot], DISPATCH_TIME_FOREVER);
        eng->_slotActive[slot] = 0;
        if (eng->_slotErr[slot] != 0) {
            return eng->_slotErr[slot];
        }
        uint32_t count = eng->_pendingCount[slot];
        const float *outSrc = (const float *)[eng->_outBuf[slot] contents];
        memcpy(scores_out, outSrc, (size_t)count * 3 * sizeof(float));
        return 0;
    }
}

void ltron_metal_destroy(void *handle) {
    if (handle) {
        @autoreleasepool {
            LtronMetalEngine *eng = (__bridge_transfer LtronMetalEngine *)handle;
            for (int s = 0; s < 2; s++) {
                if (eng->_slotActive[s]) {
                    dispatch_semaphore_wait(eng->_doneSem[s], DISPATCH_TIME_FOREVER);
                    eng->_slotActive[s] = 0;
                }
            }
            (void)eng;
        }
    }
}
