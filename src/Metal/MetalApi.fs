module Rbt.Gpu.Metal.MetalApi

// Pure-F# Metal.framework & QuartzCore (CAMetalLayer) constants, enums, and
// cached selector wrappers verified against macOS SDK headers.

#if !RBT
open System
open System.Runtime.InteropServices
open Rbt.Gpu.Metal.ObjcRuntime

let [<Literal>] private LibMetal = "/System/Library/Frameworks/Metal.framework/Metal"

[<DllImport(LibMetal, EntryPoint = "MTLCreateSystemDefaultDevice")>]
extern nativeint MTLCreateSystemDefaultDevice()

// --- Header-verified Metal enum constants -----------------------------------

// MTLPixelFormat
let MTLPixelFormatInvalid              = 0un
let MTLPixelFormatR8Unorm              = 10un
let MTLPixelFormatRG8Unorm             = 30un
let MTLPixelFormatRGBA8Unorm           = 70un
let MTLPixelFormatRGBA8Unorm_sRGB      = 71un
let MTLPixelFormatBGRA8Unorm           = 80un
let MTLPixelFormatBGRA8Unorm_sRGB      = 81un
let MTLPixelFormatRGBA16Float          = 115un
let MTLPixelFormatRGBA32Float          = 125un
let MTLPixelFormatBC1_RGBA             = 130un
let MTLPixelFormatBC2_RGBA             = 132un
let MTLPixelFormatBC3_RGBA             = 134un
let MTLPixelFormatBC4_RUnorm           = 140un
let MTLPixelFormatBC5_RGUnorm          = 142un
let MTLPixelFormatBC7_RGBAUnorm        = 152un
let MTLPixelFormatDepth16Unorm         = 250un
let MTLPixelFormatDepth32Float         = 252un
let MTLPixelFormatDepth24Unorm_Stencil8 = 255un
let MTLPixelFormatDepth32Float_Stencil8 = 260un

// MTLResourceOptions
let MTLResourceStorageModeShared       = 0un
let MTLResourceStorageModePrivate      = 0x20un // MTLStorageModePrivate (2) << 4

// MTLStorageMode
let MTLStorageModeShared               = 0un
let MTLStorageModeManaged              = 1un
let MTLStorageModePrivate              = 2un

// MTLTextureType
let MTLTextureType1D                   = 0un
let MTLTextureType2D                   = 2un
let MTLTextureType2DArray              = 3un
let MTLTextureTypeCube                 = 5un
let MTLTextureType3D                   = 7un

// MTLTextureUsage
let MTLTextureUsageUnknown             = 0un
let MTLTextureUsageShaderRead          = 1un
let MTLTextureUsageShaderWrite         = 2un
let MTLTextureUsageRenderTarget        = 4un
let MTLTextureUsagePixelFormatView     = 16un

// MTLVertexFormat (verified against MTLVertexDescriptor.h)
let MTLVertexFormatUChar4Normalized    = 9un
let MTLVertexFormatFloat               = 28un
let MTLVertexFormatFloat2              = 29un
let MTLVertexFormatFloat3              = 30un
let MTLVertexFormatFloat4              = 31un
let MTLVertexFormatInt                 = 32un
let MTLVertexFormatInt2                = 33un
let MTLVertexFormatInt3                = 34un
let MTLVertexFormatInt4                = 35un
let MTLVertexFormatUInt                = 36un
let MTLVertexFormatUInt2               = 37un
let MTLVertexFormatUInt3               = 38un
let MTLVertexFormatUInt4               = 39un

// MTLVertexStepFunction
let MTLVertexStepFunctionConstant      = 0un
let MTLVertexStepFunctionPerVertex     = 1un
let MTLVertexStepFunctionPerInstance   = 2un

// MTLColorWriteMask (NOTE: Red=8, Green=4, Blue=2, Alpha=1 — reversed vs Vulkan/WebGPU!)
let MTLColorWriteMaskNone              = 0un
let MTLColorWriteMaskRed               = 8un
let MTLColorWriteMaskGreen             = 4un
let MTLColorWriteMaskBlue              = 2un
let MTLColorWriteMaskAlpha             = 1un
let MTLColorWriteMaskAll               = 15un

// MTLBlendFactor (verified against MTLRenderPipeline.h)
let MTLBlendFactorZero                 = 0un
let MTLBlendFactorOne                  = 1un
let MTLBlendFactorSourceColor          = 2un
let MTLBlendFactorOneMinusSourceColor  = 3un
let MTLBlendFactorSourceAlpha          = 4un
let MTLBlendFactorOneMinusSourceAlpha  = 5un
let MTLBlendFactorDestinationColor     = 6un
let MTLBlendFactorOneMinusDestinationColor = 7un
let MTLBlendFactorDestinationAlpha     = 8un
let MTLBlendFactorOneMinusDestinationAlpha = 9un
let MTLBlendFactorBlendColor           = 11un
let MTLBlendFactorOneMinusBlendColor   = 12un

// MTLBlendOperation
let MTLBlendOperationAdd               = 0un
let MTLBlendOperationSubtract          = 1un
let MTLBlendOperationReverseSubtract   = 2un
let MTLBlendOperationMin               = 3un
let MTLBlendOperationMax               = 4un

// MTLPrimitiveType
let MTLPrimitiveTypePoint              = 0un
let MTLPrimitiveTypeLine               = 1un
let MTLPrimitiveTypeLineStrip          = 2un
let MTLPrimitiveTypeTriangle           = 3un
let MTLPrimitiveTypeTriangleStrip      = 4un

// MTLWinding
let MTLWindingClockwise                = 0un
let MTLWindingCounterClockwise         = 1un

// MTLCullMode
let MTLCullModeNone                    = 0un
let MTLCullModeFront                   = 1un
let MTLCullModeBack                    = 2un

// MTLIndexType
let MTLIndexTypeUInt16                 = 0un
let MTLIndexTypeUInt32                 = 1un

// MTLCompareFunction
let MTLCompareFunctionNever            = 0un
let MTLCompareFunctionLess             = 1un
let MTLCompareFunctionEqual            = 2un
let MTLCompareFunctionLessEqual        = 3un
let MTLCompareFunctionGreater          = 4un
let MTLCompareFunctionNotEqual         = 5un
let MTLCompareFunctionGreaterEqual     = 6un
let MTLCompareFunctionAlways           = 7un

// MTLStencilOperation
let MTLStencilOperationKeep            = 0un
let MTLStencilOperationZero            = 1un
let MTLStencilOperationReplace         = 2un
let MTLStencilOperationIncrementClamp  = 3un
let MTLStencilOperationDecrementClamp  = 4un
let MTLStencilOperationInvert          = 5un
let MTLStencilOperationIncrementWrap   = 6un
let MTLStencilOperationDecrementWrap   = 7un

// MTLLoadAction / MTLStoreAction
let MTLLoadActionDontCare              = 0un
let MTLLoadActionLoad                  = 1un
let MTLLoadActionClear                 = 2un
let MTLStoreActionDontCare             = 0un
let MTLStoreActionStore                = 1un

// MTLSampler
let MTLSamplerMinMagFilterNearest      = 0un
let MTLSamplerMinMagFilterLinear       = 1un
let MTLSamplerMipFilterNotMipmapped    = 0un
let MTLSamplerMipFilterNearest         = 1un
let MTLSamplerMipFilterLinear          = 2un
let MTLSamplerAddressModeClampToEdge   = 0un
let MTLSamplerAddressModeRepeat        = 2un
let MTLSamplerAddressModeMirrorRepeat  = 3un

// MTLCommandBufferStatus
let MTLCommandBufferStatusCompleted    = 4un
let MTLCommandBufferStatusError        = 5un

// MTLMathMode (macOS 15+: Safe=0 preserves IEEE 754 NaN/Inf/signed-zero semantics)
let MTLMathModeSafe                    = 0un
let MTLMathFloatingPointFunctionsPrecise = 1un

// --- Cached selectors -------------------------------------------------------

module Sel =
    let private s name = lazy (sel_registerName(name))

    // Device
    let name = s "name"
    let hasUnifiedMemory = s "hasUnifiedMemory"
    let newCommandQueue = s "newCommandQueue"
    let newBufferWithLength_options = s "newBufferWithLength:options:"
    let newTextureWithDescriptor = s "newTextureWithDescriptor:"
    let newSamplerStateWithDescriptor = s "newSamplerStateWithDescriptor:"
    let newLibraryWithSource_options_error = s "newLibraryWithSource:options:error:"
    let respondsToSelector = s "respondsToSelector:"
    let setMathMode = s "setMathMode:"
    let setMathFloatingPointFunctions = s "setMathFloatingPointFunctions:"
    let setFastMathEnabled = s "setFastMathEnabled:"
    let newFunctionWithName = s "newFunctionWithName:"
    let newRenderPipelineStateWithDescriptor_error = s "newRenderPipelineStateWithDescriptor:error:"
    let newComputePipelineStateWithFunction_error = s "newComputePipelineStateWithFunction:error:"
    let newDepthStencilStateWithDescriptor = s "newDepthStencilStateWithDescriptor:"

    // Buffer
    let contents = s "contents"
    let length = s "length"

    // Texture & TextureDescriptor
    let setTextureType = s "setTextureType:"
    let setPixelFormat = s "setPixelFormat:"
    let setWidth = s "setWidth:"
    let setHeight = s "setHeight:"
    let setDepth = s "setDepth:"
    let setMipmapLevelCount = s "setMipmapLevelCount:"
    let setArrayLength = s "setArrayLength:"
    let setUsage = s "setUsage:"
    let setStorageMode = s "setStorageMode:"
    let replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage =
        s "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"
    let getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice =
        s "getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:"
    let newTextureViewWithPixelFormat_textureType_levels_slices =
        s "newTextureViewWithPixelFormat:textureType:levels:slices:"

    // SamplerDescriptor
    let setMinFilter = s "setMinFilter:"
    let setMagFilter = s "setMagFilter:"
    let setMipFilter = s "setMipFilter:"
    let setSAddressMode = s "setSAddressMode:"
    let setTAddressMode = s "setTAddressMode:"
    let setRAddressMode = s "setRAddressMode:"
    let setMaxAnisotropy = s "setMaxAnisotropy:"
    let setCompareFunction = s "setCompareFunction:"
    let setLodMinClamp = s "setLodMinClamp:"
    let setLodMaxClamp = s "setLodMaxClamp:"

    // VertexDescriptor
    let attributes = s "attributes"
    let layouts = s "layouts"
    let objectAtIndexedSubscript = s "objectAtIndexedSubscript:"
    let setFormat = s "setFormat:"
    let setOffset = s "setOffset:"
    let setBufferIndex = s "setBufferIndex:"
    let setStride = s "setStride:"
    let setStepFunction = s "setStepFunction:"
    let setStepRate = s "setStepRate:"

    // RenderPipelineDescriptor & ColorAttachmentDescriptor
    let setVertexFunction = s "setVertexFunction:"
    let setFragmentFunction = s "setFragmentFunction:"
    let setVertexDescriptor = s "setVertexDescriptor:"
    let colorAttachments = s "colorAttachments"
    let setDepthAttachmentPixelFormat = s "setDepthAttachmentPixelFormat:"
    let setStencilAttachmentPixelFormat = s "setStencilAttachmentPixelFormat:"
    let setBlendingEnabled = s "setBlendingEnabled:"
    let setSourceRGBBlendFactor = s "setSourceRGBBlendFactor:"
    let setDestinationRGBBlendFactor = s "setDestinationRGBBlendFactor:"
    let setRgbBlendOperation = s "setRgbBlendOperation:"
    let setSourceAlphaBlendFactor = s "setSourceAlphaBlendFactor:"
    let setDestinationAlphaBlendFactor = s "setDestinationAlphaBlendFactor:"
    let setAlphaBlendOperation = s "setAlphaBlendOperation:"
    let setWriteMask = s "setWriteMask:"

    // DepthStencilDescriptor & StencilDescriptor
    let setDepthCompareFunction = s "setDepthCompareFunction:"
    let setDepthWriteEnabled = s "setDepthWriteEnabled:"
    let setFrontFaceStencil = s "setFrontFaceStencil:"
    let setBackFaceStencil = s "setBackFaceStencil:"
    let setStencilCompareFunction = s "setStencilCompareFunction:"
    let setStencilFailureOperation = s "setStencilFailureOperation:"
    let setDepthFailureOperation = s "setDepthFailureOperation:"
    let setDepthStencilPassOperation = s "setDepthStencilPassOperation:"
    let setReadMask = s "setReadMask:"

    // RenderPassDescriptor & Attachments
    let renderPassDescriptor = s "renderPassDescriptor"
    let depthAttachment = s "depthAttachment"
    let stencilAttachment = s "stencilAttachment"
    let setTexture = s "setTexture:"
    let setLoadAction = s "setLoadAction:"
    let setStoreAction = s "setStoreAction:"
    let setClearColor = s "setClearColor:"
    let setClearDepth = s "setClearDepth:"
    let setClearStencil = s "setClearStencil:"

    // CommandQueue & CommandBuffer
    let commandBuffer = s "commandBuffer"
    let renderCommandEncoderWithDescriptor = s "renderCommandEncoderWithDescriptor:"
    let computeCommandEncoder = s "computeCommandEncoder"
    let blitCommandEncoder = s "blitCommandEncoder"
    let commit = s "commit"
    let waitUntilCompleted = s "waitUntilCompleted"
    let status = s "status"
    let error = s "error"
    let presentDrawable = s "presentDrawable:"

    // RenderCommandEncoder
    let setRenderPipelineState = s "setRenderPipelineState:"
    let setDepthStencilState = s "setDepthStencilState:"
    let setFrontFacingWinding = s "setFrontFacingWinding:"
    let setCullMode = s "setCullMode:"
    let setViewport = s "setViewport:"
    let setScissorRect = s "setScissorRect:"
    let setBlendColorRed_green_blue_alpha = s "setBlendColorRed:green:blue:alpha:"
    let setStencilReferenceValue = s "setStencilReferenceValue:"
    let setStencilFrontReferenceValue_backReferenceValue = s "setStencilFrontReferenceValue:backReferenceValue:"
    let setDepthBias_slopeScale_clamp = s "setDepthBias:slopeScale:clamp:"
    let setVertexBuffer_offset_atIndex = s "setVertexBuffer:offset:atIndex:"
    let setFragmentBuffer_offset_atIndex = s "setFragmentBuffer:offset:atIndex:"
    let setVertexTexture_atIndex = s "setVertexTexture:atIndex:"
    let setFragmentTexture_atIndex = s "setFragmentTexture:atIndex:"
    let setVertexSamplerState_atIndex = s "setVertexSamplerState:atIndex:"
    let setFragmentSamplerState_atIndex = s "setFragmentSamplerState:atIndex:"
    let drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance =
        s "drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:"
    let drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance =
        s "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:"
    let endEncoding = s "endEncoding"

    // ComputeCommandEncoder
    let setComputePipelineState = s "setComputePipelineState:"
    let setBuffer_offset_atIndex = s "setBuffer:offset:atIndex:"
    let setTexture_atIndex = s "setTexture:atIndex:"
    let setSamplerState_atIndex = s "setSamplerState:atIndex:"
    let dispatchThreadgroups_threadsPerThreadgroup = s "dispatchThreadgroups:threadsPerThreadgroup:"

    // BlitCommandEncoder
    let copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size =
        s "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:"
    let copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin =
        s "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"
    let copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage =
        s "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:"
    let copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin =
        s "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"

    // CAMetalLayer & CAMetalDrawable (QuartzCore)
    let layer = s "layer"
    let setDevice = s "setDevice:"
    let setDrawableSize = s "setDrawableSize:"
    let setFramebufferOnly = s "setFramebufferOnly:"
    let setDisplaySyncEnabled = s "setDisplaySyncEnabled:"
    let nextDrawable = s "nextDrawable"
    let texture = s "texture"
#endif
