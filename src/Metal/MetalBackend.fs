module Rbt.Gpu.Metal.MetalBackend

// Pure-F# macOS Metal IGpuDevice backend over Metal.framework + QuartzCore.
//
// Features:
//   - Apple Silicon Unified Memory (MTLResourceStorageModeShared) = TRUE ZERO-COPY
//     CPU <-> GPU buffer access via [MTLBuffer contents] pointer!
//   - Full IGpuDevice + IStencilDevice + ITextureLayerWriter + ISliceTransferDevice
//     parity with Rbt.Gpu.Vulkan and Rbt.Gpu.Software.
//   - Pure-F# Gpu.Ir -> MSL 2.4/3.0 compilation with in-memory MSL library cache.
//   - CAMetalLayer swapchain / presentDrawable surface support for rbt-renderer,
//     Wisp, and browser on macOS.

#if !RBT
open System
open System.Collections.Generic
open System.Runtime.InteropServices
open Rbt.Gpu.Device
open Rbt.Gpu.Metal.MslCompiler
open Rbt.Gpu.Metal.ObjcRuntime
open Rbt.Gpu.Metal.MetalApi

// --- Format & enum conversions ----------------------------------------------

let private isDepthFormat = function
    | Depth16Unorm | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> true
    | _ -> false

let private hasStencil = function
    | Depth24PlusStencil8 -> true
    | _ -> false

let private mtlPixelFormat = function
    | RGBA8Unorm -> MTLPixelFormatRGBA8Unorm
    | RGBA8UnormSrgb -> MTLPixelFormatRGBA8Unorm_sRGB
    | BGRA8Unorm -> MTLPixelFormatBGRA8Unorm
    | BGRA8UnormSrgb -> MTLPixelFormatBGRA8Unorm_sRGB
    | R8Unorm -> MTLPixelFormatR8Unorm
    | RG8Unorm -> MTLPixelFormatRG8Unorm
    | RGBA16Float -> MTLPixelFormatRGBA16Float
    | RGBA32Float -> MTLPixelFormatRGBA32Float
    | Depth16Unorm -> MTLPixelFormatDepth16Unorm
    | Depth24Plus -> MTLPixelFormatDepth32Float
    | Depth32Float -> MTLPixelFormatDepth32Float
    // Apple Silicon does not support Depth24Unorm_Stencil8; Depth32Float_Stencil8
    // is supported universally across Apple Silicon and Intel macOS Metal GPUs.
    | Depth24PlusStencil8 -> MTLPixelFormatDepth32Float_Stencil8

let private bytesPerPixel = function
    | R8Unorm -> 1u
    | RG8Unorm | Depth16Unorm -> 2u
    | RGBA8Unorm | RGBA8UnormSrgb | BGRA8Unorm | BGRA8UnormSrgb | Depth24Plus | Depth32Float -> 4u
    | Depth24PlusStencil8 -> 8u
    | RGBA16Float -> 8u
    | RGBA32Float -> 16u

let private mtlVertexFormat = function
    | Float32 -> MTLVertexFormatFloat
    | Float32x2 -> MTLVertexFormatFloat2
    | Float32x3 -> MTLVertexFormatFloat3
    | Float32x4 -> MTLVertexFormatFloat4
    | VertexFormat.Int32 -> MTLVertexFormatInt
    | Int32x2 -> MTLVertexFormatInt2
    | Int32x3 -> MTLVertexFormatInt3
    | Int32x4 -> MTLVertexFormatInt4
    | VertexFormat.Uint32 -> MTLVertexFormatUInt
    | Uint32x2 -> MTLVertexFormatUInt2
    | Uint32x3 -> MTLVertexFormatUInt3
    | Uint32x4 -> MTLVertexFormatUInt4
    | Unorm8x4 -> MTLVertexFormatUChar4Normalized

let private mtlPrimitiveType = function
    | PointList -> MTLPrimitiveTypePoint
    | LineList -> MTLPrimitiveTypeLine
    | LineStrip -> MTLPrimitiveTypeLineStrip
    | TriangleList -> MTLPrimitiveTypeTriangle
    | TriangleStrip -> MTLPrimitiveTypeTriangleStrip

let private mtlWinding = function
    | FrontFace.CCW -> MTLWindingCounterClockwise
    | FrontFace.CW -> MTLWindingClockwise

let private mtlCullMode = function
    | CullMode.None -> MTLCullModeNone
    | CullMode.Front -> MTLCullModeFront
    | CullMode.Back -> MTLCullModeBack

let private mtlCompare = function
    | CompareFunction.Never -> MTLCompareFunctionNever
    | CompareFunction.Less -> MTLCompareFunctionLess
    | CompareFunction.Equal -> MTLCompareFunctionEqual
    | CompareFunction.LessEqual -> MTLCompareFunctionLessEqual
    | CompareFunction.Greater -> MTLCompareFunctionGreater
    | CompareFunction.NotEqual -> MTLCompareFunctionNotEqual
    | CompareFunction.GreaterEqual -> MTLCompareFunctionGreaterEqual
    | CompareFunction.Always -> MTLCompareFunctionAlways

let private mtlBlendFactor = function
    | BlendFactor.Zero -> MTLBlendFactorZero
    | BlendFactor.One -> MTLBlendFactorOne
    | BlendFactor.Src -> MTLBlendFactorSourceColor
    | BlendFactor.OneMinusSrc -> MTLBlendFactorOneMinusSourceColor
    | BlendFactor.SrcAlpha -> MTLBlendFactorSourceAlpha
    | BlendFactor.OneMinusSrcAlpha -> MTLBlendFactorOneMinusSourceAlpha
    | BlendFactor.Dst -> MTLBlendFactorDestinationColor
    | BlendFactor.OneMinusDst -> MTLBlendFactorOneMinusDestinationColor
    | BlendFactor.DstAlpha -> MTLBlendFactorDestinationAlpha
    | BlendFactor.OneMinusDstAlpha -> MTLBlendFactorOneMinusDestinationAlpha
    | BlendFactor.Constant -> MTLBlendFactorBlendColor
    | BlendFactor.OneMinusConstant -> MTLBlendFactorOneMinusBlendColor

let private mtlBlendOp = function
    | BlendOperation.Add -> MTLBlendOperationAdd
    | BlendOperation.Subtract -> MTLBlendOperationSubtract
    | BlendOperation.ReverseSubtract -> MTLBlendOperationReverseSubtract
    | BlendOperation.Min -> MTLBlendOperationMin
    | BlendOperation.Max -> MTLBlendOperationMax

let private mtlColorWriteMask (m: ColorWriteMask) : unativeint =
    let mutable r = 0un
    if m.HasFlag ColorWriteMask.Red then r <- r ||| MTLColorWriteMaskRed
    if m.HasFlag ColorWriteMask.Green then r <- r ||| MTLColorWriteMaskGreen
    if m.HasFlag ColorWriteMask.Blue then r <- r ||| MTLColorWriteMaskBlue
    if m.HasFlag ColorWriteMask.Alpha then r <- r ||| MTLColorWriteMaskAlpha
    r

let private mtlStencilOp = function
    | StencilOperation.Keep -> MTLStencilOperationKeep
    | StencilOperation.Zero -> MTLStencilOperationZero
    | StencilOperation.Replace -> MTLStencilOperationReplace
    | StencilOperation.IncrementClamp -> MTLStencilOperationIncrementClamp
    | StencilOperation.DecrementClamp -> MTLStencilOperationDecrementClamp
    | StencilOperation.Invert -> MTLStencilOperationInvert
    | StencilOperation.IncrementWrap -> MTLStencilOperationIncrementWrap
    | StencilOperation.DecrementWrap -> MTLStencilOperationDecrementWrap

let private mtlFilter = function
    | FilterMode.Nearest -> MTLSamplerMinMagFilterNearest
    | FilterMode.Linear -> MTLSamplerMinMagFilterLinear

let private mtlMipFilter = function
    | FilterMode.Nearest -> MTLSamplerMipFilterNearest
    | FilterMode.Linear -> MTLSamplerMipFilterLinear

let private mtlAddressMode = function
    | AddressMode.ClampToEdge -> MTLSamplerAddressModeClampToEdge
    | AddressMode.Repeat -> MTLSamplerAddressModeRepeat
    | AddressMode.MirrorRepeat -> MTLSamplerAddressModeMirrorRepeat

let private mtlLoadAction = function
    | LoadOp.Load -> MTLLoadActionLoad
    | LoadOp.Clear -> MTLLoadActionClear

let private mtlStoreAction = function
    | StoreOp.Store -> MTLStoreActionStore
    | StoreOp.Discard -> MTLStoreActionDontCare

// --- Internal tracked Metal objects -----------------------------------------

type private BufObj = {
    Handle: nativeint
    Contents: nativeint
    Size: uint64
}

type private TexObj = {
    Handle: nativeint
    Format: TextureFormat
    Width: uint32
    Height: uint32
    Depth: uint32
    Mips: uint32
    Layers: uint32
    Desc: TextureDescriptor
}

type private ViewObj = {
    Handle: nativeint
    OwnsHandle: bool
    TextureId: uint64
    Format: TextureFormat
    Width: uint32
    Height: uint32
    IsCube: bool
}

type private SamplerObj = {
    Handle: nativeint
    CubeEligible: bool
}

type private ShaderObj = {
    Library: nativeint
    Function: nativeint
    Compiled: MslCompiledShader
    LocalSize: int * int * int
}

type private LayoutObj = {
    Entries: Dictionary<uint32, BindGroupLayoutEntry>
}

type private GroupObj = {
    Layout: LayoutObj
    Entries: BindGroupEntry[]
    CubeSlots: uint32[]
    CubeSamplers: uint32[]
}

type private RenderPipeObj = {
    PipelineState: nativeint
    DepthStencilState: nativeint // 0n when no depth/stencil
    Primitive: PrimitiveState
    VertMaps: MslBindingMaps
    FragMaps: MslBindingMaps option
    CubePairs: (struct (uint32 * uint32))[]
    FlatTextures: uint32[]
}

type private ComputePipeObj = {
    PipelineState: nativeint
    LocalSize: int * int * int
    CompMaps: MslBindingMaps
}

type private CmdBufObj = {
    Handle: nativeint // retained id<MTLCommandBuffer>
}

type private FenceObj = {
    Cmds: CmdBufObj list
}

let private isCube (t: TexObj) = t.Desc.Dimension = TextureDimension.Cube

let private rejectCube (what: string) (cube: bool) =
    if cube then invalidArg "texture" (sprintf "%s does not support cube textures" what)

let private hasFragmentBinding (lo: LayoutObj) (slot: uint32) (bindingType: BindingType) : bool =
    match lo.Entries.TryGetValue slot with
    | true, e -> e.Type = bindingType && e.Visibility.HasFlag ShaderStage.Fragment
    | _ -> false

let private checkCubeBindings (pipe: RenderPipeObj) (groupOpt: GroupObj option) =
    match groupOpt with
    | Option.None ->
        if pipe.CubePairs.Length > 0 then
            invalidArg "bindGroup" "cube pipeline requires set 0 bind group"
    | Some group ->
        for struct (tb, sb) in pipe.CubePairs do
            if not (Array.contains tb group.CubeSlots) then
                invalidArg "bindGroup" (sprintf "set 0 binding %d must be a cube texture view" tb)
            if not (Array.contains sb group.CubeSamplers) then
                invalidArg "bindGroup" (sprintf "set 0 binding %d must be a nearest, clamped, non-comparison sampler" sb)
        for slot in group.CubeSlots do
            if Array.contains slot pipe.FlatTextures then
                invalidArg "bindGroup" (sprintf "set 0 binding %d is a cube texture view, but the shader expects a non-cube texture" slot)

// --- CAMetalLayer swapchain surface for macOS window presentation -----------

type MetalSurface internal (layer: nativeint, width: uint32, height: uint32, format: TextureFormat) =
    let mutable disposed = false
    member _.LayerHandle = layer
    member _.Width = width
    member _.Height = height
    member _.Format = format
    /// Acquire the next CAMetalDrawable (returns retained drawable handle + its MTLTexture handle).
    member _.NextDrawable() : (nativeint * nativeint) option =
        withAutoreleasePool (fun () ->
            let drawable = msgSend_IntPtr(layer, Sel.nextDrawable.Value)
            if drawable = 0n then Option.None
            else
                let tex = msgSend_IntPtr(drawable, Sel.texture.Value)
                if tex = 0n then Option.None
                else Some (retain drawable, tex))
    interface IDisposable with
        member _.Dispose() =
            if not disposed then
                disposed <- true
                release layer

// --- MetalDevice ------------------------------------------------------------

type MetalDevice private (device: nativeint, queue: nativeint, devName: string, unifiedMem: bool) =
    let mutable nextId = 1UL
    let allocId () = let id = nextId in nextId <- nextId + 1UL; id

    let buffers = Dictionary<uint64, BufObj>()
    let textures = Dictionary<uint64, TexObj>()
    let views = Dictionary<uint64, ViewObj>()
    let samplers = Dictionary<uint64, SamplerObj>()
    let shaders = Dictionary<uint64, ShaderObj>()
    let layouts = Dictionary<uint64, LayoutObj>()
    let groups = Dictionary<uint64, GroupObj>()
    let computePipes = Dictionary<uint64, ComputePipeObj>()
    let renderPipes = Dictionary<uint64, RenderPipeObj>()
    let cmdBufs = Dictionary<uint64, CmdBufObj>()
    let fences = Dictionary<uint64, FenceObj>()
    // MSL source -> retained MTLLibrary cache (avoids recompiling identical MSL strings)
    let mslLibCache = Dictionary<string, nativeint>()
    let mutable disposed = false

    let mutable lastCommittedCmd : nativeint = 0n

    member _.DeviceHandle = device
    member _.QueueHandle = queue
    member _.HasUnifiedMemory = unifiedMem

    /// Zero-copy direct pointer to a shared buffer's CPU/GPU unified memory.
    member _.GetBufferContentsPtr(buf: GpuBuffer) : nativeint * uint64 =
        let obj = buffers.[buf.Id]
        obj.Contents, obj.Size

    /// Create a CAMetalLayer configured for this MetalDevice (for rbt-renderer / Wisp / browser).
    member _.CreateSurface(width: uint32, height: uint32, ?format: TextureFormat, ?vsync: bool) : MetalSurface =
        let fmt = defaultArg format TextureFormat.BGRA8Unorm
        let displaySync = defaultArg vsync true
        withAutoreleasePool (fun () ->
            ensureFrameworksLoaded ()
            let cls = objc_getClass("CAMetalLayer")
            if cls = 0n then failwith "MetalDevice.CreateSurface: CAMetalLayer class unavailable"
            let layer = retain (msgSend_IntPtr(cls, Sel.layer.Value))
            msgSend_Void_IntPtr(layer, Sel.setDevice.Value, device)
            msgSend_Void_NUInt(layer, Sel.setPixelFormat.Value, mtlPixelFormat fmt)
            msgSend_Void_CGSize(layer, Sel.setDrawableSize.Value, CGSize(double width, double height))
            msgSend_Void_Byte(layer, Sel.setFramebufferOnly.Value, 0uy)
            msgSend_Void_Byte(layer, Sel.setDisplaySyncEnabled.Value, if displaySync then 1uy else 0uy)
            new MetalSurface(layer, width, height, fmt))

    /// Present a CAMetalDrawable (obtained from MetalSurface.NextDrawable) and wait or return.
    member _.PresentDrawable(drawable: nativeint, ?waitCompleted: bool) : unit =
        withAutoreleasePool (fun () ->
            let cb = msgSend_IntPtr(queue, Sel.commandBuffer.Value)
            msgSend_Void_IntPtr(cb, Sel.presentDrawable.Value, drawable)
            msgSend_Void(cb, Sel.commit.Value)
            if defaultArg waitCompleted false then
                msgSend_Void(cb, Sel.waitUntilCompleted.Value)
            release drawable)

    /// Register an external MTLTexture (e.g. from CAMetalDrawable) temporarily as a GpuTextureView.
    member _.WrapExternalTexture(mtlTex: nativeint, width: uint32, height: uint32, format: TextureFormat) : GpuTexture * GpuTextureView =
        let desc : TextureDescriptor = {
            Width = width; Height = height; DepthOrArrayLayers = 1u; MipLevelCount = 1u
            Dimension = TextureDimension.D2; Format = format
            Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "CAMetalDrawable"
        }
        let tid = allocId ()
        textures.[tid] <- {
            Handle = retain mtlTex; Format = format; Width = width; Height = height
            Depth = 1u; Mips = 1u; Layers = 1u; Desc = desc
        }
        let vid = allocId ()
        views.[vid] <- {
            Handle = mtlTex; OwnsHandle = false; TextureId = tid
            Format = format; Width = width; Height = height; IsCube = false
        }
        { Id = tid }, { Id = vid }

    static member IsSupported : bool =
        RuntimeInformation.IsOSPlatform(OSPlatform.OSX)

    static member Create() : Result<MetalDevice, string> =
        if not (RuntimeInformation.IsOSPlatform(OSPlatform.OSX)) then
            Error "MetalDevice is only supported on macOS"
        else
            try
                withAutoreleasePool (fun () ->
                    ensureFrameworksLoaded ()
                    let dev = MTLCreateSystemDefaultDevice()
                    if dev = 0n then
                        Error "MTLCreateSystemDefaultDevice returned null (no Metal GPU available)"
                    else
                        let namePtr = msgSend_IntPtr(dev, Sel.name.Value)
                        let rawName = fromNSString namePtr
                        let unified = msgSend_Bool(dev, Sel.hasUnifiedMemory.Value) <> 0uy
                        let devName =
                            if unified then sprintf "%s (Metal, Unified Memory)" rawName
                            else sprintf "%s (Metal)" rawName
                        let q = msgSend_IntPtr(dev, Sel.newCommandQueue.Value)
                        if q = 0n then
                            release dev
                            Error "Metal: newCommandQueue returned null"
                        else
                            Ok (new MetalDevice(dev, q, devName, unified)))
            with ex ->
                Error (sprintf "MetalDevice.Create: %s" ex.Message)

    member private _.CompileLibraryCached(mslSource: string) : Result<nativeint, string> =
        match mslLibCache.TryGetValue mslSource with
        | true, lib -> Ok lib
        | _ ->
            withAutoreleasePool (fun () ->
                let srcNs = nsString mslSource
                let opts = allocInit "MTLCompileOptions"
                try
                    if msgSend_Bool_IntPtr(opts, Sel.respondsToSelector.Value, Sel.setMathMode.Value) <> 0uy then
                        msgSend_Void_NUInt(opts, Sel.setMathMode.Value, MTLMathModeSafe)
                        if msgSend_Bool_IntPtr(opts, Sel.respondsToSelector.Value, Sel.setMathFloatingPointFunctions.Value) <> 0uy then
                            msgSend_Void_NUInt(opts, Sel.setMathFloatingPointFunctions.Value, MTLMathFloatingPointFunctionsPrecise)
                    else
                        msgSend_Void_Byte(opts, Sel.setFastMathEnabled.Value, 0uy)
                    let mutable errPtr = 0n
                    let lib = msgSend_IntPtr_IntPtr_IntPtr_OutPtr(device, Sel.newLibraryWithSource_options_error.Value, srcNs, opts, &errPtr)
                    if lib = 0n then
                        let errMsg = nsErrorDescription errPtr
                        Error (sprintf "Metal MSL compile error: %s\n--- MSL ---\n%s" errMsg mslSource)
                    else
                        mslLibCache.[mslSource] <- lib
                        Ok lib
                finally
                    release opts)

    member private _.CreateDepthStencilState(dsOpt: DepthStencilState option, stencilOpt: StencilState option) : nativeint =
        match dsOpt, stencilOpt with
        | Option.None, Option.None -> 0n
        | _ ->
            withAutoreleasePool (fun () ->
                let dsd = allocInit "MTLDepthStencilDescriptor"
                try
                    match dsOpt with
                    | Some ds ->
                        msgSend_Void_NUInt(dsd, Sel.setDepthCompareFunction.Value, mtlCompare ds.DepthCompare)
                        msgSend_Void_Byte(dsd, Sel.setDepthWriteEnabled.Value, if ds.DepthWriteEnabled then 1uy else 0uy)
                    | Option.None ->
                        msgSend_Void_NUInt(dsd, Sel.setDepthCompareFunction.Value, MTLCompareFunctionAlways)
                        msgSend_Void_Byte(dsd, Sel.setDepthWriteEnabled.Value, 0uy)
                    match stencilOpt with
                    | Some st ->
                        let mkFace (f: StencilFaceState) =
                            let sd = allocInit "MTLStencilDescriptor"
                            msgSend_Void_NUInt(sd, Sel.setStencilCompareFunction.Value, mtlCompare f.Compare)
                            msgSend_Void_NUInt(sd, Sel.setStencilFailureOperation.Value, mtlStencilOp f.FailOp)
                            msgSend_Void_NUInt(sd, Sel.setDepthFailureOperation.Value, mtlStencilOp f.DepthFailOp)
                            msgSend_Void_NUInt(sd, Sel.setDepthStencilPassOperation.Value, mtlStencilOp f.PassOp)
                            msgSend_Void_UInt32(sd, Sel.setReadMask.Value, uint32 f.ReadMask)
                            msgSend_Void_UInt32(sd, Sel.setWriteMask.Value, uint32 f.WriteMask)
                            sd
                        let front = mkFace st.Front
                        let back = mkFace st.Back
                        try
                            msgSend_Void_IntPtr(dsd, Sel.setFrontFaceStencil.Value, front)
                            msgSend_Void_IntPtr(dsd, Sel.setBackFaceStencil.Value, back)
                        finally
                            release front
                            release back
                    | Option.None -> ()
                    msgSend_IntPtr_IntPtr(device, Sel.newDepthStencilStateWithDescriptor.Value, dsd)
                finally
                    release dsd)

    member private this.CreateRenderPipelineInternal(desc: RenderPipelineDescriptor, stencilOpt: StencilState option) : Result<GpuRenderPipeline, string> =
        try
            let vertex = shaders.[desc.VertexShader.Id]
            let fragment = desc.FragmentShader |> Option.map (fun m -> shaders.[m.Id])
            let cubePairs, flatTextures =
                match fragment with
                | Some f -> f.Compiled.CubePairs, Array.append vertex.Compiled.FlatTextures f.Compiled.FlatTextures
                | Option.None -> [||], vertex.Compiled.FlatTextures
            if vertex.Compiled.CubePairs.Length > 0 then
                invalidArg "desc" "cube textures can only be sampled in the fragment stage"
            if cubePairs.Length > 0 then
                if desc.BindGroupLayouts.Length = 0 then
                    invalidArg "desc" "cube sampling needs a bind group layout for set 0"
                let set0 = layouts.[desc.BindGroupLayouts.[0].Id]
                for struct (tb, sb) in cubePairs do
                    if not (hasFragmentBinding set0 tb BindingType.SampledTexture) then
                        invalidArg "desc" (sprintf "cube texture binding %d must be a fragment-visible SampledTexture in set 0" tb)
                    if not (hasFragmentBinding set0 sb BindingType.Sampler) then
                        invalidArg "desc" (sprintf "cube sampler binding %d must be a fragment-visible Sampler in set 0" sb)
                    if Array.contains tb vertex.Compiled.FlatTextures || Array.contains sb vertex.Compiled.FlatTextures then
                        invalidArg "desc" (sprintf "cube bindings %d and %d conflict with a vertex shader texture" tb sb)

            withAutoreleasePool (fun () ->
                let rpd = allocInit "MTLRenderPipelineDescriptor"
                try
                    msgSend_Void_IntPtr(rpd, Sel.setVertexFunction.Value, vertex.Function)
                    match fragment with
                    | Some f -> msgSend_Void_IntPtr(rpd, Sel.setFragmentFunction.Value, f.Function)
                    | Option.None -> ()

                    // Vertex descriptor (mapped to buffer indices VertexBufferBase + slot)
                    if desc.VertexBuffers.Length > 0 then
                        let vd = allocInit "MTLVertexDescriptor"
                        try
                            let attrsArr = msgSend_IntPtr(vd, Sel.attributes.Value)
                            let layoutsArr = msgSend_IntPtr(vd, Sel.layouts.Value)
                            desc.VertexBuffers |> Array.iteri (fun vbIdx vb ->
                                let mtlBufIdx = unativeint (VertexBufferBase + vbIdx)
                                let layDesc = msgSend_IntPtr_NUInt(layoutsArr, Sel.objectAtIndexedSubscript.Value, mtlBufIdx)
                                if vb.ArrayStride = 0UL then
                                    msgSend_Void_NUInt(layDesc, Sel.setStride.Value, 4un)
                                    msgSend_Void_NUInt(layDesc, Sel.setStepFunction.Value, MTLVertexStepFunctionConstant)
                                    msgSend_Void_NUInt(layDesc, Sel.setStepRate.Value, 0un)
                                else
                                    msgSend_Void_NUInt(layDesc, Sel.setStride.Value, unativeint vb.ArrayStride)
                                    let stepFn =
                                        match vb.StepMode with
                                        | VertexStepMode.Vertex -> MTLVertexStepFunctionPerVertex
                                        | VertexStepMode.Instance -> MTLVertexStepFunctionPerInstance
                                    msgSend_Void_NUInt(layDesc, Sel.setStepFunction.Value, stepFn)
                                    msgSend_Void_NUInt(layDesc, Sel.setStepRate.Value, 1un)
                                for a in vb.Attributes do
                                    let aDesc = msgSend_IntPtr_NUInt(attrsArr, Sel.objectAtIndexedSubscript.Value, unativeint a.ShaderLocation)
                                    msgSend_Void_NUInt(aDesc, Sel.setFormat.Value, mtlVertexFormat a.Format)
                                    msgSend_Void_NUInt(aDesc, Sel.setOffset.Value, unativeint a.Offset)
                                    msgSend_Void_NUInt(aDesc, Sel.setBufferIndex.Value, mtlBufIdx))
                            msgSend_Void_IntPtr(rpd, Sel.setVertexDescriptor.Value, vd)
                        finally
                            release vd

                    // Color attachments
                    let colorAtts = msgSend_IntPtr(rpd, Sel.colorAttachments.Value)
                    desc.Targets |> Array.iteri (fun i target ->
                        let ca = msgSend_IntPtr_NUInt(colorAtts, Sel.objectAtIndexedSubscript.Value, unativeint i)
                        msgSend_Void_NUInt(ca, Sel.setPixelFormat.Value, mtlPixelFormat target.Format)
                        msgSend_Void_NUInt(ca, Sel.setWriteMask.Value, mtlColorWriteMask target.WriteMask)
                        match target.Blend with
                        | Some bl ->
                            msgSend_Void_Byte(ca, Sel.setBlendingEnabled.Value, 1uy)
                            msgSend_Void_NUInt(ca, Sel.setSourceRGBBlendFactor.Value, mtlBlendFactor bl.Color.SrcFactor)
                            msgSend_Void_NUInt(ca, Sel.setDestinationRGBBlendFactor.Value, mtlBlendFactor bl.Color.DstFactor)
                            msgSend_Void_NUInt(ca, Sel.setRgbBlendOperation.Value, mtlBlendOp bl.Color.Operation)
                            msgSend_Void_NUInt(ca, Sel.setSourceAlphaBlendFactor.Value, mtlBlendFactor bl.Alpha.SrcFactor)
                            msgSend_Void_NUInt(ca, Sel.setDestinationAlphaBlendFactor.Value, mtlBlendFactor bl.Alpha.DstFactor)
                            msgSend_Void_NUInt(ca, Sel.setAlphaBlendOperation.Value, mtlBlendOp bl.Alpha.Operation)
                        | Option.None ->
                            msgSend_Void_Byte(ca, Sel.setBlendingEnabled.Value, 0uy))

                    // Depth / Stencil formats
                    match desc.DepthStencil with
                    | Some ds ->
                        let pf = mtlPixelFormat ds.Format
                        msgSend_Void_NUInt(rpd, Sel.setDepthAttachmentPixelFormat.Value, pf)
                        if hasStencil ds.Format then
                            msgSend_Void_NUInt(rpd, Sel.setStencilAttachmentPixelFormat.Value, pf)
                    | Option.None -> ()

                    let mutable errPtr = 0n
                    let pso = msgSend_IntPtr_IntPtr_OutPtr(device, Sel.newRenderPipelineStateWithDescriptor_error.Value, rpd, &errPtr)
                    if pso = 0n then
                        Error (sprintf "Metal newRenderPipelineState failed: %s" (nsErrorDescription errPtr))
                    else
                        let dss = this.CreateDepthStencilState(desc.DepthStencil, stencilOpt)
                        let id = allocId ()
                        renderPipes.[id] <- {
                            PipelineState = pso
                            DepthStencilState = dss
                            Primitive = desc.Primitive
                            VertMaps = vertex.Compiled.BindingMaps
                            FragMaps = fragment |> Option.map (fun f -> f.Compiled.BindingMaps)
                            CubePairs = cubePairs
                            FlatTextures = flatTextures
                        }
                        Ok { Id = id }
                finally
                    release rpd)
        with ex ->
            Error (sprintf "CreateRenderPipeline: %s" ex.Message)

    member private _.BindGroupToRenderEncoder(rce: nativeint, pipe: RenderPipeObj, setIndex: uint32, go: GroupObj) =
        let setI = int setIndex
        let vMaps = pipe.VertMaps
        for e in go.Entries do
            let key = struct (setI, int e.Binding)
            match e.Resource with
            | BufferBinding(buf, off, _) ->
                let bo = buffers.[buf.Id]
                match vMaps.Buffers.TryGetValue key with
                | true, vSlot ->
                    msgSend_Void_IntPtr_NUInt_NUInt(rce, Sel.setVertexBuffer_offset_atIndex.Value, bo.Handle, unativeint off, unativeint vSlot)
                | _ -> ()
                match pipe.FragMaps with
                | Some fMaps ->
                    match fMaps.Buffers.TryGetValue key with
                    | true, fSlot ->
                        msgSend_Void_IntPtr_NUInt_NUInt(rce, Sel.setFragmentBuffer_offset_atIndex.Value, bo.Handle, unativeint off, unativeint fSlot)
                    | _ -> ()
                | Option.None -> ()
            | TextureViewBinding v ->
                let vo = views.[v.Id]
                match vMaps.Textures.TryGetValue key with
                | true, vSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setVertexTexture_atIndex.Value, vo.Handle, unativeint vSlot)
                | _ -> ()
                match pipe.FragMaps with
                | Some fMaps ->
                    match fMaps.Textures.TryGetValue key with
                    | true, fSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setFragmentTexture_atIndex.Value, vo.Handle, unativeint fSlot)
                    | _ -> ()
                | Option.None -> ()
            | SamplerBinding s ->
                let so = samplers.[s.Id]
                match vMaps.Samplers.TryGetValue key with
                | true, vSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setVertexSamplerState_atIndex.Value, so.Handle, unativeint vSlot)
                | _ -> ()
                match pipe.FragMaps with
                | Some fMaps ->
                    match fMaps.Samplers.TryGetValue key with
                    | true, fSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setFragmentSamplerState_atIndex.Value, so.Handle, unativeint fSlot)
                    | _ -> ()
                | Option.None -> ()
            | CombinedImageSamplerBinding(v, s) ->
                let vo = views.[v.Id]
                let so = samplers.[s.Id]
                match vMaps.Textures.TryGetValue key with
                | true, vSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setVertexTexture_atIndex.Value, vo.Handle, unativeint vSlot)
                | _ -> ()
                match vMaps.Samplers.TryGetValue key with
                | true, vSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setVertexSamplerState_atIndex.Value, so.Handle, unativeint vSlot)
                | _ -> ()
                match pipe.FragMaps with
                | Some fMaps ->
                    match fMaps.Textures.TryGetValue key with
                    | true, fSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setFragmentTexture_atIndex.Value, vo.Handle, unativeint fSlot)
                    | _ -> ()
                    match fMaps.Samplers.TryGetValue key with
                    | true, fSlot -> msgSend_Void_IntPtr_NUInt(rce, Sel.setFragmentSamplerState_atIndex.Value, so.Handle, unativeint fSlot)
                    | _ -> ()
                | Option.None -> ()

    member private _.BindGroupToComputeEncoder(cce: nativeint, pipe: ComputePipeObj, setIndex: uint32, go: GroupObj) =
        let setI = int setIndex
        let cMaps = pipe.CompMaps
        for e in go.Entries do
            let key = struct (setI, int e.Binding)
            match e.Resource with
            | BufferBinding(buf, off, _) ->
                let bo = buffers.[buf.Id]
                match cMaps.Buffers.TryGetValue key with
                | true, cSlot -> msgSend_Void_IntPtr_NUInt_NUInt(cce, Sel.setBuffer_offset_atIndex.Value, bo.Handle, unativeint off, unativeint cSlot)
                | _ -> ()
            | TextureViewBinding v ->
                let vo = views.[v.Id]
                match cMaps.Textures.TryGetValue key with
                | true, cSlot -> msgSend_Void_IntPtr_NUInt(cce, Sel.setTexture_atIndex.Value, vo.Handle, unativeint cSlot)
                | _ -> ()
            | SamplerBinding s ->
                let so = samplers.[s.Id]
                match cMaps.Samplers.TryGetValue key with
                | true, cSlot -> msgSend_Void_IntPtr_NUInt(cce, Sel.setSamplerState_atIndex.Value, so.Handle, unativeint cSlot)
                | _ -> ()
            | CombinedImageSamplerBinding(v, s) ->
                let vo = views.[v.Id]
                let so = samplers.[s.Id]
                match cMaps.Textures.TryGetValue key with
                | true, cSlot -> msgSend_Void_IntPtr_NUInt(cce, Sel.setTexture_atIndex.Value, vo.Handle, unativeint cSlot)
                | _ -> ()
                match cMaps.Samplers.TryGetValue key with
                | true, cSlot -> msgSend_Void_IntPtr_NUInt(cce, Sel.setSamplerState_atIndex.Value, so.Handle, unativeint cSlot)
                | _ -> ()

    member private _.WriteTextureLayerSpan(texture: GpuTexture, layer: uint32, span: ReadOnlySpan<byte>, pitch: uint32, x: uint32, y: uint32, width: uint32, height: uint32) =
        let t = textures.[texture.Id]
        let bpp = bytesPerPixel t.Format
        let rowBytes = if pitch = 0u then width * bpp else pitch
        let bytesPerImage = rowBytes * height
        let region = MTLRegion(uint64 x, uint64 y, 0UL, uint64 width, uint64 height, 1UL)
        // Pin contiguous slice directly via fixed pointer
        let arr = span.ToArray()
        let h = GCHandle.Alloc(arr, GCHandleType.Pinned)
        try
            msgSend_Void_Region_NUInt_NUInt_IntPtr_NUInt_NUInt(
                t.Handle,
                Sel.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage.Value,
                region, 0un, unativeint layer,
                h.AddrOfPinnedObject(), unativeint rowBytes, unativeint bytesPerImage)
        finally
            h.Free()

    interface IGpuDevice with
        member _.DeviceName = devName

        member _.CreateBuffer(desc: BufferDescriptor) =
            // MTLResourceStorageModeShared = Apple Silicon Unified Memory (true zero-copy CPU<->GPU!)
            let sz = max 4UL desc.Size
            let handle = msgSend_IntPtr_NUInt_NUInt(device, Sel.newBufferWithLength_options.Value, unativeint sz, MTLResourceStorageModeShared)
            if handle = 0n then failwithf "Metal: newBufferWithLength(%d) failed" sz
            let contents = msgSend_IntPtr(handle, Sel.contents.Value)
            let id = allocId ()
            buffers.[id] <- { Handle = handle; Contents = contents; Size = sz }
            { Id = id }

        member _.DestroyBuffer(buf: GpuBuffer) =
            match buffers.TryGetValue buf.Id with
            | true, obj ->
                buffers.Remove buf.Id |> ignore
                release obj.Handle
            | _ -> ()

        member _.WriteBuffer(buf: GpuBuffer, offset: uint64, data: byte[]) =
            if data.Length > 0 then
                let obj = buffers.[buf.Id]
                Marshal.Copy(data, 0, obj.Contents + nativeint offset, data.Length)

        member _.ReadBuffer(buf: GpuBuffer, offset: uint64, dst: byte[]) =
            if dst.Length > 0 then
                let obj = buffers.[buf.Id]
                Marshal.Copy(obj.Contents + nativeint offset, dst, 0, dst.Length)
#if !RBT
        member _.ReadBufferSpan(buf: GpuBuffer, offset: uint64, dst: System.Span<byte>) =
            if dst.Length > 0 then
                let obj = buffers.[buf.Id]
                System.ReadOnlySpan<byte>((obj.Contents + nativeint offset).ToPointer(), dst.Length).CopyTo(dst)
#endif

        member _.CreateTexture(desc: TextureDescriptor) =
            let cube = desc.Dimension = TextureDimension.Cube
            if cube && not (CubeRules.validTexture desc) then
                invalidArg "desc" "Unsupported cube texture descriptor"
            withAutoreleasePool (fun () ->
                let td = allocInit "MTLTextureDescriptor"
                try
                    let w = max 1u desc.Width
                    let h = max 1u desc.Height
                    let d = if desc.Dimension = TextureDimension.D3 then max 1u desc.DepthOrArrayLayers else 1u
                    let layers = if desc.Dimension = TextureDimension.D3 then 1u else max 1u desc.DepthOrArrayLayers
                    let mips = max 1u desc.MipLevelCount
                    let texType =
                        match desc.Dimension with
                        | D1 -> MTLTextureType1D
                        | D2 -> if layers > 1u then MTLTextureType2DArray else MTLTextureType2D
                        | D3 -> MTLTextureType3D
                        | TextureDimension.Cube -> MTLTextureTypeCube
                    msgSend_Void_NUInt(td, Sel.setTextureType.Value, texType)
                    msgSend_Void_NUInt(td, Sel.setPixelFormat.Value, mtlPixelFormat desc.Format)
                    msgSend_Void_NUInt(td, Sel.setWidth.Value, unativeint w)
                    msgSend_Void_NUInt(td, Sel.setHeight.Value, unativeint h)
                    msgSend_Void_NUInt(td, Sel.setDepth.Value, unativeint d)
                    msgSend_Void_NUInt(td, Sel.setMipmapLevelCount.Value, unativeint mips)
                    if texType = MTLTextureType2DArray then
                        msgSend_Void_NUInt(td, Sel.setArrayLength.Value, unativeint layers)
                    let mutable usage = MTLTextureUsageUnknown
                    if desc.Usage.HasFlag TextureUsage.TextureBinding then usage <- usage ||| MTLTextureUsageShaderRead
                    if desc.Usage.HasFlag TextureUsage.StorageBinding then usage <- usage ||| MTLTextureUsageShaderRead ||| MTLTextureUsageShaderWrite
                    if desc.Usage.HasFlag TextureUsage.RenderAttachment then usage <- usage ||| MTLTextureUsageRenderTarget
                    if not (isDepthFormat desc.Format) then
                        usage <- usage ||| MTLTextureUsagePixelFormatView
                    if usage = MTLTextureUsageUnknown then usage <- MTLTextureUsageShaderRead
                    msgSend_Void_NUInt(td, Sel.setUsage.Value, usage)
                    // Shared storage for color textures (allows zero-staging CPU replaceRegion/getBytes on Apple Silicon),
                    // Private storage for depth/stencil textures (required by Metal on Apple Silicon!).
                    let storageMode = if isDepthFormat desc.Format then MTLStorageModePrivate else MTLStorageModeShared
                    msgSend_Void_NUInt(td, Sel.setStorageMode.Value, storageMode)

                    let handle = msgSend_IntPtr_IntPtr(device, Sel.newTextureWithDescriptor.Value, td)
                    if handle = 0n then failwithf "Metal: newTextureWithDescriptor failed (%dx%d fmt=%A)" w h desc.Format

                    if cube then
                        // Zero all 6 faces to satisfy CubeRules contract
                        let bpp = bytesPerPixel desc.Format
                        let faceBytes = int (w * h * bpp)
                        let zeros = Array.zeroCreate<byte> faceBytes
                        let pin = GCHandle.Alloc(zeros, GCHandleType.Pinned)
                        try
                            let region = MTLRegion(0UL, 0UL, 0UL, uint64 w, uint64 h, 1UL)
                            for face in 0u .. 5u do
                                msgSend_Void_Region_NUInt_NUInt_IntPtr_NUInt_NUInt(
                                    handle,
                                    Sel.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage.Value,
                                    region, 0un, unativeint face,
                                    pin.AddrOfPinnedObject(), unativeint (w * bpp), unativeint faceBytes)
                        finally
                            pin.Free()

                    let id = allocId ()
                    textures.[id] <- {
                        Handle = handle; Format = desc.Format
                        Width = w; Height = h; Depth = d; Mips = mips; Layers = layers; Desc = desc
                    }
                    { Id = id }
                finally
                    release td)

        member _.DestroyTexture(tex: GpuTexture) =
            match textures.TryGetValue tex.Id with
            | true, obj ->
                textures.Remove tex.Id |> ignore
                release obj.Handle
            | _ -> ()

        member _.WriteTexture(tex: GpuTexture, data: byte[], bytesPerRow: uint32, width: uint32, height: uint32) =
            let t = textures.[tex.Id]
            rejectCube "WriteTexture" (isCube t)
            let bpp = bytesPerPixel t.Format
            let rowBytes = if bytesPerRow = 0u then width * bpp else bytesPerRow
            let region = MTLRegion(0UL, 0UL, 0UL, uint64 width, uint64 height, 1UL)
            let pin = GCHandle.Alloc(data, GCHandleType.Pinned)
            try
                msgSend_Void_Region_NUInt_NUInt_IntPtr_NUInt_NUInt(
                    t.Handle,
                    Sel.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage.Value,
                    region, 0un, 0un,
                    pin.AddrOfPinnedObject(), unativeint rowBytes, unativeint (rowBytes * height))
            finally
                pin.Free()

        member _.CreateTextureView(tex: GpuTexture, desc: TextureViewDescriptor) =
            let t = textures.[tex.Id]
            let cube = isCube t
            if cube && not (CubeRules.validView t.Desc desc) then
                invalidArg "desc" "Cube texture views must cover the whole cube in its own format"
            let fmt = defaultArg desc.Format t.Format
            let mipCount = if desc.MipLevelCount = 0u then t.Mips - desc.BaseMipLevel else desc.MipLevelCount
            let layerCount = if desc.ArrayLayerCount = 0u then t.Layers - desc.BaseArrayLayer else desc.ArrayLayerCount
            let needsViewObj =
                fmt <> t.Format
                || desc.BaseMipLevel <> 0u
                || mipCount <> t.Mips
                || desc.BaseArrayLayer <> 0u
                || layerCount <> t.Layers
            let handle, owns =
                if not needsViewObj then
                    t.Handle, false
                else
                    let texType =
                        if cube then MTLTextureTypeCube
                        elif t.Depth > 1u then MTLTextureType3D
                        elif t.Layers > 1u && layerCount > 1u then MTLTextureType2DArray
                        else MTLTextureType2D
                    let v =
                        msgSend_IntPtr_NUInt_NUInt_NSRange_NSRange(
                            t.Handle,
                            Sel.newTextureViewWithPixelFormat_textureType_levels_slices.Value,
                            mtlPixelFormat fmt,
                            texType,
                            NSRange(uint64 desc.BaseMipLevel, uint64 mipCount),
                            NSRange(uint64 desc.BaseArrayLayer, uint64 layerCount))
                    if v = 0n then failwith "Metal: newTextureViewWithPixelFormat failed"
                    v, true
            let id = allocId ()
            views.[id] <- {
                Handle = handle; OwnsHandle = owns; TextureId = tex.Id
                Format = fmt; Width = t.Width; Height = t.Height; IsCube = cube
            }
            { Id = id }

        member _.DestroyTextureView(view: GpuTextureView) =
            match views.TryGetValue view.Id with
            | true, obj ->
                views.Remove view.Id |> ignore
                if obj.OwnsHandle then release obj.Handle
            | _ -> ()

        member _.CreateSampler(desc: SamplerDescriptor) =
            withAutoreleasePool (fun () ->
                let sd = allocInit "MTLSamplerDescriptor"
                try
                    msgSend_Void_NUInt(sd, Sel.setMinFilter.Value, mtlFilter desc.MinFilter)
                    msgSend_Void_NUInt(sd, Sel.setMagFilter.Value, mtlFilter desc.MagFilter)
                    msgSend_Void_NUInt(sd, Sel.setMipFilter.Value, mtlMipFilter desc.MipmapFilter)
                    msgSend_Void_NUInt(sd, Sel.setSAddressMode.Value, mtlAddressMode desc.AddressModeU)
                    msgSend_Void_NUInt(sd, Sel.setTAddressMode.Value, mtlAddressMode desc.AddressModeV)
                    msgSend_Void_NUInt(sd, Sel.setRAddressMode.Value, mtlAddressMode desc.AddressModeW)
                    let aniso = max 1 (min 16 (int (MathF.Round(desc.MaxAnisotropy))))
                    msgSend_Void_NUInt(sd, Sel.setMaxAnisotropy.Value, unativeint aniso)
                    match desc.Compare with
                    | Some cmp -> msgSend_Void_NUInt(sd, Sel.setCompareFunction.Value, mtlCompare cmp)
                    | Option.None -> msgSend_Void_NUInt(sd, Sel.setCompareFunction.Value, MTLCompareFunctionNever)
                    msgSend_Void_Float(sd, Sel.setLodMinClamp.Value, 0.0f)
                    msgSend_Void_Float(sd, Sel.setLodMaxClamp.Value, 1000.0f)
                    let handle = msgSend_IntPtr_IntPtr(device, Sel.newSamplerStateWithDescriptor.Value, sd)
                    if handle = 0n then failwith "Metal: newSamplerStateWithDescriptor failed"
                    let id = allocId ()
                    samplers.[id] <- { Handle = handle; CubeEligible = CubeRules.validSampler desc }
                    { Id = id }
                finally
                    release sd)

        member _.DestroySampler(s: GpuSampler) =
            match samplers.TryGetValue s.Id with
            | true, obj ->
                samplers.Remove s.Id |> ignore
                release obj.Handle
            | _ -> ()

        member this.CreateShaderModule(desc: ShaderModuleDescriptor) =
            let kernelRes =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bytes -> Gpu.IrBinary.decode bytes
            match kernelRes with
            | Error e -> Error e
            | Ok k ->
                match MslCompiler.compile k with
                | Error e -> Error e
                | Ok compiled ->
                    match this.CompileLibraryCached(compiled.Source) with
                    | Error e -> Error e
                    | Ok lib ->
                        withAutoreleasePool (fun () ->
                            let fnName = nsString compiled.EntryName
                            let fn = msgSend_IntPtr_IntPtr(lib, Sel.newFunctionWithName.Value, fnName)
                            if fn = 0n then
                                Error (sprintf "Metal: newFunctionWithName('%s') returned null" compiled.EntryName)
                            else
                                let localSize =
                                    match k.Stage with
                                    | Gpu.Ir.Stage.Compute (x, y, z) -> (x, y, z)
                                    | _ -> (1, 1, 1)
                                let id = allocId ()
                                shaders.[id] <- { Library = lib; Function = fn; Compiled = compiled; LocalSize = localSize }
                                Ok { Id = id })

        member _.DestroyShaderModule(sm: GpuShaderModule) =
            match shaders.TryGetValue sm.Id with
            | true, obj ->
                shaders.Remove sm.Id |> ignore
                release obj.Function
                // Library is owned by mslLibCache and released on Dispose
            | _ -> ()

        member _.CreateBindGroupLayout(desc: BindGroupLayoutDescriptor) =
            let map = Dictionary<uint32, BindGroupLayoutEntry>()
            for e in desc.Entries do map.[e.Binding] <- e
            let id = allocId ()
            layouts.[id] <- { Entries = map }
            { Id = id }

        member _.DestroyBindGroupLayout(l: GpuBindGroupLayout) =
            layouts.Remove l.Id |> ignore

        member _.CreateBindGroup(desc: BindGroupDescriptor) =
            let lo = layouts.[desc.Layout.Id]
            let cubeSlots = ResizeArray<uint32>()
            let cubeSamplers = ResizeArray<uint32>()
            for e in desc.Entries do
                cubeSlots.Remove e.Binding |> ignore
                cubeSamplers.Remove e.Binding |> ignore
                match e.Resource with
                | TextureViewBinding v when views.[v.Id].IsCube ->
                    if not (hasFragmentBinding lo e.Binding BindingType.SampledTexture) then
                        invalidArg "desc" (sprintf "binding %d: a cube view needs a fragment-visible SampledTexture binding" e.Binding)
                    cubeSlots.Add e.Binding
                | CombinedImageSamplerBinding(v, _) when views.[v.Id].IsCube ->
                    invalidArg "desc" (sprintf "binding %d: cube views cannot be used as combined image samplers" e.Binding)
                | SamplerBinding s when samplers.[s.Id].CubeEligible && hasFragmentBinding lo e.Binding BindingType.Sampler ->
                    cubeSamplers.Add e.Binding
                | _ -> ()
            let id = allocId ()
            groups.[id] <- {
                Layout = lo
                Entries = Array.copy desc.Entries
                CubeSlots = cubeSlots.ToArray()
                CubeSamplers = cubeSamplers.ToArray()
            }
            { Id = id }

        member _.DestroyBindGroup(bg: GpuBindGroup) =
            groups.Remove bg.Id |> ignore

        member this.CreateRenderPipeline(desc: RenderPipelineDescriptor) =
            this.CreateRenderPipelineInternal(desc, Option.None)

        member _.DestroyRenderPipeline(p: GpuRenderPipeline) =
            match renderPipes.TryGetValue p.Id with
            | true, obj ->
                renderPipes.Remove p.Id |> ignore
                release obj.PipelineState
                release obj.DepthStencilState
            | _ -> ()

        member _.CreateComputePipeline(desc: ComputePipelineDescriptor) =
            try
                let shader = shaders.[desc.Shader.Id]
                if shader.Compiled.CubePairs.Length > 0 then
                    invalidArg "desc" "cube textures can only be sampled in the fragment stage"
                withAutoreleasePool (fun () ->
                    let mutable errPtr = 0n
                    let pso = msgSend_IntPtr_IntPtr_OutPtr(device, Sel.newComputePipelineStateWithFunction_error.Value, shader.Function, &errPtr)
                    if pso = 0n then
                        Error (sprintf "Metal newComputePipelineState failed: %s" (nsErrorDescription errPtr))
                    else
                        let id = allocId ()
                        computePipes.[id] <- { PipelineState = pso; LocalSize = shader.LocalSize; CompMaps = shader.Compiled.BindingMaps }
                        Ok { Id = id })
            with ex ->
                Error (sprintf "CreateComputePipeline: %s" ex.Message)

        member _.DestroyComputePipeline(p: GpuComputePipeline) =
            match computePipes.TryGetValue p.Id with
            | true, obj ->
                computePipes.Remove p.Id |> ignore
                release obj.PipelineState
            | _ -> ()

        member this.CreateCommandEncoder() =
            let cb =
                withAutoreleasePool (fun () ->
                    let raw = msgSend_IntPtr(queue, Sel.commandBuffer.Value)
                    if raw = 0n then failwith "Metal: [MTLCommandQueue commandBuffer] returned null"
                    retain raw)

            { new IGpuCommandEncoder with
                member _.BeginRenderPass(rpDesc: RenderPassDescriptor) =
                    for ca in rpDesc.ColorAttachments do
                        rejectCube "A color attachment" views.[ca.View.Id].IsCube
                    match rpDesc.DepthStencilAttachment with
                    | Some da -> rejectCube "A depth-stencil attachment" views.[da.View.Id].IsCube
                    | Option.None -> ()

                    let mutable w = 1u
                    let mutable h = 1u
                    let rce =
                        withAutoreleasePool (fun () ->
                            let cls = objc_getClass("MTLRenderPassDescriptor")
                            let rpd = msgSend_IntPtr(cls, Sel.renderPassDescriptor.Value)
                            let colorAtts = msgSend_IntPtr(rpd, Sel.colorAttachments.Value)
                            rpDesc.ColorAttachments |> Array.iteri (fun i ca ->
                                let vo = views.[ca.View.Id]
                                w <- vo.Width; h <- vo.Height
                                let att = msgSend_IntPtr_NUInt(colorAtts, Sel.objectAtIndexedSubscript.Value, unativeint i)
                                msgSend_Void_IntPtr(att, Sel.setTexture.Value, vo.Handle)
                                msgSend_Void_NUInt(att, Sel.setLoadAction.Value, mtlLoadAction ca.LoadOp)
                                msgSend_Void_NUInt(att, Sel.setStoreAction.Value, mtlStoreAction ca.StoreOp)
                                if ca.LoadOp = LoadOp.Clear then
                                    let cc = MTLClearColor(double ca.ClearValue.R, double ca.ClearValue.G, double ca.ClearValue.B, double ca.ClearValue.A)
                                    msgSend_Void_ClearColor(att, Sel.setClearColor.Value, cc))
                            match rpDesc.DepthStencilAttachment with
                            | Some da ->
                                let vo = views.[da.View.Id]
                                w <- vo.Width; h <- vo.Height
                                let dAtt = msgSend_IntPtr(rpd, Sel.depthAttachment.Value)
                                msgSend_Void_IntPtr(dAtt, Sel.setTexture.Value, vo.Handle)
                                msgSend_Void_NUInt(dAtt, Sel.setLoadAction.Value, mtlLoadAction da.DepthLoadOp)
                                msgSend_Void_NUInt(dAtt, Sel.setStoreAction.Value, mtlStoreAction da.DepthStoreOp)
                                if da.DepthLoadOp = LoadOp.Clear then
                                    msgSend_Void_Double(dAtt, Sel.setClearDepth.Value, double da.DepthClearValue)
                                if hasStencil vo.Format then
                                    let sAtt = msgSend_IntPtr(rpd, Sel.stencilAttachment.Value)
                                    msgSend_Void_IntPtr(sAtt, Sel.setTexture.Value, vo.Handle)
                                    msgSend_Void_NUInt(sAtt, Sel.setLoadAction.Value, mtlLoadAction da.StencilLoadOp)
                                    msgSend_Void_NUInt(sAtt, Sel.setStoreAction.Value, mtlStoreAction da.StencilStoreOp)
                                    if da.StencilLoadOp = LoadOp.Clear then
                                        msgSend_Void_UInt32(sAtt, Sel.setClearStencil.Value, da.StencilClearValue)
                            | Option.None -> ()
                            let enc = msgSend_IntPtr_IntPtr(cb, Sel.renderCommandEncoderWithDescriptor.Value, rpd)
                            if enc = 0n then failwith "Metal: renderCommandEncoderWithDescriptor returned null"
                            retain enc)

                    // Set default full-target viewport & scissor & stencil ref 0
                    msgSend_Void_Viewport(rce, Sel.setViewport.Value, MTLViewport(0.0, 0.0, double w, double h, 0.0, 1.0))
                    msgSend_Void_ScissorRect(rce, Sel.setScissorRect.Value, MTLScissorRect(0UL, 0UL, uint64 w, uint64 h))
                    msgSend_Void_UInt32(rce, Sel.setStencilReferenceValue.Value, 0u)

                    let mutable boundPipe : RenderPipeObj option = Option.None
                    let boundGroups = Dictionary<uint32, GroupObj>()
                    let mutable bindingsDirty = true
                    let mutable cubesChecked = false
                    let mutable idxBuf : nativeint = 0n
                    let mutable idxType : unativeint = MTLIndexTypeUInt32
                    let mutable idxOff : uint64 = 0UL
                    let mutable idxStride : uint64 = 4UL
                    let mutable ended = false

                    let flushBindingsAndCheckCubes () =
                        match boundPipe with
                        | Some p ->
                            if bindingsDirty then
                                for kv in boundGroups do
                                    this.BindGroupToRenderEncoder(rce, p, kv.Key, kv.Value)
                                bindingsDirty <- false
                            if not cubesChecked then
                                let g0 = match boundGroups.TryGetValue 0u with true, g -> Some g | _ -> Option.None
                                checkCubeBindings p g0
                                cubesChecked <- true
                        | Option.None -> ()

                    { new IGpuRenderPass with
                        member _.SetPipeline(p) =
                            let po = renderPipes.[p.Id]
                            boundPipe <- Some po
                            bindingsDirty <- true
                            cubesChecked <- false
                            msgSend_Void_IntPtr(rce, Sel.setRenderPipelineState.Value, po.PipelineState)
                            if po.DepthStencilState <> 0n then
                                msgSend_Void_IntPtr(rce, Sel.setDepthStencilState.Value, po.DepthStencilState)
                            msgSend_Void_NUInt(rce, Sel.setFrontFacingWinding.Value, mtlWinding po.Primitive.FrontFace)
                            msgSend_Void_NUInt(rce, Sel.setCullMode.Value, mtlCullMode po.Primitive.CullMode)

                        member _.SetBindGroup(slot, bg) =
                            let go = groups.[bg.Id]
                            if slot <> 0u && go.CubeSlots.Length > 0 then
                                invalidArg "slot" "cube textures are only supported in set 0"
                            boundGroups.[slot] <- go
                            bindingsDirty <- true
                            if slot = 0u then cubesChecked <- false

                        member _.SetVertexBuffer(slot, buf, off) =
                            let bo = buffers.[buf.Id]
                            msgSend_Void_IntPtr_NUInt_NUInt(
                                rce, Sel.setVertexBuffer_offset_atIndex.Value,
                                bo.Handle, unativeint off, unativeint (VertexBufferBase + int slot))

                        member _.SetIndexBuffer(buf, fmt, off) =
                            idxBuf <- buffers.[buf.Id].Handle
                            idxOff <- off
                            match fmt with
                            | IndexFormat.Uint16 -> idxType <- MTLIndexTypeUInt16; idxStride <- 2UL
                            | IndexFormat.Uint32 -> idxType <- MTLIndexTypeUInt32; idxStride <- 4UL

                        member _.SetViewport(x, y, vw, vh, minD, maxD) =
                            msgSend_Void_Viewport(rce, Sel.setViewport.Value, MTLViewport(double x, double y, double vw, double vh, double minD, double maxD))

                        member _.SetScissorRect(x, y, sw, sh) =
                            msgSend_Void_ScissorRect(rce, Sel.setScissorRect.Value, MTLScissorRect(uint64 x, uint64 y, uint64 sw, uint64 sh))

                        member _.SetBlendConstant(c) =
                            msgSend_Void_Float_Float_Float_Float(rce, Sel.setBlendColorRed_green_blue_alpha.Value, c.R, c.G, c.B, c.A)

                        member _.SetStencilReference(refVal) =
                            msgSend_Void_UInt32(rce, Sel.setStencilReferenceValue.Value, refVal &&& 0xFFu)

                        member _.Draw(vertCount, instCount, firstVert, firstInst) =
                            flushBindingsAndCheckCubes ()
                            if vertCount > 0u && instCount > 0u then
                                let prim =
                                    match boundPipe with
                                    | Some p -> mtlPrimitiveType p.Primitive.Topology
                                    | Option.None -> MTLPrimitiveTypeTriangle
                                msgSend_DrawPrimitives(
                                    rce, Sel.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance.Value,
                                    prim, unativeint firstVert, unativeint vertCount,
                                    unativeint instCount, unativeint firstInst)

                        member _.DrawIndexed(idxCount, instCount, firstIdx, baseVert, firstInst) =
                            flushBindingsAndCheckCubes ()
                            if idxCount > 0u && instCount > 0u then
                                let prim =
                                    match boundPipe with
                                    | Some p -> mtlPrimitiveType p.Primitive.Topology
                                    | Option.None -> MTLPrimitiveTypeTriangle
                                let byteOff = idxOff + uint64 firstIdx * idxStride
                                msgSend_DrawIndexedPrimitives(
                                    rce, Sel.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance.Value,
                                    prim, unativeint idxCount, idxType, idxBuf, unativeint byteOff,
                                    unativeint instCount, nativeint baseVert, unativeint firstInst)

                        member _.End() =
                            if not ended then
                                ended <- true
                                msgSend_Void(rce, Sel.endEncoding.Value)
                                release rce

                      interface IStencilRenderPass with
                        member _.SetStencilReferences(front, back) =
                            msgSend_Void_UInt32_UInt32(rce, Sel.setStencilFrontReferenceValue_backReferenceValue.Value, uint32 front, uint32 back)

                      interface IDepthBiasRenderPass with
                        member _.SetDepthBias(constantFactor, slopeFactor) =
                            msgSend_Void_Float_Float_Float(rce, Sel.setDepthBias_slopeScale_clamp.Value, constantFactor, slopeFactor, 0.0f) }

                member _.BeginComputePass(_label) =
                    let cce =
                        withAutoreleasePool (fun () ->
                            let enc = msgSend_IntPtr(cb, Sel.computeCommandEncoder.Value)
                            if enc = 0n then failwith "Metal: computeCommandEncoder returned null"
                            retain enc)
                    let mutable boundComp : ComputePipeObj option = Option.None
                    let compGroups = Dictionary<uint32, GroupObj>()
                    let mutable compDirty = true
                    let mutable ended = false
                    { new IGpuComputePass with
                        member _.SetPipeline(p) =
                            let po = computePipes.[p.Id]
                            boundComp <- Some po
                            compDirty <- true
                            msgSend_Void_IntPtr(cce, Sel.setComputePipelineState.Value, po.PipelineState)
                        member _.SetBindGroup(slot, bg) =
                            let go = groups.[bg.Id]
                            if go.CubeSlots.Length > 0 then
                                invalidArg "bg" "cube textures are not supported in compute passes"
                            compGroups.[slot] <- go
                            compDirty <- true
                        member _.DispatchWorkgroups(gx, gy, gz) =
                            match boundComp with
                            | Some po ->
                                if compDirty then
                                    for kv in compGroups do
                                        this.BindGroupToComputeEncoder(cce, po, kv.Key, kv.Value)
                                    compDirty <- false
                                if gx > 0u && gy > 0u && gz > 0u then
                                    let (lx, ly, lz) = po.LocalSize
                                    msgSend_DispatchThreadgroups(
                                        cce, Sel.dispatchThreadgroups_threadsPerThreadgroup.Value,
                                        MTLSize(uint64 gx, uint64 gy, uint64 gz),
                                        MTLSize(uint64 lx, uint64 ly, uint64 lz))
                            | Option.None -> ()
                        member _.End() =
                            if not ended then
                                ended <- true
                                msgSend_Void(cce, Sel.endEncoding.Value)
                                release cce }

                member _.PrepareSampledTexture(_tex) =
                    // Metal tracks texture hazards automatically across encoders.
                    ()

                member _.CopyBufferToBuffer(src, srcOff, dst, dstOff, size) =
                    if size > 0UL then
                        withAutoreleasePool (fun () ->
                            let bce = msgSend_IntPtr(cb, Sel.blitCommandEncoder.Value)
                            msgSend_BlitBufToBuf(
                                bce, Sel.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size.Value,
                                buffers.[src.Id].Handle, unativeint srcOff,
                                buffers.[dst.Id].Handle, unativeint dstOff, unativeint size)
                            msgSend_Void(bce, Sel.endEncoding.Value))

                member _.CopyBufferToTexture(src, srcOff, bytesPerRow, dst, x, y, w, h) =
                    let t = textures.[dst.Id]
                    rejectCube "CopyBufferToTexture" (isCube t)
                    let bpp = bytesPerPixel t.Format
                    let rowBytes = if bytesPerRow = 0u then w * bpp else bytesPerRow
                    withAutoreleasePool (fun () ->
                        let bce = msgSend_IntPtr(cb, Sel.blitCommandEncoder.Value)
                        msgSend_BlitBufToTex(
                            bce, Sel.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin.Value,
                            buffers.[src.Id].Handle, unativeint srcOff, unativeint rowBytes, unativeint (rowBytes * h),
                            MTLSize(uint64 w, uint64 h, 1UL), t.Handle, 0un, 0un, MTLOrigin(uint64 x, uint64 y, 0UL))
                        msgSend_Void(bce, Sel.endEncoding.Value))

                member _.CopyTextureToBuffer(src, x, y, w, h, dst, dstOff, bytesPerRow) =
                    let t = textures.[src.Id]
                    rejectCube "CopyTextureToBuffer" (isCube t)
                    let bpp = bytesPerPixel t.Format
                    let rowBytes = if bytesPerRow = 0u then w * bpp else bytesPerRow
                    withAutoreleasePool (fun () ->
                        let bce = msgSend_IntPtr(cb, Sel.blitCommandEncoder.Value)
                        msgSend_BlitTexToBuf(
                            bce, Sel.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage.Value,
                            t.Handle, 0un, 0un, MTLOrigin(uint64 x, uint64 y, 0UL), MTLSize(uint64 w, uint64 h, 1UL),
                            buffers.[dst.Id].Handle, unativeint dstOff, unativeint rowBytes, unativeint (rowBytes * h))
                        msgSend_Void(bce, Sel.endEncoding.Value))

                member _.CopyTextureToTexture(src, dst, w, h) =
                    let st = textures.[src.Id]
                    let dt = textures.[dst.Id]
                    rejectCube "CopyTextureToTexture" (isCube st || isCube dt)
                    withAutoreleasePool (fun () ->
                        let bce = msgSend_IntPtr(cb, Sel.blitCommandEncoder.Value)
                        msgSend_BlitTexToTex(
                            bce, Sel.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin.Value,
                            st.Handle, 0un, 0un, MTLOrigin(0UL, 0UL, 0UL), MTLSize(uint64 w, uint64 h, 1UL),
                            dt.Handle, 0un, 0un, MTLOrigin(0UL, 0UL, 0UL))
                        msgSend_Void(bce, Sel.endEncoding.Value))

                member _.Finish() =
                    let id = allocId ()
                    cmdBufs.[id] <- { Handle = cb }
                    { Id = id } }

        member _.Submit(cmds: GpuCommandBuffer array) =
            let objs =
                cmds |> Array.map (fun c ->
                    let o = cmdBufs.[c.Id]
                    cmdBufs.Remove c.Id |> ignore
                    msgSend_Void(o.Handle, Sel.commit.Value)
                    lastCommittedCmd <- o.Handle
                    o)
            let id = allocId ()
            fences.[id] <- { Cmds = List.ofArray objs }
            { Id = id }

        member _.WaitFence(fence: GpuFence, _timeoutNs: uint64) =
            match fences.TryGetValue fence.Id with
            | false, _ -> true
            | true, obj ->
                fences.Remove fence.Id |> ignore
                for cb in obj.Cmds do
                    msgSend_Void(cb.Handle, Sel.waitUntilCompleted.Value)
                    let st = msgSend_NUInt(cb.Handle, Sel.status.Value)
                    let errMsg =
                        if st = MTLCommandBufferStatusError then
                            withAutoreleasePool (fun () ->
                                let e = msgSend_IntPtr(cb.Handle, Sel.error.Value)
                                Some (nsErrorDescription e))
                        else Option.None
                    if lastCommittedCmd = cb.Handle then lastCommittedCmd <- 0n
                    release cb.Handle
                    match errMsg with
                    | Some msg -> failwithf "Metal command buffer execution failed: %s" msg
                    | Option.None -> ()
                true

        member _.WaitIdle() =
            for kv in fences do
                for cb in kv.Value.Cmds do
                    msgSend_Void(cb.Handle, Sel.waitUntilCompleted.Value)
                    release cb.Handle
            fences.Clear()
            lastCommittedCmd <- 0n

        member this.Dispose() =
            if not disposed then
                disposed <- true
                (this :> IGpuDevice).WaitIdle()
                for kv in cmdBufs do release kv.Value.Handle
                cmdBufs.Clear()
                for kv in renderPipes do
                    release kv.Value.PipelineState
                    release kv.Value.DepthStencilState
                renderPipes.Clear()
                for kv in computePipes do release kv.Value.PipelineState
                computePipes.Clear()
                layouts.Clear()
                groups.Clear()
                for kv in shaders do release kv.Value.Function
                shaders.Clear()
                for kv in mslLibCache do release kv.Value
                mslLibCache.Clear()
                for kv in samplers do release kv.Value.Handle
                samplers.Clear()
                for kv in views do if kv.Value.OwnsHandle then release kv.Value.Handle
                views.Clear()
                for kv in textures do release kv.Value.Handle
                textures.Clear()
                for kv in buffers do release kv.Value.Handle
                buffers.Clear()
                release queue
                release device

    interface IStencilDevice with
        member this.CreateStencilRenderPipeline(desc, stencil) =
            this.CreateRenderPipelineInternal(desc, Some stencil)

    interface ITextureLayerWriter with
        member this.WriteTextureLayer(texture, layer, data, offset, pitch, x, y, width, height) =
            let t =
                match textures.TryGetValue texture.Id with
                | true, t -> t
                | _ -> invalidArg "texture" "Unknown texture"
            let isCubeTex = isCube t
            let isArray2D = t.Desc.Dimension = TextureDimension.D2 && layer < t.Layers && t.Desc.Usage.HasFlag TextureUsage.CopyDst
            if isNull data then invalidArg "data" "Null texture data"
            if isCubeTex then
                if not (CubeRules.validWrite t.Desc layer (uint64 data.LongLength) offset pitch x y width height) then
                    invalidArg "data" "Invalid cube texture layer write"
            elif not isArray2D then
                invalidArg "texture" "Invalid texture layer write"
            let bpp = bytesPerPixel t.Format
            let rowBytes = if pitch = 0u then width * bpp else pitch
            let start = int offset
            let len = int (rowBytes * (height - 1u) + width * bpp)
            this.WriteTextureLayerSpan(texture, layer, ReadOnlySpan<byte>(data, start, len), rowBytes, x, y, width, height)

    interface ISliceTransferDevice with
        member _.WriteBufferMemory(buf, offset, data) =
            if not data.IsEmpty then
                let obj = buffers.[buf.Id]
                let dst = Span<byte>((obj.Contents + nativeint offset).ToPointer(), data.Length)
                data.Span.CopyTo(dst)

        member _.WriteTextureMemory(tex, data, bytesPerRow, width, height) =
            let t = textures.[tex.Id]
            rejectCube "WriteTextureMemory" (isCube t)
            let bpp = bytesPerPixel t.Format
            let rowBytes = if bytesPerRow = 0u then width * bpp else bytesPerRow
            let region = MTLRegion(0UL, 0UL, 0UL, uint64 width, uint64 height, 1UL)
            let arr = data.ToArray()
            let pin = GCHandle.Alloc(arr, GCHandleType.Pinned)
            try
                msgSend_Void_Region_NUInt_NUInt_IntPtr_NUInt_NUInt(
                    t.Handle,
                    Sel.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage.Value,
                    region, 0un, 0un,
                    pin.AddrOfPinnedObject(), unativeint rowBytes, unativeint (rowBytes * height))
            finally
                pin.Free()

        member this.WriteTextureLayerMemory(texture, layer, data, offset, pitch, x, y, width, height) =
            let t = textures.[texture.Id]
            let isCubeTex = isCube t
            if isCubeTex && not (CubeRules.validWrite t.Desc layer (uint64 data.Length) offset pitch x y width height) then
                invalidArg "data" "Invalid cube texture layer write"
            let bpp = bytesPerPixel t.Format
            let rowBytes = if pitch = 0u then width * bpp else pitch
            let start = int offset
            let len = int (rowBytes * (height - 1u) + width * bpp)
            this.WriteTextureLayerSpan(texture, layer, data.Span.Slice(start, len), rowBytes, x, y, width, height)

let isSupported () : bool = MetalDevice.IsSupported

let create () : Result<IGpuDevice, string> =
    MetalDevice.Create() |> Result.map (fun d -> d :> IGpuDevice)

let createMetal () : Result<MetalDevice, string> =
    MetalDevice.Create()
#endif
