module Rbt.Gpu.Vulkan.VulkanDevice

#nowarn "9"

// Pure-F# Linux Vulkan 1.0 IGpuDevice implementation over libvulkan.so.1.
// Automatically falls back to Lavapipe (VK_PHYSICAL_DEVICE_TYPE_CPU) when no
// hardware GPU is present, or when RBT_GPU_FORCE_SW=1 is set.

open System
open System.Collections.Generic
open System.Runtime.InteropServices
open System.Text
open Rbt.Gpu.Device
open Rbt.Gpu.Vulkan.VkNative

let private checkVk (what: string) (r: int) =
    if r <> VK_SUCCESS then
        failwithf "Vulkan %s failed with VkResult %d" what r

// --- format & enum conversions ----------------------------------------------

let private isDepthFormat = function
    | Depth16Unorm | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> true
    | _ -> false

let private hasStencil = function
    | Depth24PlusStencil8 -> true
    | _ -> false

let private aspectMask (fmt: TextureFormat) =
    if isDepthFormat fmt then
        VK_IMAGE_ASPECT_DEPTH_BIT ||| (if hasStencil fmt then VK_IMAGE_ASPECT_STENCIL_BIT else 0u)
    else
        VK_IMAGE_ASPECT_COLOR_BIT

let private vkFormat = function
    | RGBA8Unorm -> VK_FORMAT_R8G8B8A8_UNORM
    | RGBA8UnormSrgb -> VK_FORMAT_R8G8B8A8_SRGB
    | BGRA8Unorm -> VK_FORMAT_B8G8R8A8_UNORM
    | BGRA8UnormSrgb -> VK_FORMAT_B8G8R8A8_SRGB
    | R8Unorm -> VK_FORMAT_R8_UNORM
    | RG8Unorm -> VK_FORMAT_R8G8_UNORM
    | RGBA16Float -> VK_FORMAT_R16G16B16A16_SFLOAT
    | RGBA32Float -> VK_FORMAT_R32G32B32A32_SFLOAT
    | Depth16Unorm -> VK_FORMAT_D16_UNORM
    | Depth24Plus -> VK_FORMAT_D32_SFLOAT
    | Depth32Float -> VK_FORMAT_D32_SFLOAT
    | Depth24PlusStencil8 -> VK_FORMAT_D24_UNORM_S8_UINT

let private bytesPerPixel = function
    | R8Unorm -> 1u
    | RG8Unorm | Depth16Unorm -> 2u
    | RGBA8Unorm | RGBA8UnormSrgb | BGRA8Unorm | BGRA8UnormSrgb | Depth24Plus | Depth32Float | Depth24PlusStencil8 -> 4u
    | RGBA16Float -> 8u
    | RGBA32Float -> 16u

let private vkVertexFormat = function
    | Float32 -> VK_FORMAT_R32_SFLOAT
    | Float32x2 -> VK_FORMAT_R32G32_SFLOAT
    | Float32x3 -> VK_FORMAT_R32G32B32_SFLOAT
    | Float32x4 -> VK_FORMAT_R32G32B32A32_SFLOAT
    | Int32 -> VK_FORMAT_R32_SINT
    | Int32x2 -> VK_FORMAT_R32G32_SINT
    | Int32x3 -> VK_FORMAT_R32G32B32_SINT
    | Int32x4 -> VK_FORMAT_R32G32B32A32_SINT
    | VertexFormat.Uint32 -> VK_FORMAT_R32_UINT
    | Uint32x2 -> VK_FORMAT_R32G32_UINT
    | Uint32x3 -> VK_FORMAT_R32G32B32_UINT
    | Uint32x4 -> VK_FORMAT_R32G32B32A32_UINT
    | Unorm8x4 -> VK_FORMAT_R8G8B8A8_UNORM

let private vkTopology = function
    | PointList -> 0u
    | LineList -> 1u
    | LineStrip -> 2u
    | TriangleList -> 3u
    | TriangleStrip -> 4u

let private vkCullMode = function
    | CullMode.None -> 0u
    | CullMode.Front -> 1u
    | CullMode.Back -> 2u

let private vkFrontFace = function
    | FrontFace.CCW -> 0u
    | FrontFace.CW -> 1u

let private vkCompareOp = function
    | CompareFunction.Never -> 0u
    | CompareFunction.Less -> 1u
    | CompareFunction.Equal -> 2u
    | CompareFunction.LessEqual -> 3u
    | CompareFunction.Greater -> 4u
    | CompareFunction.NotEqual -> 5u
    | CompareFunction.GreaterEqual -> 6u
    | CompareFunction.Always -> 7u

let private vkBlendFactor = function
    | BlendFactor.Zero -> 0u
    | BlendFactor.One -> 1u
    | BlendFactor.Src -> 2u
    | BlendFactor.OneMinusSrc -> 3u
    | BlendFactor.Dst -> 4u
    | BlendFactor.OneMinusDst -> 5u
    | BlendFactor.SrcAlpha -> 6u
    | BlendFactor.OneMinusSrcAlpha -> 7u
    | BlendFactor.DstAlpha -> 8u
    | BlendFactor.OneMinusDstAlpha -> 9u
    | BlendFactor.Constant -> 10u
    | BlendFactor.OneMinusConstant -> 11u

let private vkBlendOp = function
    | BlendOperation.Add -> 0u
    | BlendOperation.Subtract -> 1u
    | BlendOperation.ReverseSubtract -> 2u
    | BlendOperation.Min -> 3u
    | BlendOperation.Max -> 4u

let private vkStencilOp = function
    | StencilOperation.Keep -> 0u
    | StencilOperation.Zero -> 1u
    | StencilOperation.Replace -> 2u
    | StencilOperation.IncrementClamp -> 3u
    | StencilOperation.DecrementClamp -> 4u
    | StencilOperation.Invert -> 5u
    | StencilOperation.IncrementWrap -> 6u
    | StencilOperation.DecrementWrap -> 7u

let private vkStencilFace (f: StencilFaceState) : VkStencilOpState =
    let mutable s = Unchecked.defaultof<VkStencilOpState>
    s.failOp <- vkStencilOp f.FailOp
    s.passOp <- vkStencilOp f.PassOp
    s.depthFailOp <- vkStencilOp f.DepthFailOp
    s.compareOp <- vkCompareOp f.Compare
    s.compareMask <- uint32 f.ReadMask
    s.writeMask <- uint32 f.WriteMask
    s.reference <- 0u
    s

let private vkFilter = function
    | FilterMode.Nearest -> 0u
    | FilterMode.Linear -> 1u

let private vkAddressMode = function
    | AddressMode.Repeat -> 0u
    | AddressMode.MirrorRepeat -> 1u
    | AddressMode.ClampToEdge -> 2u

let private vkLoadOp = function
    | LoadOp.Load -> 0u
    | LoadOp.Clear -> 1u

let private vkStoreOp = function
    | StoreOp.Store -> 0u
    | StoreOp.Discard -> 1u

let private vkDescriptorType = function
    | BindingType.UniformBuffer -> VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
    | BindingType.StorageBuffer _ -> VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    | BindingType.Sampler -> VK_DESCRIPTOR_TYPE_SAMPLER
    | BindingType.SampledTexture -> VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
    | BindingType.CombinedImageSampler -> VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
    | BindingType.StorageTexture -> VK_DESCRIPTOR_TYPE_STORAGE_IMAGE

let private vkShaderStageFlags (s: ShaderStage) =
    let mutable f = 0u
    if s.HasFlag ShaderStage.Vertex then f <- f ||| VK_SHADER_STAGE_VERTEX_BIT
    if s.HasFlag ShaderStage.Fragment then f <- f ||| VK_SHADER_STAGE_FRAGMENT_BIT
    if s.HasFlag ShaderStage.Compute then f <- f ||| VK_SHADER_STAGE_COMPUTE_BIT
    f

let private vkBufferUsageFlags (u: BufferUsage) =
    let mutable f = VK_BUFFER_USAGE_TRANSFER_SRC_BIT ||| VK_BUFFER_USAGE_TRANSFER_DST_BIT
    if u.HasFlag BufferUsage.Index then f <- f ||| VK_BUFFER_USAGE_INDEX_BUFFER_BIT
    if u.HasFlag BufferUsage.Vertex then f <- f ||| VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
    if u.HasFlag BufferUsage.Uniform then f <- f ||| VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
    if u.HasFlag BufferUsage.Storage then f <- f ||| VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    if u.HasFlag BufferUsage.Indirect then f <- f ||| VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
    f

let private vkImageUsageFlags (fmt: TextureFormat) (u: TextureUsage) =
    let mutable f = VK_IMAGE_USAGE_TRANSFER_SRC_BIT ||| VK_IMAGE_USAGE_TRANSFER_DST_BIT
    if u.HasFlag TextureUsage.TextureBinding then f <- f ||| VK_IMAGE_USAGE_SAMPLED_BIT
    if u.HasFlag TextureUsage.StorageBinding then f <- f ||| VK_IMAGE_USAGE_STORAGE_BIT
    if u.HasFlag TextureUsage.RenderAttachment then
        if isDepthFormat fmt then f <- f ||| VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
        else f <- f ||| VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
    f

// --- tracked internal objects -----------------------------------------------

type private BufObj = { Handle: uint64; Memory: uint64; Size: uint64 }
type private TexObj = { Handle: uint64; Memory: uint64; Format: TextureFormat; Width: uint32; Height: uint32; Depth: uint32; Mips: uint32; Layers: uint32; mutable Layout: uint32; Desc: TextureDescriptor }
type private ViewObj = { Handle: uint64; TextureId: uint64; Format: TextureFormat; Width: uint32; Height: uint32; IsCube: bool }
type private SamplerObj = { Handle: uint64; CubeEligible: bool }
/// CubePairs: (texture, sampler) slots of cube samples. FlatTextures: every other declared texture slot.
type private ShaderObj = { Handle: uint64; CubePairs: (struct (uint32 * uint32))[]; FlatTextures: uint32[] }
type private LayoutObj = { Handle: uint64; BindingTypes: Dictionary<uint32, uint32>; BindingStages: Dictionary<uint32, uint32> }
/// CubeSlots: slots holding cube views. CubeSamplers: slots holding samplers valid for cubes.
type private GroupObj = { Handle: uint64; SampledTextures: uint64 list; CubeSlots: uint32[]; CubeSamplers: uint32[] }
type private ComputePipeObj = { Pipeline: uint64; Layout: uint64 }
/// The slot arrays are owned by the pipeline, so its shader modules may be destroyed first.
type private RenderPipeObj = { Pipeline: uint64; Layout: uint64; RenderPass: uint64; CubePairs: (struct (uint32 * uint32))[]; FlatTextures: uint32[] }
type private CmdBufObj = { Handle: nativeint; OwnedFramebuffers: uint64 list; OwnedRenderPasses: uint64 list }
type private FenceObj = { Handle: uint64; Cmds: CmdBufObj list }

// Initial render pass state: nothing bound.
let private noGroup : GroupObj = { Handle = 0UL; SampledTextures = []; CubeSlots = [||]; CubeSamplers = [||] }
let private noPipe : RenderPipeObj = { Pipeline = 0UL; Layout = 0UL; RenderPass = 0UL; CubePairs = [||]; FlatTextures = [||] }

// --- cube validation --------------------------------------------------------

let private VK_ERROR_FORMAT_NOT_SUPPORTED = -11

let private isCube (t: TexObj) = t.Desc.Dimension = TextureDimension.Cube

let private rejectCube (what: string) (cube: bool) =
    if cube then invalidArg "texture" (sprintf "%s does not support cube textures" what)

let private hasFragmentBinding (lo: LayoutObj) (slot: uint32) (descriptorType: uint32) : bool =
    match lo.BindingTypes.TryGetValue slot with
    | true, t -> t = descriptorType && (lo.BindingStages.[slot] &&& VK_SHADER_STAGE_FRAGMENT_BIT) <> 0u
    | _ -> false

/// Match the bound set 0 against the pipeline's texture dimensions. Allocation-free on success.
let private checkCubeBindings (pipe: RenderPipeObj) (group: GroupObj) =
    for struct (tb, sb) in pipe.CubePairs do
        if not (Array.contains tb group.CubeSlots) then
            invalidArg "bindGroup" (sprintf "set 0 binding %d must be a cube texture view" tb)
        if not (Array.contains sb group.CubeSamplers) then
            invalidArg "bindGroup" (sprintf "set 0 binding %d must be a nearest, clamped, non-comparison sampler" sb)
    for slot in group.CubeSlots do
        if Array.contains slot pipe.FlatTextures then
            invalidArg "bindGroup" (sprintf "set 0 binding %d is a cube texture view, but the shader expects a non-cube texture" slot)

let private layoutStageAndAccess (layout: uint32) =
    match layout with
    | l when l = VK_IMAGE_LAYOUT_UNDEFINED -> VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0u
    | l when l = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL -> VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT
    | l when l = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL -> VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT
    | l when l = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL -> VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT ||| VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT
    | l when l = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL -> VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT ||| VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
    | l when l = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL -> VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT ||| VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT ||| VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
    | _ -> VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_READ_BIT ||| VK_ACCESS_SHADER_WRITE_BIT

/// All mips of a layer range.
let private layerRange (tex: TexObj) (baseLayer: uint32) (layerCount: uint32) : VkImageSubresourceRange =
    let mutable range = Unchecked.defaultof<VkImageSubresourceRange>
    range.aspectMask <- aspectMask tex.Format
    range.baseMipLevel <- 0u
    range.levelCount <- tex.Mips
    range.baseArrayLayer <- baseLayer
    range.layerCount <- layerCount
    range

/// Record a layout transition of a layer range. Does not touch the tracked tex.Layout.
let private layerBarrier (cmd: nativeint) (tex: TexObj) (oldLayout: uint32) (newLayout: uint32) (baseLayer: uint32) (layerCount: uint32) =
    let srcStage, srcAccess = layoutStageAndAccess oldLayout
    let dstStage, dstAccess = layoutStageAndAccess newLayout
    let mutable barrier = Unchecked.defaultof<VkImageMemoryBarrier>
    barrier.sType <- VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER
    barrier.srcAccessMask <- srcAccess
    barrier.dstAccessMask <- dstAccess
    barrier.oldLayout <- oldLayout
    barrier.newLayout <- newLayout
    barrier.srcQueueFamilyIndex <- VK_QUEUE_FAMILY_IGNORED
    barrier.dstQueueFamilyIndex <- VK_QUEUE_FAMILY_IGNORED
    barrier.image <- tex.Handle
    barrier.subresourceRange <- layerRange tex baseLayer layerCount
    let h = GCHandle.Alloc(barrier, GCHandleType.Pinned)
    try
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0u, 0u, 0n, 0u, 0n, 1u, h.AddrOfPinnedObject())
    finally
        h.Free()

let private transitionImage (cmd: nativeint) (tex: TexObj) (newLayout: uint32) =
    if tex.Layout <> newLayout then
        layerBarrier cmd tex tex.Layout newLayout 0u tex.Layers
        tex.Layout <- newLayout

/// Copy a buffer (first texel at offset 0) to a region of one layer already in TRANSFER_DST.
let private copyBufferToLayer (cmd: nativeint) (buffer: uint64) (tex: TexObj) (rowTexels: uint32) (layer: uint32) (x: uint32) (y: uint32) (width: uint32) (height: uint32) =
    let mutable region = Unchecked.defaultof<VkBufferImageCopy>
    region.bufferOffset <- 0UL
    region.bufferRowLength <- rowTexels
    region.bufferImageHeight <- height
    let mutable sub = Unchecked.defaultof<VkImageSubresourceLayers>
    sub.aspectMask <- aspectMask tex.Format
    sub.mipLevel <- 0u
    sub.baseArrayLayer <- layer
    sub.layerCount <- 1u
    region.imageSubresource <- sub
    region.offsetX <- int32 x
    region.offsetY <- int32 y
    region.extentW <- width
    region.extentH <- height
    region.extentD <- 1u
    vkCmdCopyBufferToImage(cmd, buffer, tex.Handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region)

let private pinArray<'T when 'T : unmanaged> (arr: 'T[]) : GCHandle * nativeint =
    if arr.Length = 0 then Unchecked.defaultof<GCHandle>, 0n
    else
        let h = GCHandle.Alloc(arr, GCHandleType.Pinned)
        h, h.AddrOfPinnedObject()

let private freePin (h: GCHandle) =
    if h.IsAllocated then h.Free()

// --- VulkanDevice -----------------------------------------------------------

type VulkanDevice private (instance: nativeint, physDev: nativeint, device: nativeint, queue: nativeint, cmdPool: uint64, descPool: uint64, devName: string, memProps: byte[]) =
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
    let mutable shaderCache = Gpu.ShaderCache.ShaderCache(256, Option.None)
    let mutable disposed = false

    let findMemType (typeBits: uint32) (reqFlags: uint32) : int option =
        let count = BitConverter.ToUInt32(memProps, 0)
        let mutable found = Option.None
        for i in 0 .. int count - 1 do
            if found.IsNone && (typeBits &&& (1u <<< i)) <> 0u then
                let propFlags = BitConverter.ToUInt32(memProps, 4 + i * 8)
                if (propFlags &&& reqFlags) = reqFlags then
                    found <- Some i
        found

    let allocMemory (reqs: VkMemoryRequirements) (preferred: uint32) (fallback: uint32) : uint64 =
        let mt =
            match findMemType reqs.memoryTypeBits preferred with
            | Some i -> uint32 i
            | Option.None ->
                match findMemType reqs.memoryTypeBits fallback with
                | Some i -> uint32 i
                | Option.None -> failwithf "Vulkan: no compatible memory type for bits=0x%x flags=0x%x" reqs.memoryTypeBits preferred
        let mutable ai = Unchecked.defaultof<VkMemoryAllocateInfo>
        ai.sType <- VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
        ai.allocationSize <- reqs.size
        ai.memoryTypeIndex <- mt
        let mutable mem = 0UL
        checkVk "vkAllocateMemory" (vkAllocateMemory(device, &ai, 0n, &mem))
        mem

    let createBufInternal (size: uint64) (usage: uint32) (memPreferred: uint32) : BufObj =
        let mutable ci = Unchecked.defaultof<VkBufferCreateInfo>
        ci.sType <- VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
        ci.size <- max 1UL size
        ci.usage <- usage
        ci.sharingMode <- VK_SHARING_MODE_EXCLUSIVE
        let mutable buf = 0UL
        checkVk "vkCreateBuffer" (vkCreateBuffer(device, &ci, 0n, &buf))
        let mutable mem = 0UL
        try
            let mutable reqs = Unchecked.defaultof<VkMemoryRequirements>
            vkGetBufferMemoryRequirements(device, buf, &reqs)
            mem <- allocMemory reqs memPreferred (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ||| VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            checkVk "vkBindBufferMemory" (vkBindBufferMemory(device, buf, mem, 0UL))
            { Handle = buf; Memory = mem; Size = max 1UL size }
        with _ ->
            vkDestroyBuffer(device, buf, 0n)
            if mem <> 0UL then vkFreeMemory(device, mem, 0n)
            reraise ()

    let runOneShot (record: nativeint -> unit) =
        let mutable ai = Unchecked.defaultof<VkCommandBufferAllocateInfo>
        ai.sType <- VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
        ai.commandPool <- cmdPool
        ai.level <- VK_COMMAND_BUFFER_LEVEL_PRIMARY
        ai.commandBufferCount <- 1u
        let mutable cmd = 0n
        checkVk "vkAllocateCommandBuffers(oneshot)" (vkAllocateCommandBuffers(device, &ai, &cmd))
        let mutable fence = 0UL
        try
            let mutable bi = Unchecked.defaultof<VkCommandBufferBeginInfo>
            bi.sType <- VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
            bi.flags <- VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
            checkVk "vkBeginCommandBuffer(oneshot)" (vkBeginCommandBuffer(cmd, &bi))
            record cmd
            checkVk "vkEndCommandBuffer(oneshot)" (vkEndCommandBuffer(cmd))
            let mutable fci = Unchecked.defaultof<VkFenceCreateInfo>
            fci.sType <- VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
            checkVk "vkCreateFence(oneshot)" (vkCreateFence(device, &fci, 0n, &fence))
            let cmdH = GCHandle.Alloc([| cmd |], GCHandleType.Pinned)
            try
                let mutable si = Unchecked.defaultof<VkSubmitInfo>
                si.sType <- VK_STRUCTURE_TYPE_SUBMIT_INFO
                si.commandBufferCount <- 1u
                si.pCommandBuffers <- cmdH.AddrOfPinnedObject()
                checkVk "vkQueueSubmit(oneshot)" (vkQueueSubmit(queue, 1u, &si, fence))
            finally
                cmdH.Free()
            let waited = vkWaitForFences(device, 1u, &fence, VK_TRUE, UInt64.MaxValue)
            // The caller frees its resources on failure, so do not leave the submission pending.
            if waited <> VK_SUCCESS then vkDeviceWaitIdle(device) |> ignore
            checkVk "vkWaitForFences(oneshot)" waited
        finally
            if fence <> 0UL then vkDestroyFence(device, fence, 0n)
            vkFreeCommandBuffers(device, cmdPool, 1u, &cmd)

    /// Fill a temporary staging buffer, then record and run a copy from it.
    let uploadStaging (size: uint64) (fill: nativeint -> unit) (record: uint64 -> nativeint -> unit) =
        let staging = createBufInternal size VK_BUFFER_USAGE_TRANSFER_SRC_BIT (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ||| VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        try
            let mutable ptr = 0n
            checkVk "vkMapMemory(staging)" (vkMapMemory(device, staging.Memory, 0UL, size, 0u, &ptr))
            try
                fill ptr
            finally
                vkUnmapMemory(device, staging.Memory)
            runOneShot (record staging.Handle)
        finally
            vkDestroyBuffer(device, staging.Handle, 0n)
            vkFreeMemory(device, staging.Memory, 0n)

    let buildRenderPass (colorFmts: (uint32 * uint32 * uint32 * uint32 * uint32)[]) (depthFmt: (uint32 * uint32 * uint32 * uint32 * uint32 * uint32) option) : uint64 =
        // Each color entry: (vkFmt, loadOp, storeOp, initialLayout, finalLayout)
        // Depth entry: (vkFmt, loadOp, storeOp, stencilLoadOp, stencilStoreOp, layout)
        let attList = List<VkAttachmentDescription>()
        let colorRefs = List<VkAttachmentReference>()
        for (fmt, loadOp, storeOp, initL, finalL) in colorFmts do
            let idx = uint32 attList.Count
            let mutable a = Unchecked.defaultof<VkAttachmentDescription>
            a.format <- fmt
            a.samples <- VK_SAMPLE_COUNT_1_BIT
            a.loadOp <- loadOp
            a.storeOp <- storeOp
            a.stencilLoadOp <- 2u // DONT_CARE
            a.stencilStoreOp <- 1u // DONT_CARE
            a.initialLayout <- initL
            a.finalLayout <- finalL
            attList.Add a
            let mutable r = Unchecked.defaultof<VkAttachmentReference>
            r.attachment <- idx
            r.layout <- VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            colorRefs.Add r
        let depthRefArr =
            match depthFmt with
            | Some (fmt, dLoad, dStore, sLoad, sStore, layout) ->
                let idx = uint32 attList.Count
                let mutable a = Unchecked.defaultof<VkAttachmentDescription>
                a.format <- fmt
                a.samples <- VK_SAMPLE_COUNT_1_BIT
                a.loadOp <- dLoad
                a.storeOp <- dStore
                a.stencilLoadOp <- sLoad
                a.stencilStoreOp <- sStore
                a.initialLayout <- layout
                a.finalLayout <- layout
                attList.Add a
                let mutable r = Unchecked.defaultof<VkAttachmentReference>
                r.attachment <- idx
                r.layout <- VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                [| r |]
            | Option.None -> [||]
        let atts = attList.ToArray()
        let cRefs = colorRefs.ToArray()
        let hAtts, pAtts = pinArray atts
        let hCRefs, pCRefs = pinArray cRefs
        let hDRef, pDRef = pinArray depthRefArr
        try
            let mutable sub = Unchecked.defaultof<VkSubpassDescription>
            sub.pipelineBindPoint <- VK_PIPELINE_BIND_POINT_GRAPHICS
            sub.colorAttachmentCount <- uint32 cRefs.Length
            sub.pColorAttachments <- pCRefs
            sub.pDepthStencilAttachment <- pDRef
            let mutable dep = Unchecked.defaultof<VkSubpassDependency>
            dep.srcSubpass <- VK_SUBPASS_EXTERNAL
            dep.dstSubpass <- 0u
            dep.srcStageMask <- VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT ||| VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
            dep.dstStageMask <- VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT ||| VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
            dep.srcAccessMask <- 0u
            dep.dstAccessMask <- VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT ||| VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
            let hSub, pSub = pinArray [| sub |]
            let hDep, pDep = pinArray [| dep |]
            try
                let mutable rpci = Unchecked.defaultof<VkRenderPassCreateInfo>
                rpci.sType <- VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO
                rpci.attachmentCount <- uint32 atts.Length
                rpci.pAttachments <- pAtts
                rpci.subpassCount <- 1u
                rpci.pSubpasses <- pSub
                rpci.dependencyCount <- 1u
                rpci.pDependencies <- pDep
                let mutable rp = 0UL
                checkVk "vkCreateRenderPass" (vkCreateRenderPass(device, &rpci, 0n, &rp))
                rp
            finally
                freePin hSub; freePin hDep
        finally
            freePin hAtts; freePin hCRefs; freePin hDRef

    static member Create(?venusOnly: bool, ?vendorId: uint32) : Result<VulkanDevice, string> =
        try
            let appName = Marshal.StringToHGlobalAnsi("rbt-gpu")
            let engName = Marshal.StringToHGlobalAnsi("rbt-gpu-vulkan")
            let mutable instance = 0n
            try
                let mutable app = Unchecked.defaultof<VkApplicationInfo>
                app.sType <- VK_STRUCTURE_TYPE_APPLICATION_INFO
                app.pApplicationName <- appName
                app.applicationVersion <- 1u
                app.pEngineName <- engName
                app.engineVersion <- 1u
                app.apiVersion <- (1u <<< 22) ||| (1u <<< 12) // VK_API_VERSION_1_1 (SPIR-V 1.3 subgroups + negative viewport)

                let hApp = GCHandle.Alloc(app, GCHandleType.Pinned)
                try
                    let mutable ici = Unchecked.defaultof<VkInstanceCreateInfo>
                    ici.sType <- VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
                    ici.pApplicationInfo <- hApp.AddrOfPinnedObject()
                    checkVk "vkCreateInstance" (vkCreateInstance(&ici, 0n, &instance))
                finally
                    hApp.Free()
            finally
                Marshal.FreeHGlobal(appName)
                Marshal.FreeHGlobal(engName)

            let mutable devCount = 0u
            checkVk "vkEnumeratePhysicalDevices(count)" (vkEnumeratePhysicalDevices(instance, &devCount, 0n))
            if devCount = 0u then
                vkDestroyInstance(instance, 0n)
                Error "Vulkan: no physical devices found"
            else
            let devs = Array.zeroCreate<nativeint> (int devCount)
            let hDevs, pDevs = pinArray devs
            try
                checkVk "vkEnumeratePhysicalDevices" (vkEnumeratePhysicalDevices(instance, &devCount, pDevs))
            finally
                freePin hDevs

            let forceSw = Environment.GetEnvironmentVariable("RBT_GPU_FORCE_SW") = "1"
            let reqVendorOpt : uint32 option =
                match vendorId with
                | Some v -> Some v
                | Option.None ->
                    let envV = Environment.GetEnvironmentVariable("RBT_GPU_VENDOR_ID")
                    if String.IsNullOrWhiteSpace envV then Option.None
                    else
                        let s = envV.Trim()
                        if s.StartsWith("0x", StringComparison.OrdinalIgnoreCase) then
                            Some (Convert.ToUInt32(s.Substring(2), 16))
                        else
                            Some (Convert.ToUInt32(s, 10))
            let scoreDev (pd: nativeint) =
                let buf = Array.zeroCreate<byte> 1024
                let h = GCHandle.Alloc(buf, GCHandleType.Pinned)
                try
                    vkGetPhysicalDeviceProperties(pd, h.AddrOfPinnedObject())
                finally
                    h.Free()
                let vend = BitConverter.ToUInt32(buf, 8)
                let devType = BitConverter.ToUInt32(buf, 16)
                let mutable nameEnd = 20
                while nameEnd < 276 && buf.[nameEnd] <> 0uy do nameEnd <- nameEnd + 1
                let name = Encoding.UTF8.GetString(buf, 20, nameEnd - 20)
                let score =
                    if forceSw then
                        if devType = VK_PHYSICAL_DEVICE_TYPE_CPU then 100 else 1
                    else
                        match devType with
                        | t when t = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU -> 100
                        | t when t = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU -> 80
                        | t when t = VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU -> 60
                        | t when t = VK_PHYSICAL_DEVICE_TYPE_CPU -> 40
                        | _ -> 10
                pd, score, name, vend

            let candidates =
                let byVenus =
                    if not (defaultArg venusOnly false) then devs
                    else
                        // VkPhysicalDeviceProperties2 -> VkPhysicalDeviceDriverProperties.
                        // Venus reports the renderer's vendor/device, not VirtIO PCI IDs.
                        let bytes = Array.zeroCreate<byte> 1600
                        let handle, props = pinArray bytes
                        try
                            let driver = props + 1024n
                            Marshal.WriteInt32(props, 1000059001)
                            Marshal.WriteIntPtr(props, 8, driver)
                            Marshal.WriteInt32(driver, 1000196000)
                            devs |> Array.filter (fun pd ->
                                Marshal.WriteInt32(driver, 16, 0)
                                vkGetPhysicalDeviceProperties2(pd, props)
                                Marshal.ReadInt32(driver, 16) = 22) // VK_DRIVER_ID_MESA_VENUS
                        finally freePin handle
                match reqVendorOpt with
                | Option.None -> byVenus
                | Some reqV ->
                    byVenus |> Array.filter (fun pd ->
                        let _, _, _, v = scoreDev pd
                        v = reqV)
            if candidates.Length = 0 then
                vkDestroyInstance(instance, 0n)
                match reqVendorOpt with
                | Some v -> Error (sprintf "Vulkan: no physical device with vendorId 0x%04x found" v)
                | Option.None -> Error "Vulkan: no VirtIO Venus driver found"
            else
            let chosenPd, _, chosenName, _ = candidates |> Array.map scoreDev |> Array.maxBy (fun (_, s, _, _) -> s)

            // Select queue family with GRAPHICS | COMPUTE | TRANSFER
            let mutable qfCount = 0u
            vkGetPhysicalDeviceQueueFamilyProperties(chosenPd, &qfCount, 0n)
            let qfs = Array.zeroCreate<VkQueueFamilyProperties> (int qfCount)
            let hQfs, pQfs = pinArray qfs
            try
                vkGetPhysicalDeviceQueueFamilyProperties(chosenPd, &qfCount, pQfs)
            finally
                freePin hQfs
            let reqQ = VK_QUEUE_GRAPHICS_BIT ||| VK_QUEUE_COMPUTE_BIT ||| VK_QUEUE_TRANSFER_BIT
            let qfIdx =
                match qfs |> Array.tryFindIndex (fun q -> (q.queueFlags &&& reqQ) = reqQ) with
                | Some i -> uint32 i
                | Option.None -> failwith "Vulkan: no queue family supports graphics+compute+transfer"

            let prio = [| 1.0f |]
            let hPrio, pPrio = pinArray prio
            let mutable dev = 0n
            try
                let mutable qci = Unchecked.defaultof<VkDeviceQueueCreateInfo>
                qci.sType <- VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
                qci.queueFamilyIndex <- qfIdx
                qci.queueCount <- 1u
                qci.pQueuePriorities <- pPrio
                let hQci, pQci = pinArray [| qci |]
                try
                    let mutable dci = Unchecked.defaultof<VkDeviceCreateInfo>
                    dci.sType <- VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
                    dci.queueCreateInfoCount <- 1u
                    dci.pQueueCreateInfos <- pQci
                    checkVk "vkCreateDevice" (vkCreateDevice(chosenPd, &dci, 0n, &dev))
                finally
                    freePin hQci
            finally
                freePin hPrio

            let mutable queue = 0n
            vkGetDeviceQueue(dev, qfIdx, 0u, &queue)

            let memProps = Array.zeroCreate<byte> 1024
            let hMem = GCHandle.Alloc(memProps, GCHandleType.Pinned)
            try
                vkGetPhysicalDeviceMemoryProperties(chosenPd, hMem.AddrOfPinnedObject())
            finally
                hMem.Free()

            let mutable cpci = Unchecked.defaultof<VkCommandPoolCreateInfo>
            cpci.sType <- VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
            cpci.flags <- VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
            cpci.queueFamilyIndex <- qfIdx
            let mutable cmdPool = 0UL
            checkVk "vkCreateCommandPool" (vkCreateCommandPool(dev, &cpci, 0n, &cmdPool))

            let poolSizes = [|
                let mutable s = Unchecked.defaultof<VkDescriptorPoolSize> in s.``type`` <- VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; s.descriptorCount <- 2048u; s
                let mutable s = Unchecked.defaultof<VkDescriptorPoolSize> in s.``type`` <- VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; s.descriptorCount <- 4096u; s
                let mutable s = Unchecked.defaultof<VkDescriptorPoolSize> in s.``type`` <- VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; s.descriptorCount <- 512u; s
                let mutable s = Unchecked.defaultof<VkDescriptorPoolSize> in s.``type`` <- VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; s.descriptorCount <- 512u; s
                let mutable s = Unchecked.defaultof<VkDescriptorPoolSize> in s.``type`` <- VK_DESCRIPTOR_TYPE_SAMPLER; s.descriptorCount <- 512u; s
                let mutable s = Unchecked.defaultof<VkDescriptorPoolSize> in s.``type`` <- VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; s.descriptorCount <- 256u; s
            |]
            let hPs, pPs = pinArray poolSizes
            let mutable descPool = 0UL
            try
                let mutable dpci = Unchecked.defaultof<VkDescriptorPoolCreateInfo>
                dpci.sType <- VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
                dpci.flags <- VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT
                dpci.maxSets <- 4096u
                dpci.poolSizeCount <- uint32 poolSizes.Length
                dpci.pPoolSizes <- pPs
                checkVk "vkCreateDescriptorPool" (vkCreateDescriptorPool(dev, &dpci, 0n, &descPool))
            finally
                freePin hPs

            Ok (new VulkanDevice(instance, chosenPd, dev, queue, cmdPool, descPool, chosenName, memProps))
        with ex ->
            Error (sprintf "VulkanDevice.Create: %s" ex.Message)

    member private _.CreateRenderPipelineInternal (desc: RenderPipelineDescriptor) (stencilOpt: StencilState option) : Result<GpuRenderPipeline, string> =
        try
            let vertex = shaders.[desc.VertexShader.Id]
            let fragment = desc.FragmentShader |> Option.map (fun m -> shaders.[m.Id])
            let cubePairs, flatTextures =
                match fragment with
                | Some f -> f.CubePairs, Array.append vertex.FlatTextures f.FlatTextures
                | Option.None -> [||], vertex.FlatTextures
            if vertex.CubePairs.Length > 0 then
                invalidArg "desc" "cube textures can only be sampled in the fragment stage"
            if cubePairs.Length > 0 then
                if desc.BindGroupLayouts.Length = 0 then
                    invalidArg "desc" "cube sampling needs a bind group layout for set 0"
                let set0 = layouts.[desc.BindGroupLayouts.[0].Id]
                for struct (tb, sb) in cubePairs do
                    if not (hasFragmentBinding set0 tb VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) then
                        invalidArg "desc" (sprintf "cube texture binding %d must be a fragment-visible SampledTexture in set 0" tb)
                    if not (hasFragmentBinding set0 sb VK_DESCRIPTOR_TYPE_SAMPLER) then
                        invalidArg "desc" (sprintf "cube sampler binding %d must be a fragment-visible Sampler in set 0" sb)
                    if Array.contains tb vertex.FlatTextures || Array.contains sb vertex.FlatTextures then
                        invalidArg "desc" (sprintf "cube bindings %d and %d conflict with a vertex shader texture" tb sb)

            let setLayouts = desc.BindGroupLayouts |> Array.map (fun l -> layouts.[l.Id].Handle)
            let hSL, pSL = pinArray setLayouts
            let mutable pipeLayout = 0UL
            try
                let mutable plci = Unchecked.defaultof<VkPipelineLayoutCreateInfo>
                plci.sType <- VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
                plci.setLayoutCount <- uint32 setLayouts.Length
                plci.pSetLayouts <- pSL
                checkVk "vkCreatePipelineLayout" (vkCreatePipelineLayout(device, &plci, 0n, &pipeLayout))
            finally
                freePin hSL

            let colorSpecs =
                desc.Targets |> Array.map (fun t -> vkFormat t.Format, 0u, 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
            let depthSpec =
                desc.DepthStencil |> Option.map (fun ds -> vkFormat ds.Format, 0u, 0u, 0u, 0u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            let rp = buildRenderPass colorSpecs depthSpec

            let vsEntry = Marshal.StringToHGlobalAnsi(if String.IsNullOrEmpty desc.VertexEntryPoint then "main" else desc.VertexEntryPoint)
            let fsEntry = Marshal.StringToHGlobalAnsi(if String.IsNullOrEmpty desc.FragmentEntryPoint then "main" else desc.FragmentEntryPoint)
            try
                let stages = List<VkPipelineShaderStageCreateInfo>()
                let mutable vs = Unchecked.defaultof<VkPipelineShaderStageCreateInfo>
                vs.sType <- VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
                vs.stage <- VK_SHADER_STAGE_VERTEX_BIT
                vs.``module`` <- vertex.Handle
                vs.pName <- vsEntry
                stages.Add vs
                match fragment with
                | Some f ->
                    let mutable fs = Unchecked.defaultof<VkPipelineShaderStageCreateInfo>
                    fs.sType <- VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
                    fs.stage <- VK_SHADER_STAGE_FRAGMENT_BIT
                    fs.``module`` <- f.Handle
                    fs.pName <- fsEntry
                    stages.Add fs
                | Option.None -> ()

                let bindDescs = List<VkVertexInputBindingDescription>()
                let attrDescs = List<VkVertexInputAttributeDescription>()
                desc.VertexBuffers |> Array.iteri (fun i vb ->
                    let mutable bd = Unchecked.defaultof<VkVertexInputBindingDescription>
                    bd.binding <- uint32 i
                    bd.stride <- uint32 vb.ArrayStride
                    bd.inputRate <- (match vb.StepMode with VertexStepMode.Vertex -> 0u | VertexStepMode.Instance -> 1u)
                    bindDescs.Add bd
                    for a in vb.Attributes do
                        let mutable ad = Unchecked.defaultof<VkVertexInputAttributeDescription>
                        ad.location <- a.ShaderLocation
                        ad.binding <- uint32 i
                        ad.format <- vkVertexFormat a.Format
                        ad.offset <- uint32 a.Offset
                        attrDescs.Add ad)

                let blendAtts =
                    desc.Targets |> Array.map (fun t ->
                        let mutable ba = Unchecked.defaultof<VkPipelineColorBlendAttachmentState>
                        ba.colorWriteMask <- uint32 t.WriteMask
                        match t.Blend with
                        | Some bl ->
                            ba.blendEnable <- VK_TRUE
                            ba.srcColorBlendFactor <- vkBlendFactor bl.Color.SrcFactor
                            ba.dstColorBlendFactor <- vkBlendFactor bl.Color.DstFactor
                            ba.colorBlendOp <- vkBlendOp bl.Color.Operation
                            ba.srcAlphaBlendFactor <- vkBlendFactor bl.Alpha.SrcFactor
                            ba.dstAlphaBlendFactor <- vkBlendFactor bl.Alpha.DstFactor
                            ba.alphaBlendOp <- vkBlendOp bl.Alpha.Operation
                        | Option.None ->
                            ba.blendEnable <- VK_FALSE
                        ba)

                let dynStates = [| VK_DYNAMIC_STATE_VIEWPORT; VK_DYNAMIC_STATE_SCISSOR; VK_DYNAMIC_STATE_DEPTH_BIAS; VK_DYNAMIC_STATE_BLEND_CONSTANTS; VK_DYNAMIC_STATE_STENCIL_REFERENCE |]

                let stArr = stages.ToArray()
                let bdArr = bindDescs.ToArray()
                let adArr = attrDescs.ToArray()
                let hSt, pSt = pinArray stArr
                let hBd, pBd = pinArray bdArr
                let hAd, pAd = pinArray adArr
                let hBa, pBa = pinArray blendAtts
                let hDs, pDs = pinArray dynStates
                try
                    let mutable vi = Unchecked.defaultof<VkPipelineVertexInputStateCreateInfo>
                    vi.sType <- VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO
                    vi.vertexBindingDescriptionCount <- uint32 bdArr.Length
                    vi.pVertexBindingDescriptions <- pBd
                    vi.vertexAttributeDescriptionCount <- uint32 adArr.Length
                    vi.pVertexAttributeDescriptions <- pAd

                    let mutable ia = Unchecked.defaultof<VkPipelineInputAssemblyStateCreateInfo>
                    ia.sType <- VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO
                    ia.topology <- vkTopology desc.Primitive.Topology

                    let mutable vp = Unchecked.defaultof<VkPipelineViewportStateCreateInfo>
                    vp.sType <- VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO
                    vp.viewportCount <- 1u
                    vp.scissorCount <- 1u

                    let mutable rs = Unchecked.defaultof<VkPipelineRasterizationStateCreateInfo>
                    rs.sType <- VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO
                    rs.polygonMode <- VK_POLYGON_MODE_FILL
                    rs.cullMode <- vkCullMode desc.Primitive.CullMode
                    rs.frontFace <- vkFrontFace desc.Primitive.FrontFace
                    rs.depthBiasEnable <- VK_TRUE
                    rs.lineWidth <- 1.0f

                    let mutable ms = Unchecked.defaultof<VkPipelineMultisampleStateCreateInfo>
                    ms.sType <- VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
                    ms.rasterizationSamples <- VK_SAMPLE_COUNT_1_BIT

                    let mutable dss = Unchecked.defaultof<VkPipelineDepthStencilStateCreateInfo>
                    dss.sType <- VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO
                    match desc.DepthStencil with
                    | Some ds ->
                        dss.depthTestEnable <- if ds.DepthCompare <> CompareFunction.Always || ds.DepthWriteEnabled then VK_TRUE else VK_FALSE
                        dss.depthWriteEnable <- if ds.DepthWriteEnabled then VK_TRUE else VK_FALSE
                        dss.depthCompareOp <- vkCompareOp ds.DepthCompare
                    | Option.None ->
                        dss.depthTestEnable <- VK_FALSE
                        dss.depthWriteEnable <- VK_FALSE
                    match stencilOpt with
                    | Some st ->
                        dss.stencilTestEnable <- VK_TRUE
                        dss.front <- vkStencilFace st.Front
                        dss.back <- vkStencilFace st.Back
                    | Option.None ->
                        dss.stencilTestEnable <- VK_FALSE

                    let mutable cb = Unchecked.defaultof<VkPipelineColorBlendStateCreateInfo>
                    cb.sType <- VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO
                    cb.attachmentCount <- uint32 blendAtts.Length
                    cb.pAttachments <- pBa

                    let mutable dyn = Unchecked.defaultof<VkPipelineDynamicStateCreateInfo>
                    dyn.sType <- VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO
                    dyn.dynamicStateCount <- uint32 dynStates.Length
                    dyn.pDynamicStates <- pDs

                    let hVi, pVi = pinArray [| vi |]
                    let hIa, pIa = pinArray [| ia |]
                    let hVp, pVp = pinArray [| vp |]
                    let hRs, pRs = pinArray [| rs |]
                    let hMs, pMs = pinArray [| ms |]
                    let hDss, pDss = pinArray [| dss |]
                    let hCb, pCb = pinArray [| cb |]
                    let hDyn, pDyn = pinArray [| dyn |]
                    try
                        let mutable gpci = Unchecked.defaultof<VkGraphicsPipelineCreateInfo>
                        gpci.sType <- VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO
                        gpci.stageCount <- uint32 stArr.Length
                        gpci.pStages <- pSt
                        gpci.pVertexInputState <- pVi
                        gpci.pInputAssemblyState <- pIa
                        gpci.pViewportState <- pVp
                        gpci.pRasterizationState <- pRs
                        gpci.pMultisampleState <- pMs
                        gpci.pDepthStencilState <- if desc.DepthStencil.IsSome then pDss else 0n
                        gpci.pColorBlendState <- pCb
                        gpci.pDynamicState <- pDyn
                        gpci.layout <- pipeLayout
                        gpci.renderPass <- rp
                        gpci.subpass <- 0u
                        let mutable pipe = 0UL
                        let r = vkCreateGraphicsPipelines(device, 0UL, 1u, &gpci, 0n, &pipe)
                        if r <> VK_SUCCESS then
                            vkDestroyRenderPass(device, rp, 0n)
                            vkDestroyPipelineLayout(device, pipeLayout, 0n)
                            Error (sprintf "vkCreateGraphicsPipelines failed (%d)" r)
                        else
                            let id = allocId ()
                            renderPipes.[id] <- { Pipeline = pipe; Layout = pipeLayout; RenderPass = rp; CubePairs = cubePairs; FlatTextures = flatTextures }
                            Ok { Id = id }
                    finally
                        freePin hVi; freePin hIa; freePin hVp; freePin hRs; freePin hMs; freePin hDss; freePin hCb; freePin hDyn
                finally
                    freePin hSt; freePin hBd; freePin hAd; freePin hBa; freePin hDs
            finally
                Marshal.FreeHGlobal(vsEntry)
                Marshal.FreeHGlobal(fsEntry)
        with ex ->
            Error (sprintf "CreateRenderPipeline: %s" ex.Message)

    // internal helpers kept on interface implementation only

    member private _.readBufferSpan(buf: GpuBuffer, offset: uint64, dst: Span<byte>) =
        if dst.Length > 0 then
            let obj = buffers.[buf.Id]
            let mutable ptr = 0n
            checkVk "vkMapMemory(read)" (vkMapMemory(device, obj.Memory, offset, uint64 dst.Length, 0u, &ptr))
            try
                ReadOnlySpan<byte>(ptr.ToPointer(), dst.Length).CopyTo(dst)
            finally
                vkUnmapMemory(device, obj.Memory)

    member _.ShaderCache = shaderCache
    member _.SetShaderCache(c: Gpu.ShaderCache.ShaderCache) = shaderCache <- c

    interface IGpuDevice with
        member _.DeviceName = devName

        member _.CreateBuffer(desc: BufferDescriptor) =
            let usage = vkBufferUsageFlags desc.Usage
            let obj = createBufInternal desc.Size usage (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ||| VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            let id = allocId ()
            buffers.[id] <- obj
            { Id = id }

        member _.DestroyBuffer(buf: GpuBuffer) =
            match buffers.TryGetValue buf.Id with
            | true, obj ->
                buffers.Remove buf.Id |> ignore
                vkDestroyBuffer(device, obj.Handle, 0n)
                vkFreeMemory(device, obj.Memory, 0n)
            | _ -> ()

        member _.WriteBuffer(buf: GpuBuffer, offset: uint64, data: byte[]) =
            let obj = buffers.[buf.Id]
            let mutable ptr = 0n
            checkVk "vkMapMemory(write)" (vkMapMemory(device, obj.Memory, offset, uint64 data.Length, 0u, &ptr))
            Marshal.Copy(data, 0, ptr, data.Length)
            vkUnmapMemory(device, obj.Memory)

        member this.ReadBuffer(buf: GpuBuffer, offset: uint64, dst: byte[]) =
            this.readBufferSpan(buf, offset, dst.AsSpan())

        member this.ReadBufferSpan(buf: GpuBuffer, offset: uint64, dst: Span<byte>) =
            this.readBufferSpan(buf, offset, dst)

        member _.CreateTexture(desc: TextureDescriptor) =
            let cube = desc.Dimension = TextureDimension.Cube
            if cube && not (CubeRules.validTexture desc) then
                invalidArg "desc" "Unsupported cube texture descriptor"
            let imgType =
                match desc.Dimension with
                | D1 -> VK_IMAGE_TYPE_1D
                | D2 | TextureDimension.Cube -> VK_IMAGE_TYPE_2D
                | D3 -> VK_IMAGE_TYPE_3D
            let mutable ci = Unchecked.defaultof<VkImageCreateInfo>
            ci.sType <- VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO
            ci.imageType <- imgType
            ci.format <- vkFormat desc.Format
            ci.width <- max 1u desc.Width
            ci.height <- max 1u desc.Height
            ci.depth <- if desc.Dimension = D3 then max 1u desc.DepthOrArrayLayers else 1u
            ci.mipLevels <- max 1u desc.MipLevelCount
            ci.arrayLayers <- if desc.Dimension = D3 then 1u else max 1u desc.DepthOrArrayLayers
            ci.samples <- VK_SAMPLE_COUNT_1_BIT
            ci.tiling <- VK_IMAGE_TILING_OPTIMAL
            ci.usage <- if cube then VK_IMAGE_USAGE_SAMPLED_BIT ||| VK_IMAGE_USAGE_TRANSFER_DST_BIT else vkImageUsageFlags desc.Format desc.Usage
            ci.sharingMode <- VK_SHARING_MODE_EXCLUSIVE
            ci.initialLayout <- VK_IMAGE_LAYOUT_UNDEFINED
            if cube then
                ci.flags <- VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT
                let mutable props = Unchecked.defaultof<VkImageFormatProperties>
                let r = vkGetPhysicalDeviceImageFormatProperties(physDev, ci.format, ci.imageType, ci.tiling, ci.usage, ci.flags, &props)
                if r = VK_ERROR_FORMAT_NOT_SUPPORTED then
                    invalidArg "desc" "Cube texture format is not supported by this Vulkan device"
                checkVk "vkGetPhysicalDeviceImageFormatProperties" r
                // Dividing the limit avoids overflow: width * height alone always fits in uint64.
                let maxTexelsPerFace = props.maxResourceSize / (6UL * uint64 (bytesPerPixel desc.Format))
                if ci.width > props.maxWidth || ci.height > props.maxHeight || ci.depth > props.maxDepth
                   || ci.mipLevels > props.maxMipLevels || ci.arrayLayers > props.maxArrayLayers
                   || (props.sampleCounts &&& ci.samples) = 0u
                   || uint64 ci.width * uint64 ci.height > maxTexelsPerFace then
                    invalidArg "desc" "Cube texture exceeds the limits of this Vulkan device"
            let mutable img = 0UL
            checkVk "vkCreateImage" (vkCreateImage(device, &ci, 0n, &img))
            let mutable mem = 0UL
            try
                let mutable reqs = Unchecked.defaultof<VkMemoryRequirements>
                vkGetImageMemoryRequirements(device, img, &reqs)
                mem <- allocMemory reqs VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ||| VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                checkVk "vkBindImageMemory" (vkBindImageMemory(device, img, mem, 0UL))
                let obj : TexObj = {
                    Handle = img; Memory = mem; Format = desc.Format
                    Width = ci.width; Height = ci.height; Depth = ci.depth
                    Mips = ci.mipLevels; Layers = ci.arrayLayers
                    Layout = VK_IMAGE_LAYOUT_UNDEFINED
                    Desc = desc
                }
                if cube then
                    // Zero every face, so partial uploads never expose undefined texels.
                    // From here on a cube is always SHADER_READ_ONLY between submissions.
                    runOneShot (fun cmd ->
                        layerBarrier cmd obj VK_IMAGE_LAYOUT_UNDEFINED VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL 0u obj.Layers
                        let mutable zero = Unchecked.defaultof<VkClearValue>
                        let mutable range = layerRange obj 0u obj.Layers
                        vkCmdClearColorImage(cmd, obj.Handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1u, &range)
                        layerBarrier cmd obj VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL 0u obj.Layers)
                    obj.Layout <- VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                let id = allocId ()
                textures.[id] <- obj
                { Id = id }
            with _ ->
                vkDestroyImage(device, img, 0n)
                if mem <> 0UL then vkFreeMemory(device, mem, 0n)
                reraise ()

        member _.DestroyTexture(tex: GpuTexture) =
            match textures.TryGetValue tex.Id with
            | true, obj ->
                textures.Remove tex.Id |> ignore
                vkDestroyImage(device, obj.Handle, 0n)
                vkFreeMemory(device, obj.Memory, 0n)
            | _ -> ()

        member _.WriteTexture(tex: GpuTexture, data: byte[], bytesPerRow: uint32, width: uint32, height: uint32) =
            let t = textures.[tex.Id]
            rejectCube "WriteTexture" (isCube t)
            let bpp = bytesPerPixel t.Format
            let rowBytes = if bytesPerRow = 0u then width * bpp else bytesPerRow
            uploadStaging (uint64 data.Length)
                (fun ptr -> Marshal.Copy(data, 0, ptr, data.Length))
                (fun buffer cmd ->
                    transitionImage cmd t VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                    copyBufferToLayer cmd buffer t (rowBytes / bpp) 0u 0u 0u width height
                    transitionImage cmd t VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)

        member _.CreateTextureView(tex: GpuTexture, desc: TextureViewDescriptor) =
            let t = textures.[tex.Id]
            let cube = isCube t
            if cube && not (CubeRules.validView t.Desc desc) then
                invalidArg "desc" "Cube texture views must cover the whole cube in its own format"
            let fmt = defaultArg desc.Format t.Format
            let mutable range = Unchecked.defaultof<VkImageSubresourceRange>
            range.aspectMask <- aspectMask fmt
            range.baseMipLevel <- desc.BaseMipLevel
            range.levelCount <- if desc.MipLevelCount = 0u then t.Mips - desc.BaseMipLevel else desc.MipLevelCount
            range.baseArrayLayer <- desc.BaseArrayLayer
            range.layerCount <- if desc.ArrayLayerCount = 0u then t.Layers - desc.BaseArrayLayer else desc.ArrayLayerCount
            let mutable ci = Unchecked.defaultof<VkImageViewCreateInfo>
            ci.sType <- VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO
            ci.image <- t.Handle
            ci.viewType <-
                if cube then VK_IMAGE_VIEW_TYPE_CUBE
                elif t.Depth > 1u then VK_IMAGE_VIEW_TYPE_3D
                elif t.Layers > 1u && range.layerCount > 1u then VK_IMAGE_VIEW_TYPE_2D_ARRAY
                else VK_IMAGE_VIEW_TYPE_2D
            ci.format <- vkFormat fmt
            ci.subresourceRange <- range
            let mutable view = 0UL
            checkVk "vkCreateImageView" (vkCreateImageView(device, &ci, 0n, &view))
            let id = allocId ()
            views.[id] <- { Handle = view; TextureId = tex.Id; Format = fmt; Width = t.Width; Height = t.Height; IsCube = cube }
            { Id = id }

        member _.DestroyTextureView(view: GpuTextureView) =
            match views.TryGetValue view.Id with
            | true, obj ->
                views.Remove view.Id |> ignore
                vkDestroyImageView(device, obj.Handle, 0n)
            | _ -> ()

        member _.CreateSampler(desc: SamplerDescriptor) =
            let mutable ci = Unchecked.defaultof<VkSamplerCreateInfo>
            ci.sType <- VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO
            ci.magFilter <- vkFilter desc.MagFilter
            ci.minFilter <- vkFilter desc.MinFilter
            ci.mipmapMode <- vkFilter desc.MipmapFilter
            ci.addressModeU <- vkAddressMode desc.AddressModeU
            ci.addressModeV <- vkAddressMode desc.AddressModeV
            ci.addressModeW <- vkAddressMode desc.AddressModeW
            ci.anisotropyEnable <- VK_FALSE
            ci.maxAnisotropy <- 1.0f
            match desc.Compare with
            | Some cmp -> ci.compareEnable <- VK_TRUE; ci.compareOp <- vkCompareOp cmp
            | Option.None -> ci.compareEnable <- VK_FALSE
            ci.minLod <- 0.0f
            ci.maxLod <- 1000.0f
            let mutable s = 0UL
            checkVk "vkCreateSampler" (vkCreateSampler(device, &ci, 0n, &s))
            let id = allocId ()
            samplers.[id] <- { Handle = s; CubeEligible = CubeRules.validSampler desc }
            { Id = id }

        member _.DestroySampler(s: GpuSampler) =
            match samplers.TryGetValue s.Id with
            | true, obj ->
                samplers.Remove s.Id |> ignore
                vkDestroySampler(device, obj.Handle, 0n)
            | _ -> ()

        member _.CreateShaderModule(desc: ShaderModuleDescriptor) =
            let kernelRes =
                match desc.Source with
                | IrKernel k -> Ok k
                | IrBytes bytes -> Gpu.IrBinary.decode bytes
            match kernelRes with
            | Error e -> Error e
            | Ok k ->
                let spvBytesRes =
                    shaderCache.GetOrCompileKernel(k, "vulkan-spirv", "default", k.Name, fun () ->
                        match Gpu.SpirV.emit k with
                        | Error e -> Error e
                        | Ok words ->
                            let bs = Array.zeroCreate<byte> (words.Length * 4)
                            Buffer.BlockCopy(words, 0, bs, 0, bs.Length)
                            Ok bs)
                match spvBytesRes with
                | Error e -> Error e
                | Ok bs ->
                    let words = Array.zeroCreate<uint32> (bs.Length / 4)
                    Buffer.BlockCopy(bs, 0, words, 0, bs.Length)
                    let cubes = Gpu.Ir.TextureOps.cubeSamples k
                    let cubePairs = cubes |> Set.toArray |> Array.map (fun (tb, sb) -> struct (uint32 tb, uint32 sb))
                    let flatTextures =
                        k.Textures
                        |> List.filter (fun t -> not (cubes |> Set.exists (fun (tb, _) -> tb = t.Binding)))
                        |> List.map (fun t -> uint32 t.Binding)
                        |> Array.ofList
                    let hWords, pWords = pinArray words
                    try
                        let mutable ci = Unchecked.defaultof<VkShaderModuleCreateInfo>
                        ci.sType <- VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
                        ci.codeSize <- unativeint (words.Length * 4)
                        ci.pCode <- pWords
                        let mutable sm = 0UL
                        let r = vkCreateShaderModule(device, &ci, 0n, &sm)
                        if r <> VK_SUCCESS then
                            Error (sprintf "vkCreateShaderModule failed (%d)" r)
                        else
                            let id = allocId ()
                            shaders.[id] <- { Handle = sm; CubePairs = cubePairs; FlatTextures = flatTextures }
                            Ok { Id = id }
                    finally
                        freePin hWords

        member _.DestroyShaderModule(sm: GpuShaderModule) =
            match shaders.TryGetValue sm.Id with
            | true, obj ->
                shaders.Remove sm.Id |> ignore
                vkDestroyShaderModule(device, obj.Handle, 0n)
            | _ -> ()

        member _.CreateBindGroupLayout(desc: BindGroupLayoutDescriptor) =
            let bTypes = Dictionary<uint32, uint32>()
            let bStages = Dictionary<uint32, uint32>()
            let bindings =
                desc.Entries
                |> Array.map (fun e ->
                    let dt = vkDescriptorType e.Type
                    let stages = vkShaderStageFlags e.Visibility
                    bTypes.[e.Binding] <- dt
                    bStages.[e.Binding] <- stages
                    let mutable b = Unchecked.defaultof<VkDescriptorSetLayoutBinding>
                    b.binding <- e.Binding
                    b.descriptorType <- dt
                    b.descriptorCount <- 1u
                    b.stageFlags <- stages
                    b)
            let hB, pB = pinArray bindings
            try
                let mutable ci = Unchecked.defaultof<VkDescriptorSetLayoutCreateInfo>
                ci.sType <- VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
                ci.bindingCount <- uint32 bindings.Length
                ci.pBindings <- pB
                let mutable layout = 0UL
                checkVk "vkCreateDescriptorSetLayout" (vkCreateDescriptorSetLayout(device, &ci, 0n, &layout))
                let id = allocId ()
                layouts.[id] <- { Handle = layout; BindingTypes = bTypes; BindingStages = bStages }
                { Id = id }
            finally
                freePin hB

        member _.DestroyBindGroupLayout(l: GpuBindGroupLayout) =
            match layouts.TryGetValue l.Id with
            | true, obj ->
                layouts.Remove l.Id |> ignore
                vkDestroyDescriptorSetLayout(device, obj.Handle, 0n)
            | _ -> ()

        member _.CreateBindGroup(desc: BindGroupDescriptor) =
            let lo = layouts.[desc.Layout.Id]
            let cubeSlots = List<uint32>()
            let cubeSamplers = List<uint32>()
            for e in desc.Entries do
                // Descriptor writes apply in order, so a repeated binding replaces the earlier one.
                cubeSlots.Remove e.Binding |> ignore
                cubeSamplers.Remove e.Binding |> ignore
                match e.Resource with
                | TextureViewBinding v when views.[v.Id].IsCube ->
                    if not (hasFragmentBinding lo e.Binding VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) then
                        invalidArg "desc" (sprintf "binding %d: a cube view needs a fragment-visible SampledTexture binding" e.Binding)
                    cubeSlots.Add e.Binding
                | CombinedImageSamplerBinding(v, _) when views.[v.Id].IsCube ->
                    invalidArg "desc" (sprintf "binding %d: cube views cannot be used as combined image samplers" e.Binding)
                | SamplerBinding s when samplers.[s.Id].CubeEligible && hasFragmentBinding lo e.Binding VK_DESCRIPTOR_TYPE_SAMPLER ->
                    cubeSamplers.Add e.Binding
                | _ -> ()
            let mutable lRef = lo.Handle
            let hL = GCHandle.Alloc([| lRef |], GCHandleType.Pinned)
            let mutable set = 0UL
            try
                let mutable ai = Unchecked.defaultof<VkDescriptorSetAllocateInfo>
                ai.sType <- VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
                ai.descriptorPool <- descPool
                ai.descriptorSetCount <- 1u
                ai.pSetLayouts <- hL.AddrOfPinnedObject()
                checkVk "vkAllocateDescriptorSets" (vkAllocateDescriptorSets(device, &ai, &set))
            finally
                hL.Free()

            let bufInfos = List<GCHandle>()
            let imgInfos = List<GCHandle>()
            let writes = List<VkWriteDescriptorSet>()
            let sampledTexIds = List<uint64>()
            try
                for e in desc.Entries do
                    let mutable w = Unchecked.defaultof<VkWriteDescriptorSet>
                    w.sType <- VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
                    w.dstSet <- set
                    w.dstBinding <- e.Binding
                    w.descriptorCount <- 1u
                    match e.Resource with
                    | BufferBinding(b, off, sz) ->
                        let bo = buffers.[b.Id]
                        let mutable bi = Unchecked.defaultof<VkDescriptorBufferInfo>
                        bi.buffer <- bo.Handle
                        bi.offset <- off
                        bi.range <- if sz = 0UL then VK_WHOLE_SIZE else sz
                        let h = GCHandle.Alloc([| bi |], GCHandleType.Pinned)
                        bufInfos.Add h
                        w.descriptorType <- lo.BindingTypes.[e.Binding]
                        w.pBufferInfo <- h.AddrOfPinnedObject()
                    | SamplerBinding s ->
                        let mutable ii = Unchecked.defaultof<VkDescriptorImageInfo>
                        ii.sampler <- samplers.[s.Id].Handle
                        let h = GCHandle.Alloc([| ii |], GCHandleType.Pinned)
                        imgInfos.Add h
                        w.descriptorType <- VK_DESCRIPTOR_TYPE_SAMPLER
                        w.pImageInfo <- h.AddrOfPinnedObject()
                    | TextureViewBinding v ->
                        let vo = views.[v.Id]
                        sampledTexIds.Add vo.TextureId
                        let mutable ii = Unchecked.defaultof<VkDescriptorImageInfo>
                        ii.imageView <- vo.Handle
                        ii.imageLayout <- VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                        let h = GCHandle.Alloc([| ii |], GCHandleType.Pinned)
                        imgInfos.Add h
                        w.descriptorType <- lo.BindingTypes.[e.Binding]
                        w.pImageInfo <- h.AddrOfPinnedObject()
                    | CombinedImageSamplerBinding(v, s) ->
                        let vo = views.[v.Id]
                        sampledTexIds.Add vo.TextureId
                        let mutable ii = Unchecked.defaultof<VkDescriptorImageInfo>
                        ii.sampler <- samplers.[s.Id].Handle
                        ii.imageView <- vo.Handle
                        ii.imageLayout <- VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                        let h = GCHandle.Alloc([| ii |], GCHandleType.Pinned)
                        imgInfos.Add h
                        w.descriptorType <- VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                        w.pImageInfo <- h.AddrOfPinnedObject()
                    writes.Add w
                let wArr = writes.ToArray()
                let hW, pW = pinArray wArr
                try
                    if wArr.Length > 0 then
                        vkUpdateDescriptorSets(device, uint32 wArr.Length, pW, 0u, 0n)
                finally
                    freePin hW
            finally
                for h in bufInfos do freePin h
                for h in imgInfos do freePin h

            let id = allocId ()
            groups.[id] <- {
                Handle = set; SampledTextures = List.ofSeq sampledTexIds
                CubeSlots = cubeSlots.ToArray(); CubeSamplers = cubeSamplers.ToArray()
            }
            { Id = id }

        member _.DestroyBindGroup(bg: GpuBindGroup) =
            match groups.TryGetValue bg.Id with
            | true, obj ->
                groups.Remove bg.Id |> ignore
                let mutable h = obj.Handle
                vkFreeDescriptorSets(device, descPool, 1u, &h) |> ignore
            | _ -> ()

        member _.CreateComputePipeline(desc: ComputePipelineDescriptor) =
            try
                let shader = shaders.[desc.Shader.Id]
                if shader.CubePairs.Length > 0 then
                    invalidArg "desc" "cube textures can only be sampled in the fragment stage"
                let setLayouts = desc.BindGroupLayouts |> Array.map (fun l -> layouts.[l.Id].Handle)
                let hSL, pSL = pinArray setLayouts
                let mutable pipeLayout = 0UL
                try
                    let mutable plci = Unchecked.defaultof<VkPipelineLayoutCreateInfo>
                    plci.sType <- VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
                    plci.setLayoutCount <- uint32 setLayouts.Length
                    plci.pSetLayouts <- pSL
                    checkVk "vkCreatePipelineLayout" (vkCreatePipelineLayout(device, &plci, 0n, &pipeLayout))
                finally
                    freePin hSL

                let entryPtr = Marshal.StringToHGlobalAnsi(if String.IsNullOrEmpty desc.EntryPoint then "main" else desc.EntryPoint)
                try
                    let mutable stage = Unchecked.defaultof<VkPipelineShaderStageCreateInfo>
                    stage.sType <- VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
                    stage.stage <- VK_SHADER_STAGE_COMPUTE_BIT
                    stage.``module`` <- shader.Handle
                    stage.pName <- entryPtr
                    let mutable cpci = Unchecked.defaultof<VkComputePipelineCreateInfo>
                    cpci.sType <- VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
                    cpci.stage <- stage
                    cpci.layout <- pipeLayout
                    let mutable pipe = 0UL
                    let r = vkCreateComputePipelines(device, 0UL, 1u, &cpci, 0n, &pipe)
                    if r <> VK_SUCCESS then
                        vkDestroyPipelineLayout(device, pipeLayout, 0n)
                        Error (sprintf "vkCreateComputePipelines failed (%d)" r)
                    else
                        let id = allocId ()
                        computePipes.[id] <- { Pipeline = pipe; Layout = pipeLayout }
                        Ok { Id = id }
                finally
                    Marshal.FreeHGlobal(entryPtr)
            with ex ->
                Error (sprintf "CreateComputePipeline: %s" ex.Message)

        member _.DestroyComputePipeline(p: GpuComputePipeline) =
            match computePipes.TryGetValue p.Id with
            | true, obj ->
                computePipes.Remove p.Id |> ignore
                vkDestroyPipeline(device, obj.Pipeline, 0n)
                vkDestroyPipelineLayout(device, obj.Layout, 0n)
            | _ -> ()

        member this.CreateRenderPipeline(desc: RenderPipelineDescriptor) =
            this.CreateRenderPipelineInternal desc Option.None

        member _.DestroyRenderPipeline(p: GpuRenderPipeline) =
            match renderPipes.TryGetValue p.Id with
            | true, obj ->
                renderPipes.Remove p.Id |> ignore
                vkDestroyPipeline(device, obj.Pipeline, 0n)
                vkDestroyRenderPass(device, obj.RenderPass, 0n)
                vkDestroyPipelineLayout(device, obj.Layout, 0n)
            | _ -> ()

        member this.CreateCommandEncoder() =
            let mutable ai = Unchecked.defaultof<VkCommandBufferAllocateInfo>
            ai.sType <- VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
            ai.commandPool <- cmdPool
            ai.level <- VK_COMMAND_BUFFER_LEVEL_PRIMARY
            ai.commandBufferCount <- 1u
            let mutable cmd = 0n
            checkVk "vkAllocateCommandBuffers" (vkAllocateCommandBuffers(device, &ai, &cmd))
            let mutable bi = Unchecked.defaultof<VkCommandBufferBeginInfo>
            bi.sType <- VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
            bi.flags <- VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
            checkVk "vkBeginCommandBuffer" (vkBeginCommandBuffer(cmd, &bi))

            let ownedFbs = List<uint64>()
            let ownedRps = List<uint64>()

            { new IGpuCommandEncoder with
                member _.BeginRenderPass(rpDesc: RenderPassDescriptor) =
                    // Reject cubes before recording anything
                    for ca in rpDesc.ColorAttachments do
                        rejectCube "A color attachment" views.[ca.View.Id].IsCube
                    match rpDesc.DepthStencilAttachment with
                    | Some da -> rejectCube "A depth-stencil attachment" views.[da.View.Id].IsCube
                    | Option.None -> ()
                    // Transition attachments before render pass
                    let mutable w = 1u
                    let mutable h = 1u
                    let attViews = List<uint64>()
                    let clears = List<VkClearValue>()
                    let colorSpecs =
                        rpDesc.ColorAttachments |> Array.map (fun ca ->
                            let vo = views.[ca.View.Id]
                            let tex = textures.[vo.TextureId]
                            w <- vo.Width; h <- vo.Height
                            transitionImage cmd tex VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                            attViews.Add vo.Handle
                            let mutable cv = Unchecked.defaultof<VkClearValue>
                            cv.v0 <- BitConverter.SingleToUInt32Bits ca.ClearValue.R
                            cv.v1 <- BitConverter.SingleToUInt32Bits ca.ClearValue.G
                            cv.v2 <- BitConverter.SingleToUInt32Bits ca.ClearValue.B
                            cv.v3 <- BitConverter.SingleToUInt32Bits ca.ClearValue.A
                            clears.Add cv
                            vkFormat vo.Format, vkLoadOp ca.LoadOp, vkStoreOp ca.StoreOp, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
                    let depthSpec =
                        rpDesc.DepthStencilAttachment |> Option.map (fun da ->
                            let vo = views.[da.View.Id]
                            let tex = textures.[vo.TextureId]
                            w <- vo.Width; h <- vo.Height
                            transitionImage cmd tex VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            attViews.Add vo.Handle
                            let mutable cv = Unchecked.defaultof<VkClearValue>
                            cv.v0 <- BitConverter.SingleToUInt32Bits da.DepthClearValue
                            cv.v1 <- da.StencilClearValue
                            clears.Add cv
                            vkFormat vo.Format, vkLoadOp da.DepthLoadOp, vkStoreOp da.DepthStoreOp, vkLoadOp da.StencilLoadOp, vkStoreOp da.StencilStoreOp, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    let rp = buildRenderPass colorSpecs depthSpec
                    ownedRps.Add rp
                    let vArr = attViews.ToArray()
                    let hV, pV = pinArray vArr
                    let mutable fb = 0UL
                    try
                        let mutable fbci = Unchecked.defaultof<VkFramebufferCreateInfo>
                        fbci.sType <- VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO
                        fbci.renderPass <- rp
                        fbci.attachmentCount <- uint32 vArr.Length
                        fbci.pAttachments <- pV
                        fbci.width <- w
                        fbci.height <- h
                        fbci.layers <- 1u
                        checkVk "vkCreateFramebuffer" (vkCreateFramebuffer(device, &fbci, 0n, &fb))
                    finally
                        freePin hV
                    ownedFbs.Add fb

                    let cArr = clears.ToArray()
                    let hC, pC = pinArray cArr
                    try
                        let mutable rpbi = Unchecked.defaultof<VkRenderPassBeginInfo>
                        rpbi.sType <- VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO
                        rpbi.renderPass <- rp
                        rpbi.framebuffer <- fb
                        let mutable area = Unchecked.defaultof<VkRect2D>
                        area.width <- w; area.height <- h
                        rpbi.renderArea <- area
                        rpbi.clearValueCount <- uint32 cArr.Length
                        rpbi.pClearValues <- pC
                        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE)
                    finally
                        freePin hC

                    // Set default full-target viewport, scissor, depth bias & stencil ref
                    let mutable vp = Unchecked.defaultof<VkViewport>
                    vp.x <- 0.0f; vp.y <- 0.0f; vp.width <- float32 w; vp.height <- float32 h; vp.minDepth <- 0.0f; vp.maxDepth <- 1.0f
                    vkCmdSetViewport(cmd, 0u, 1u, &vp)
                    let mutable sc = Unchecked.defaultof<VkRect2D>
                    sc.x <- 0; sc.y <- 0; sc.width <- w; sc.height <- h
                    vkCmdSetScissor(cmd, 0u, 1u, &sc)
                    vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f)
                    vkCmdSetStencilReference(cmd, 3u, 0u)

                    let mutable boundPipe = noPipe
                    let mutable boundGroup0 = noGroup
                    // Checked at draw time: a pipeline and its set 0 may be changed one after the other.
                    let mutable cubesChecked = false
                    let checkCubes () =
                        if not cubesChecked then
                            checkCubeBindings boundPipe boundGroup0
                            cubesChecked <- true
                    { new IGpuRenderPass with
                        member _.SetPipeline(p) =
                            let po = renderPipes.[p.Id]
                            boundPipe <- po
                            cubesChecked <- false
                            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, po.Pipeline)
                        member _.SetBindGroup(slot, bg) =
                            let go = groups.[bg.Id]
                            if slot = 0u then
                                boundGroup0 <- go
                                cubesChecked <- false
                            elif go.CubeSlots.Length > 0 then
                                invalidArg "slot" "cube textures are only supported in set 0"
                            let mutable ds = go.Handle
                            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, boundPipe.Layout, slot, 1u, &ds, 0u, 0n)
                        member _.SetVertexBuffer(slot, buf, off) =
                            let mutable bh = buffers.[buf.Id].Handle
                            let mutable bo = off
                            vkCmdBindVertexBuffers(cmd, slot, 1u, &bh, &bo)
                        member _.SetIndexBuffer(buf, fmt, off) =
                            let it = match fmt with Uint16 -> VK_INDEX_TYPE_UINT16 | Uint32 -> VK_INDEX_TYPE_UINT32
                            vkCmdBindIndexBuffer(cmd, buffers.[buf.Id].Handle, off, it)
                        member _.SetViewport(x, y, vw, vh, minD, maxD) =
                            let mutable v = Unchecked.defaultof<VkViewport>
                            v.x <- x; v.y <- y; v.width <- vw; v.height <- vh; v.minDepth <- minD; v.maxDepth <- maxD
                            vkCmdSetViewport(cmd, 0u, 1u, &v)
                        member _.SetScissorRect(x, y, sw, sh) =
                            let mutable s = Unchecked.defaultof<VkRect2D>
                            s.x <- int32 x; s.y <- int32 y; s.width <- sw; s.height <- sh
                            vkCmdSetScissor(cmd, 0u, 1u, &s)
                        member _.SetBlendConstant(c) =
                            vkCmdSetBlendConstants(cmd, [| c.R; c.G; c.B; c.A |])
                        member _.SetStencilReference(refVal) =
                            vkCmdSetStencilReference(cmd, 3u, refVal)
                        member _.Draw(vertCount, instCount, firstVert, firstInst) =
                            checkCubes ()
                            vkCmdDraw(cmd, vertCount, instCount, firstVert, firstInst)
                        member _.DrawIndexed(idxCount, instCount, firstIdx, baseVert, firstInst) =
                            checkCubes ()
                            vkCmdDrawIndexed(cmd, idxCount, instCount, firstIdx, baseVert, firstInst)
                        member _.End() =
                            vkCmdEndRenderPass(cmd)
                      interface IStencilRenderPass with
                        member _.SetStencilReferences(front, back) =
                            vkCmdSetStencilReference(cmd, 1u, uint32 front)
                            vkCmdSetStencilReference(cmd, 2u, uint32 back)
                      interface IDepthBiasRenderPass with
                        member _.SetDepthBias(constantFactor, slopeFactor) =
                            vkCmdSetDepthBias(cmd, constantFactor, 0.0f, slopeFactor) }

                member _.BeginComputePass(_label) =
                    let mutable boundLayout = 0UL
                    let mutable dispatched = false
                    let emitComputeBarrier () =
                        let mutable mb = Unchecked.defaultof<VkMemoryBarrier>
                        mb.sType <- VK_STRUCTURE_TYPE_MEMORY_BARRIER
                        mb.srcAccessMask <- VK_ACCESS_SHADER_WRITE_BIT
                        mb.dstAccessMask <- VK_ACCESS_SHADER_READ_BIT ||| VK_ACCESS_SHADER_WRITE_BIT ||| VK_ACCESS_TRANSFER_READ_BIT
                        let h = GCHandle.Alloc(mb, GCHandleType.Pinned)
                        try
                            vkCmdPipelineBarrier(
                                cmd,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT ||| VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0u, 1u, h.AddrOfPinnedObject(), 0u, 0n, 0u, 0n)
                        finally
                            h.Free()
                    { new IGpuComputePass with
                        member _.SetPipeline(p) =
                            let po = computePipes.[p.Id]
                            boundLayout <- po.Layout
                            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, po.Pipeline)
                        member _.SetBindGroup(slot, bg) =
                            let go = groups.[bg.Id]
                            if go.CubeSlots.Length > 0 then
                                invalidArg "bg" "cube textures are not supported in compute passes"
                            for tid in go.SampledTextures do
                                transitionImage cmd textures.[tid] VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                            let mutable ds = go.Handle
                            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, boundLayout, slot, 1u, &ds, 0u, 0n)
                        member _.DispatchWorkgroups(gx, gy, gz) =
                            if dispatched then emitComputeBarrier ()
                            vkCmdDispatch(cmd, gx, gy, gz)
                            dispatched <- true
                        member _.End() =
                            if dispatched then emitComputeBarrier () }

                member _.PrepareSampledTexture(tex) =
                    transitionImage cmd textures.[tex.Id] VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL

                member _.CopyBufferToBuffer(src, srcOff, dst, dstOff, size) =
                    let mutable r = Unchecked.defaultof<VkBufferCopy>
                    r.srcOffset <- srcOff; r.dstOffset <- dstOff; r.size <- size
                    vkCmdCopyBuffer(cmd, buffers.[src.Id].Handle, buffers.[dst.Id].Handle, 1u, &r)

                member _.CopyBufferToTexture(src, srcOff, bytesPerRow, dst, x, y, w, h) =
                    let t = textures.[dst.Id]
                    rejectCube "CopyBufferToTexture" (isCube t)
                    let bpp = bytesPerPixel t.Format
                    transitionImage cmd t VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                    let mutable r = Unchecked.defaultof<VkBufferImageCopy>
                    r.bufferOffset <- srcOff
                    r.bufferRowLength <- (if bytesPerRow = 0u then w else bytesPerRow / bpp)
                    r.bufferImageHeight <- h
                    let mutable sub = Unchecked.defaultof<VkImageSubresourceLayers>
                    sub.aspectMask <- aspectMask t.Format; sub.mipLevel <- 0u; sub.baseArrayLayer <- 0u; sub.layerCount <- 1u
                    r.imageSubresource <- sub
                    r.offsetX <- int32 x; r.offsetY <- int32 y; r.extentW <- w; r.extentH <- h; r.extentD <- 1u
                    vkCmdCopyBufferToImage(cmd, buffers.[src.Id].Handle, t.Handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &r)
                    transitionImage cmd t VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL

                member _.CopyTextureToBuffer(src, x, y, w, h, dst, dstOff, bytesPerRow) =
                    let t = textures.[src.Id]
                    rejectCube "CopyTextureToBuffer" (isCube t)
                    let bpp = bytesPerPixel t.Format
                    transitionImage cmd t VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                    let mutable r = Unchecked.defaultof<VkBufferImageCopy>
                    r.bufferOffset <- dstOff
                    r.bufferRowLength <- (if bytesPerRow = 0u then w else bytesPerRow / bpp)
                    r.bufferImageHeight <- h
                    let mutable sub = Unchecked.defaultof<VkImageSubresourceLayers>
                    sub.aspectMask <- aspectMask t.Format; sub.mipLevel <- 0u; sub.baseArrayLayer <- 0u; sub.layerCount <- 1u
                    r.imageSubresource <- sub
                    r.offsetX <- int32 x; r.offsetY <- int32 y; r.extentW <- w; r.extentH <- h; r.extentD <- 1u
                    vkCmdCopyImageToBuffer(cmd, t.Handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffers.[dst.Id].Handle, 1u, &r)

                member _.CopyTextureToTexture(src, dst, w, h) =
                    let st = textures.[src.Id]
                    let dt = textures.[dst.Id]
                    rejectCube "CopyTextureToTexture" (isCube st || isCube dt)
                    transitionImage cmd st VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                    transitionImage cmd dt VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                    let mutable r = Unchecked.defaultof<VkImageCopy>
                    let mutable ss = Unchecked.defaultof<VkImageSubresourceLayers>
                    ss.aspectMask <- aspectMask st.Format; ss.layerCount <- 1u
                    let mutable ds = Unchecked.defaultof<VkImageSubresourceLayers>
                    ds.aspectMask <- aspectMask dt.Format; ds.layerCount <- 1u
                    r.srcSubresource <- ss; r.dstSubresource <- ds
                    r.extentW <- w; r.extentH <- h; r.extentD <- 1u
                    vkCmdCopyImage(cmd, st.Handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dt.Handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &r)

                member _.Finish() =
                    checkVk "vkEndCommandBuffer" (vkEndCommandBuffer(cmd))
                    let id = allocId ()
                    cmdBufs.[id] <- { Handle = cmd; OwnedFramebuffers = List.ofSeq ownedFbs; OwnedRenderPasses = List.ofSeq ownedRps }
                    { Id = id } }

        member _.Submit(cmds: GpuCommandBuffer array) =
            let mutable fci = Unchecked.defaultof<VkFenceCreateInfo>
            fci.sType <- VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
            let mutable fence = 0UL
            checkVk "vkCreateFence" (vkCreateFence(device, &fci, 0n, &fence))
            let objs = cmds |> Array.map (fun c -> let o = cmdBufs.[c.Id] in cmdBufs.Remove c.Id |> ignore; o)
            let handles = objs |> Array.map (fun o -> o.Handle)
            let hC, pC = pinArray handles
            try
                let mutable si = Unchecked.defaultof<VkSubmitInfo>
                si.sType <- VK_STRUCTURE_TYPE_SUBMIT_INFO
                si.commandBufferCount <- uint32 handles.Length
                si.pCommandBuffers <- pC
                checkVk "vkQueueSubmit" (vkQueueSubmit(queue, 1u, &si, fence))
            finally
                freePin hC
            let id = allocId ()
            fences.[id] <- { Handle = fence; Cmds = List.ofArray objs }
            { Id = id }

        member _.WaitFence(fence: GpuFence, timeoutNs: uint64) =
            match fences.TryGetValue fence.Id with
            | false, _ -> true
            | true, obj ->
                let mutable h = obj.Handle
                let r = vkWaitForFences(device, 1u, &h, VK_TRUE, timeoutNs)
                if r = VK_TIMEOUT then false
                else
                    checkVk "vkWaitForFences" r
                    fences.Remove fence.Id |> ignore
                    vkDestroyFence(device, obj.Handle, 0n)
                    for cb in obj.Cmds do
                        for fb in cb.OwnedFramebuffers do vkDestroyFramebuffer(device, fb, 0n)
                        for rp in cb.OwnedRenderPasses do vkDestroyRenderPass(device, rp, 0n)
                        let mutable ch = cb.Handle
                        vkFreeCommandBuffers(device, cmdPool, 1u, &ch)
                    true

        member _.WaitIdle() =
            checkVk "vkDeviceWaitIdle" (vkDeviceWaitIdle(device))

        member _.Dispose() =
            if not disposed then
                disposed <- true
                vkDeviceWaitIdle(device) |> ignore
                for kv in fences do vkDestroyFence(device, kv.Value.Handle, 0n)
                fences.Clear()
                for kv in renderPipes do
                    vkDestroyPipeline(device, kv.Value.Pipeline, 0n)
                    vkDestroyRenderPass(device, kv.Value.RenderPass, 0n)
                    vkDestroyPipelineLayout(device, kv.Value.Layout, 0n)
                renderPipes.Clear()
                for kv in computePipes do
                    vkDestroyPipeline(device, kv.Value.Pipeline, 0n)
                    vkDestroyPipelineLayout(device, kv.Value.Layout, 0n)
                computePipes.Clear()
                for kv in layouts do vkDestroyDescriptorSetLayout(device, kv.Value.Handle, 0n)
                layouts.Clear()
                for kv in shaders do vkDestroyShaderModule(device, kv.Value.Handle, 0n)
                shaders.Clear()
                for kv in samplers do vkDestroySampler(device, kv.Value.Handle, 0n)
                samplers.Clear()
                for kv in views do vkDestroyImageView(device, kv.Value.Handle, 0n)
                views.Clear()
                for kv in textures do
                    vkDestroyImage(device, kv.Value.Handle, 0n)
                    vkFreeMemory(device, kv.Value.Memory, 0n)
                textures.Clear()
                for kv in buffers do
                    vkDestroyBuffer(device, kv.Value.Handle, 0n)
                    vkFreeMemory(device, kv.Value.Memory, 0n)
                buffers.Clear()
                vkDestroyDescriptorPool(device, descPool, 0n)
                vkDestroyCommandPool(device, cmdPool, 0n)
                vkDestroyDevice(device, 0n)
                vkDestroyInstance(instance, 0n)

    interface IStencilDevice with
        member this.CreateStencilRenderPipeline(desc, stencil) =
            this.CreateRenderPipelineInternal desc (Some stencil)

    interface ITextureLayerWriter with
        member _.WriteTextureLayer(texture, layer, data, offset, pitch, x, y, width, height) =
            let t =
                match textures.TryGetValue texture.Id with
                | true, t -> t
                | _ -> invalidArg "texture" "Unknown texture"
            let isCubeTex = isCube t
            let isArray2D = t.Desc.Dimension = TextureDimension.D2 && layer < t.Layers && t.Desc.Usage &&& TextureUsage.CopyDst = TextureUsage.CopyDst
            if isNull data then invalidArg "data" "Null texture data"
            if isCubeTex then
                if not (CubeRules.validWrite t.Desc layer (uint64 data.LongLength) offset pitch x y width height) then
                    invalidArg "data" "Invalid cube texture layer write"
            elif not isArray2D then
                invalidArg "texture" "Invalid texture layer write"
            let bpp = bytesPerPixel t.Format
            let start = int offset
            let rowBytes = int (width * bpp)
            let size = rowBytes * int height
            uploadStaging (uint64 size)
                (fun ptr ->
                    if height = 1u || pitch = uint32 rowBytes || pitch = 0u then
                        Marshal.Copy(data, start, ptr, size)
                    else
                        for row in 0 .. int height - 1 do
                            Marshal.Copy(data, start + row * int pitch, ptr + nativeint (row * rowBytes), rowBytes))
                (fun buffer cmd ->
                    if isCubeTex then
                        layerBarrier cmd t VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL layer 1u
                        copyBufferToLayer cmd buffer t width layer x y width height
                        layerBarrier cmd t VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL layer 1u
                    else
                        transitionImage cmd t VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                        copyBufferToLayer cmd buffer t width layer x y width height
                        transitionImage cmd t VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)

let create () : Result<IGpuDevice, string> =
    VulkanDevice.Create() |> Result.map (fun d -> d :> IGpuDevice)

/// Explicitly open a Vulkan physical device matching the given PCI vendor ID (e.g. 0x8086u for Intel).
let createForVendor (vendorId: uint32) : Result<IGpuDevice, string> =
    VulkanDevice.Create(vendorId = vendorId) |> Result.map (fun d -> d :> IGpuDevice)

/// Never substitute a native or CPU ICD for a missing Venus transport.
let createVenus () : Result<IGpuDevice, string> =
    VulkanDevice.Create(venusOnly = true) |> Result.map (fun d -> d :> IGpuDevice)
