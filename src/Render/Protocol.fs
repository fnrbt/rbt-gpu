module Rbt.Gpu.Render.Protocol

// Portable Render command protocol: a flat command stream covering every
// IGpuDevice operation, plus the batch/completion transport contract.
//
// Handles are allocated by the client and carried in the Create* commands.
// Bulk bytes never enter the command stream: writes name a zero-based index
// into Batch.Grants, and reads return through Completion.Outcome.

open Rbt.Gpu.Device

/// Largest encoded command stream, header included.
[<Literal>]
let MaxCommandBytes = 4194304 // 4 * 1024 * 1024

[<Literal>]
let MaxCommands = 65536

/// Largest single grant, aggregate of all grants in a batch, and largest read.
[<Literal>]
let MaxGrantBytes = 67108864 // 64 * 1024 * 1024

[<Literal>]
let MaxGrants = 1024

/// Retryable ITransport.Push error text.
[<Literal>]
let QueueFull = "Render submission queue full"

[<RequireQualifiedAccess; NoEquality; NoComparison>]
type Command =
    // --- resources ---
    | CreateBuffer of GpuBuffer * BufferDescriptor
    | DestroyBuffer of GpuBuffer
    /// buffer, offset, grant index
    | WriteBuffer of GpuBuffer * uint64 * int
    /// buffer, offset, requested byte length
    | ReadBuffer of GpuBuffer * uint64 * int
    | CreateTexture of GpuTexture * TextureDescriptor
    | DestroyTexture of GpuTexture
    /// texture, grant index, then the IGpuDevice.WriteTexture trailing args
    | WriteTexture of GpuTexture * int * uint32 * uint32 * uint32
    /// texture, layer (cube face 0..5), grant index, source byte offset into the
    /// grant, source byte pitch between rows, then destination x, y, width, height
    /// in texels. Requires ITextureLayerWriter; empty regions are invalid.
    | WriteTextureLayer of GpuTexture * uint32 * int * uint64 * uint32 * uint32 * uint32 * uint32 * uint32
    | CreateTextureView of GpuTextureView * GpuTexture * TextureViewDescriptor
    | DestroyTextureView of GpuTextureView
    | CreateSampler of GpuSampler * SamplerDescriptor
    | DestroySampler of GpuSampler
    | CreateShaderModule of GpuShaderModule * ShaderModuleDescriptor
    | DestroyShaderModule of GpuShaderModule
    | CreateBindGroupLayout of GpuBindGroupLayout * BindGroupLayoutDescriptor
    | DestroyBindGroupLayout of GpuBindGroupLayout
    | CreateBindGroup of GpuBindGroup * BindGroupDescriptor
    | DestroyBindGroup of GpuBindGroup
    | CreateRenderPipeline of GpuRenderPipeline * RenderPipelineDescriptor
    /// Requires IStencilDevice and a Depth24PlusStencil8 depth-stencil state.
    | CreateStencilRenderPipeline of GpuRenderPipeline * RenderPipelineDescriptor * StencilState
    | DestroyRenderPipeline of GpuRenderPipeline
    | CreateComputePipeline of GpuComputePipeline * ComputePipelineDescriptor
    | DestroyComputePipeline of GpuComputePipeline
    // --- the single implicit active encoder ---
    | BeginEncoder
    | Finish of GpuCommandBuffer
    | BeginRenderPass of RenderPassDescriptor
    | BeginComputePass of string
    | EndRenderPass
    | EndComputePass
    | PrepareSampledTexture of GpuTexture
    | CopyBufferToBuffer of GpuBuffer * uint64 * GpuBuffer * uint64 * uint64
    | CopyBufferToTexture of GpuBuffer * uint64 * uint32 * GpuTexture * uint32 * uint32 * uint32 * uint32
    | CopyTextureToBuffer of GpuTexture * uint32 * uint32 * uint32 * uint32 * GpuBuffer * uint64 * uint32
    | CopyTextureToTexture of GpuTexture * GpuTexture * uint32 * uint32
    // --- passes ---
    | SetRenderPipeline of GpuRenderPipeline
    | SetComputePipeline of GpuComputePipeline
    | SetBindGroup of uint32 * GpuBindGroup
    | SetVertexBuffer of uint32 * GpuBuffer * uint64
    | SetIndexBuffer of GpuBuffer * IndexFormat * uint64
    | SetViewport of float32 * float32 * float32 * float32 * float32 * float32
    | SetScissorRect of uint32 * uint32 * uint32 * uint32
    | SetBlendConstant of Color4
    /// Sets both the front and back references.
    | SetStencilReference of uint32
    /// front, back. Requires IStencilRenderPass and a Depth24PlusStencil8 attachment.
    | SetStencilReferences of byte * byte
    | Draw of uint32 * uint32 * uint32 * uint32
    | DrawIndexed of uint32 * uint32 * uint32 * int32 * uint32
    | DispatchWorkgroups of uint32 * uint32 * uint32
    // --- queue ---
    | Submit of GpuCommandBuffer array
    | WaitIdle

type Batch = {
    Serial: uint64
    Commands: byte[]
    Grants: byte[][]
}

#if !RBT
/// Zero-copy slice view over an encoded command stream and its grant payloads.
/// Allows Render/1 transports and sessions to pass slices without defensive byte[] copies.
[<Struct>]
type BatchView = {
    Serial: uint64
    Commands: System.ReadOnlyMemory<byte>
    Grants: System.ReadOnlyMemory<byte>[]
}
#endif

type Completion = {
    Serial: uint64
    Outcome: Result<byte[] option, string>
}

type ITransport =
    abstract Push : Batch -> Result<unit, string>
    /// serial, timeout in nanoseconds
    abstract Wait : uint64 * uint64 -> Completion option

/// Optional zero-copy transport extension: accepts a Batch whose Commands and Grants
/// arrays are already exclusively owned by the producer (e.g. Render.Client), skipping
/// defensive deep copies in Ring.Push.
type IOwnedTransport =
    inherit ITransport
    abstract PushOwned : Batch -> Result<unit, string>
