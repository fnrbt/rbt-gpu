module Gpu.SemanticAuditRegressionTests

// Permanent regression tests for every rbt-gpu semantic bug documented in
// the D3D/VirGL semantic code audit (plus Operation.BlitResolve). Covers IR,
// TGSI emission/execution, VirGL wire packets, and SoftwareDevice execution.

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.Globalization
open System.Text
open Gpu.Ir
open Gpu.Virgl
open Rbt.Gpu.Device
open Rbt.Gpu.Virgl
open Rbt.Gpu.Software
open Rbt.Gpu.Frontends

// --- shared helpers ---------------------------------------------------------

let private ok = function Ok x -> x | Error e -> failwith e

let private f32Bits (x: float32) : uint32 = BitConverter.SingleToUInt32Bits x
let private bitsF32 (u: uint32) : float32 = BitConverter.UInt32BitsToSingle u

let private toBytes (words: uint32 list) : byte[] =
    let bs = Array.zeroCreate<byte> (words.Length * 4)
    words |> List.iteri (fun i w -> BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(bs, i * 4, 4), w))
    bs

let private floatsToBytes (fs: float32[]) : byte[] =
    let bs = Array.zeroCreate<byte> (fs.Length * 4)
    Buffer.BlockCopy(fs, 0, bs, 0, bs.Length)
    bs

let private assertNear (label: string) (expected: float32) (actual: float32) (tol: float32) =
    if Single.IsNaN actual || MathF.Abs(actual - expected) > tol then
        failwithf "%s: expected %g, got %g (err=%g > tol=%g)" label expected actual (MathF.Abs(actual - expected)) tol

// --- minimal TGSI text evaluator (for verifying Backends/Virgl.fs math) -----

/// Evaluates straight-line Gallium TGSI emitted by Gpu.Virgl.emitTgsi for
/// verifying transcendental math (Atan2, Asin, Acos, Atan) and non-finite
/// immediates directly from the generated TGSI text.
let private evalTgsi (text: string) (inputs: Map<int, float32[]>) : Map<int, float32[]> =
    let temps = Dictionary<int, float32[]>()
    let outs = Dictionary<int, float32[]>()
    let imms = ResizeArray<float32[]>()

    let getReg (dict: Dictionary<int, float32[]>) idx =
        match dict.TryGetValue idx with
        | true, v -> v
        | _ ->
            let v = Array.zeroCreate<float32> 4
            dict.[idx] <- v
            v

    let parseIdx (s: string) =
        let lb = s.IndexOf('[')
        let rb = s.IndexOf(']', lb + 1)
        int (s.Substring(lb + 1, rb - lb - 1))

    let parseMask (s: string) =
        let dot = s.LastIndexOf('.')
        if dot < 0 then [| 0; 1; 2; 3 |]
        else
            let part = s.Substring(dot + 1)
            [| for ch in part ->
                match ch with 'x' -> 0 | 'y' -> 1 | 'z' -> 2 | 'w' -> 3 | _ -> failwithf "bad mask %s" s |]

    let parseSwizzle (s: string) =
        let dot = s.LastIndexOf('.')
        if dot < 0 then [| 0; 1; 2; 3 |]
        else
            let part = s.Substring(dot + 1)
            let lanes =
                [| for ch in part ->
                    match ch with 'x' -> 0 | 'y' -> 1 | 'z' -> 2 | 'w' -> 3 | _ -> failwithf "bad swizzle %s" s |]
            Array.init 4 (fun i -> lanes.[min i (lanes.Length - 1)])

    let readSrc (raw: string) : float32[] =
        let mutable s = raw.Trim()
        let mutable neg = false
        let mutable absMod = false
        if s.StartsWith("-") then
            neg <- true
            s <- s.Substring(1)
        if s.StartsWith("|") && s.EndsWith("|") then
            absMod <- true
            s <- s.Substring(1, s.Length - 2)
        let baseVec =
            if s.StartsWith("TEMP[") then getReg temps (parseIdx s)
            elif s.StartsWith("IN[") then
                match inputs.TryFind(parseIdx s) with
                | Some v -> v
                | Option.None -> [| 0f; 0f; 0f; 0f |]
            elif s.StartsWith("IMM[") then imms.[parseIdx s]
            else failwithf "unsupported TGSI source: %s" raw
        let swz = parseSwizzle s
        Array.init 4 (fun i ->
            let mutable v = baseVec.[swz.[i]]
            if absMod then v <- MathF.Abs v
            if neg then v <- -v
            v)

    let writeDst (raw: string) (vals: float32[]) =
        let s = raw.Trim()
        let target =
            if s.StartsWith("TEMP[") then getReg temps (parseIdx s)
            elif s.StartsWith("OUT[") then getReg outs (parseIdx s)
            else failwithf "unsupported TGSI dest: %s" raw
        for lane in parseMask s do
            target.[lane] <- vals.[lane]

    for rawLine in text.Split('\n') do
        let line = rawLine.Trim()
        if line = "" || line = "VERT" || line = "FRAG" || line = "COMP" ||
           line.StartsWith("PROPERTY ") || line.StartsWith("DCL ") then ()
        elif line.StartsWith("IMM[") then
            let braceL = line.IndexOf('{')
            let braceR = line.IndexOf('}')
            let body = line.Substring(braceL + 1, braceR - braceL - 1)
            let parts = body.Split(',') |> Array.map (fun p -> p.Trim())
            if line.Contains("FLT32") then
                imms.Add(parts |> Array.map (fun p -> Single.Parse(p, CultureInfo.InvariantCulture)))
            elif line.Contains("UINT32") then
                imms.Add(parts |> Array.map (fun p -> bitsF32 (UInt32.Parse(p, CultureInfo.InvariantCulture))))
            elif line.Contains("INT32") then
                imms.Add(parts |> Array.map (fun p -> bitsF32 (uint32 (Int32.Parse(p, CultureInfo.InvariantCulture)))))
            else failwithf "unsupported IMM kind: %s" line
        else
            let colon = line.IndexOf(':')
            let inst = (if colon >= 0 then line.Substring(colon + 1) else line).Trim()
            if inst = "END" || inst = "RET" then ()
            else
                let sp = inst.IndexOf(' ')
                let op = inst.Substring(0, sp)
                let args = inst.Substring(sp + 1).Split(',') |> Array.map (fun a -> a.Trim())
                let dst = args.[0]
                let res =
                    match op with
                    | "MOV" -> readSrc args.[1]
                    | "ADD" ->
                        let a, b = readSrc args.[1], readSrc args.[2]
                        Array.init 4 (fun i -> a.[i] + b.[i])
                    | "MUL" ->
                        let a, b = readSrc args.[1], readSrc args.[2]
                        Array.init 4 (fun i -> a.[i] * b.[i])
                    | "MAD" ->
                        let a, b, c = readSrc args.[1], readSrc args.[2], readSrc args.[3]
                        Array.init 4 (fun i -> a.[i] * b.[i] + c.[i])
                    | "DIV" ->
                        let a, b = readSrc args.[1], readSrc args.[2]
                        Array.init 4 (fun i -> a.[i] / b.[i])
                    | "MIN" ->
                        let a, b = readSrc args.[1], readSrc args.[2]
                        Array.init 4 (fun i -> MathF.Min(a.[i], b.[i]))
                    | "MAX" ->
                        let a, b = readSrc args.[1], readSrc args.[2]
                        Array.init 4 (fun i -> MathF.Max(a.[i], b.[i]))
                    | "SQRT" ->
                        let a = readSrc args.[1]
                        let v = MathF.Sqrt(a.[0])
                        [| v; v; v; v |]
                    | "FSLT" ->
                        let a, b = readSrc args.[1], readSrc args.[2]
                        Array.init 4 (fun i -> bitsF32 (if a.[i] < b.[i] then 0xFFFFFFFFu else 0u))
                    | "FSEQ" ->
                        let a, b = readSrc args.[1], readSrc args.[2]
                        Array.init 4 (fun i -> bitsF32 (if a.[i] = b.[i] then 0xFFFFFFFFu else 0u))
                    | "UCMP" ->
                        let c, a, b = readSrc args.[1], readSrc args.[2], readSrc args.[3]
                        Array.init 4 (fun i -> if f32Bits c.[i] <> 0u then a.[i] else b.[i])
                    | _ -> failwithf "unsupported TGSI op in test evaluator: %s" inst
                writeDst dst res

    outs |> Seq.map (fun kv -> kv.Key, kv.Value) |> Map.ofSeq

// --- D3D9 bytecode builder helpers ------------------------------------------

module private D3D9Asm =
    let vs20 = 0xfffe0200u
    let ps20 = 0xffff0200u
    let ps30 = 0xffff0300u

    let reg (file: uint32) (index: int) =
        0x80000000u ||| ((file &&& 7u) <<< 28) ||| ((file &&& 24u) <<< 8) ||| uint32 index

    let maskBits (m: string) =
        let mutable b = 0u
        for c in m do
            match c with
            | 'x' -> b <- b ||| 1u
            | 'y' -> b <- b ||| 2u
            | 'z' -> b <- b ||| 4u
            | 'w' -> b <- b ||| 8u
            | _ -> failwithf "bad mask %s" m
        b <<< 16

    let swizBits (s: string) =
        let mutable b = 0u
        for i in 0 .. 3 do
            let ch = s.[min i (s.Length - 1)]
            let lane = match ch with 'x' -> 0u | 'y' -> 1u | 'z' -> 2u | 'w' -> 3u | _ -> failwithf "bad swiz %s" s
            b <- b ||| (lane <<< (16 + 2 * i))
        b

    let dst file index mask = reg file index ||| maskBits mask
    let src file index swiz = reg file index ||| swizBits swiz
    let op code (operands: uint32 list) = (uint32 code ||| (uint32 operands.Length <<< 24)) :: operands
    let opCtrl code ctrl (operands: uint32 list) =
        (uint32 code ||| (uint32 ctrl <<< 16) ||| (uint32 operands.Length <<< 24)) :: operands
    let dcl token target = op 31 [ token ||| 0x80000000u; target ]
    let def index (vals: float32 list) = op 81 (dst 2u index "xyzw" :: (vals |> List.map f32Bits))
    let program version (instrs: uint32 list list) =
        toBytes ([ version ] @ List.concat instrs @ [ 0x0000ffffu ])

// --- DXBC SM5 container builder helpers -------------------------------------

module private DxbcAsm =
    let private align4 (n: int) = (n + 3) &&& ~~~3

    let private chunk (tag: string) (payload: byte[]) : byte[] =
        let out = Array.zeroCreate<byte> (8 + payload.Length)
        Encoding.ASCII.GetBytes(tag, 0, 4, out, 0) |> ignore
        BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(out, 4, 4), uint32 payload.Length)
        Buffer.BlockCopy(payload, 0, out, 8, payload.Length)
        out

    /// Signature chunk (ISGN / OSGN): (name, semanticIdx, sysVal, compType, reg, mask, rwMask)
    let private signatureChunk (tag: string) (elems: (string * int * int * int * int * int * int) list) : byte[] =
        let headerSize = 8 + elems.Length * 24
        let names = ResizeArray<byte>()
        let offsets = Array.zeroCreate<int> elems.Length
        elems |> List.iteri (fun i (name, _, _, _, _, _, _) ->
            offsets.[i] <- headerSize + names.Count
            for b in Encoding.ASCII.GetBytes name do names.Add b
            names.Add 0uy)
        while (headerSize + names.Count) % 4 <> 0 do names.Add 0uy
        let payload = Array.zeroCreate<byte> (headerSize + names.Count)
        BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(payload, 0, 4), uint32 elems.Length)
        BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(payload, 4, 4), 8u)
        elems |> List.iteri (fun i (_, semIdx, sv, compTy, reg, mask, rwMask) ->
            let off = 8 + i * 24
            BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(payload, off + 0, 4), uint32 offsets.[i])
            BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(payload, off + 4, 4), uint32 semIdx)
            BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(payload, off + 8, 4), uint32 sv)
            BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(payload, off + 12, 4), uint32 compTy)
            BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(payload, off + 16, 4), uint32 reg)
            payload.[off + 20] <- byte mask
            payload.[off + 21] <- byte rwMask)
        for i = 0 to names.Count - 1 do payload.[headerSize + i] <- names.[i]
        chunk tag payload

    let buildPs50 (ins: (string * int * int * int * int * int * int) list)
                  (outs: (string * int * int * int * int * int * int) list)
                  (bodyWords: uint32 list) : byte[] =
        let shdrWords = [ 0x00000050u; uint32 (bodyWords.Length + 2) ] @ bodyWords
        let c1 = signatureChunk "ISGN" ins
        let c2 = signatureChunk "OSGN" outs
        let c3 = chunk "SHDR" (toBytes shdrWords)
        let chunks = [| c1; c2; c3 |]
        let tableStart = 32
        let firstChunk = tableStart + 4 * chunks.Length
        let mutable total = firstChunk
        let offs = Array.zeroCreate<int> chunks.Length
        for i = 0 to chunks.Length - 1 do
            offs.[i] <- total
            total <- total + chunks.[i].Length
        let out = Array.zeroCreate<byte> total
        Encoding.ASCII.GetBytes("DXBC", 0, 4, out, 0) |> ignore
        BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(out, 20, 4), 1u)
        BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(out, 24, 4), uint32 total)
        BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(out, 28, 4), uint32 chunks.Length)
        for i = 0 to chunks.Length - 1 do
            BinaryPrimitives.WriteUInt32LittleEndian(Span<byte>(out, tableStart + 4 * i, 4), uint32 offs.[i])
            Buffer.BlockCopy(chunks.[i], 0, out, offs.[i], chunks.[i].Length)
        out

    let op code (operands: uint32 list) = (uint32 code ||| (uint32 (1 + operands.Length) <<< 24)) :: operands
    let dstMask file mask reg = [ 0x00100002u ||| (uint32 file <<< 12) ||| (uint32 mask <<< 4); uint32 reg ]
    let srcSwiz file swiz reg =
        let mutable s = 0u
        for i in 0 .. 3 do
            let ch = (swiz : string).[min i (swiz.Length - 1)]
            let lane = match ch with 'x' -> 0u | 'y' -> 1u | 'z' -> 2u | 'w' -> 3u | _ -> 0u
            s <- s ||| (lane <<< (4 + 2 * i))
        [ 0x00100006u ||| (uint32 file <<< 12) ||| s; uint32 reg ]
    let srcScalar file lane reg = [ 0x0010000au ||| (uint32 file <<< 12) ||| (uint32 lane <<< 4); uint32 reg ]
    let immVec4 (a: uint32) (b: uint32) (c: uint32) (d: uint32) = [ 0x00004002u; a; b; c; d ]
    let immScalar (a: uint32) = [ 0x00004001u; a ]

// --- SoftwareDevice helper for pixel/float rendering tests ------------------

/// Flip clip-space Y in a vertex kernel, matching user/gpu-worker/Dxbc.fs.
let private flipVertexPositionY (kernel: Kernel) : Kernel =
    let mutable nextId = kernel.NextId
    let fresh () = let id = nextId in nextId <- nextId + 1; id
    let rec mapBlock (b: Block) : Block =
        { Instrs = b.Instrs |> List.collect (function
            | Instr.StoreBuiltin(Builtin.Position, pos) ->
                let y, ny, flipped = fresh (), fresh (), fresh ()
                [ Instr.Extract(y, Scalar F32, pos, 1)
                  Instr.Un(ny, Scalar F32, UnOp.Neg, y)
                  Instr.Insert(flipped, Vec(F32, 4), pos, 1, ny)
                  Instr.StoreBuiltin(Builtin.Position, flipped) ]
            | Instr.If(c, t, e) -> [ Instr.If(c, mapBlock t, mapBlock e) ]
            | Instr.Loop bd -> [ Instr.Loop(mapBlock bd) ]
            | other -> [ other ]) }
    { kernel with Body = mapBlock kernel.Body; NextId = nextId }

/// Build a simple pass-through vertex shader (pos: loc 0, v1: loc 1 -> out slot outSlot).
let private makePassThroughVs (outSlot: int) (flipY: bool) : Kernel =
    let b = Builder()
    let pos = b.Fresh() in b.Emit(Instr.LoadInput(pos, Vec(F32, 4), 0))
    let v1 = b.Fresh() in b.Emit(Instr.LoadInput(v1, Vec(F32, 4), 1))
    b.Emit(Instr.StoreBuiltin(Builtin.Position, pos))
    b.Emit(Instr.StoreOutput(outSlot, v1))
    b.Emit(Instr.Return)
    let k = {
        Name = "vs"; Stage = Stage.Vertex
        Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "pos" }; { Index = 1; Ty = Vec(F32, 4); Name = "v1" } ]
        Outputs = [ { Index = outSlot; Ty = Vec(F32, 4); Name = "out0" } ]
        Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }
    if flipY then flipVertexPositionY k else k

/// Render triangles on SoftwareDevice into a w x h target and return raw bytes.
let private renderSoftware (format: TextureFormat) (w: uint32) (h: uint32)
                           (vsKernel: Kernel) (fsKernel: Kernel)
                           (frontFace: FrontFace) (vertices: float32[])
                           (extraSetup: (IGpuDevice -> GpuBindGroupLayout[] * GpuBindGroup option) option) : byte[] =
    use dev = SoftwareDevice.create () |> ok
    let vs = dev.CreateShaderModule { Source = IrKernel vsKernel; Label = "vs" } |> ok
    let fs = dev.CreateShaderModule { Source = IrKernel fsKernel; Label = "fs" } |> ok
    let bgls, bgOpt =
        match extraSetup with
        | Some f -> f dev
        | Option.None -> [||], Option.None
    let attrs =
        vsKernel.Inputs
        |> List.sortBy (fun i -> i.Index)
        |> List.mapi (fun i inp ->
            { Format = VertexFormat.Float32x4; Offset = uint64 (i * 16); ShaderLocation = uint32 inp.Index })
        |> Array.ofList
    let stride = uint64 (attrs.Length * 16)
    let pipe =
        dev.CreateRenderPipeline {
            BindGroupLayouts = bgls
            VertexShader = vs; VertexEntryPoint = "main"
            VertexBuffers = [| { ArrayStride = stride; StepMode = VertexStepMode.Vertex; Attributes = attrs } |]
            FragmentShader = Some fs; FragmentEntryPoint = "main"
            Targets = [| { Format = format; Blend = Option.None; WriteMask = ColorWriteMask.All } |]
            Primitive = { Topology = PrimitiveTopology.TriangleList; FrontFace = frontFace; CullMode = CullMode.None }
            DepthStencil = Option.None; Label = "pipe"
        } |> ok
    let vBytes = floatsToBytes vertices
    let vb = dev.CreateBuffer { Size = uint64 vBytes.Length; Usage = BufferUsage.Vertex ||| BufferUsage.CopyDst; Label = "vb" }
    dev.WriteBuffer(vb, 0UL, vBytes)
    let tex =
        dev.CreateTexture {
            Width = w; Height = h; DepthOrArrayLayers = 1u; MipLevelCount = 1u; Dimension = TextureDimension.D2
            Format = format; Usage = TextureUsage.RenderAttachment ||| TextureUsage.CopySrc; Label = "rt"
        }
    let view = dev.CreateTextureView(tex, { Format = Option.None; BaseMipLevel = 0u; MipLevelCount = 1u; BaseArrayLayer = 0u; ArrayLayerCount = 1u })
    let bpp = match format with TextureFormat.RGBA32Float -> 16u | _ -> 4u
    let rb = dev.CreateBuffer { Size = uint64 (w * h * bpp); Usage = BufferUsage.CopyDst; Label = "rb" }
    let enc = dev.CreateCommandEncoder()
    let pass =
        enc.BeginRenderPass {
            ColorAttachments = [| { View = view; LoadOp = LoadOp.Clear; StoreOp = StoreOp.Store
                                    ClearValue = { R = 0f; G = 0f; B = 0f; A = 0f } } |]
            DepthStencilAttachment = Option.None; Label = "pass"
        }
    pass.SetPipeline pipe
    match bgOpt with Some bg -> pass.SetBindGroup(0u, bg) | Option.None -> ()
    pass.SetVertexBuffer(0u, vb, 0UL)
    pass.Draw(uint32 (vBytes.Length / int stride), 1u, 0u, 0u)
    pass.End()
    enc.CopyTextureToBuffer(tex, 0u, 0u, w, h, rb, 0UL, w * bpp)
    let fence = dev.Submit [| enc.Finish() |]
    if not (dev.WaitFence(fence, 5_000_000_000UL)) then failwith "SoftwareDevice fence timeout"
    let out = Array.zeroCreate<byte> (int (w * h * bpp))
    dev.ReadBuffer(rb, 0UL, out)
    out

// --- Recording transport for VirGL packet inspection ------------------------

type private PacketRecorder() =
    let streams = ResizeArray<uint32[]>()
    let decoded = ResizeArray<DecodedCommand>()
    let mutable fence = 1UL
    member _.Streams = streams
    member _.Decoded = decoded
    interface IVirglTransport with
        member _.DeviceName = "PacketRecorder"
        member _.CreateResource(_, _) = ()
        member _.DestroyResource(_) = ()
        member _.UploadResource(_, _, _, _, _, _, _, _, _, _) = ()
        member _.DownloadResource(_, _, _, _, _, _, _, _, _, _) = ()
        member _.Submit3d(words) =
            streams.Add words
            match decodeAndValidateStream words with
            | Error e -> failwithf "invalid VirGL stream: %s" e
            | Ok cmds -> decoded.AddRange cmds
            let f = fence in fence <- fence + 1UL; f
        member _.WaitFence(_, _) = true

// ============================================================================
// REGRESSION TESTS
// ============================================================================

// --- Bug #1a: D3D9 vFace winding sign (D3D9Reader.fs) -----------------------

let private testBug01D3D9VFaceWinding () : Result<unit, string> =
    // ps_3_0: dcl vFace; def c0=(0,1,0,1) [green=front]; def c1=(1,0,0,1) [red=back]; cmp oC0, vFace, c0, c1
    let psBytes =
        D3D9Asm.program D3D9Asm.ps30 [
            D3D9Asm.dcl 0u (D3D9Asm.dst 17u 1 "xyzw")          // dcl vFace
            D3D9Asm.def 0 [ 0f; 1f; 0f; 1f ]                   // c0 = green (front)
            D3D9Asm.def 1 [ 1f; 0f; 0f; 1f ]                   // c1 = red (back)
            D3D9Asm.op 88 [ D3D9Asm.dst 8u 0 "xyzw"; D3D9Asm.src 17u 1 "xxxx"; D3D9Asm.src 2u 0 "xyzw"; D3D9Asm.src 2u 1 "xyzw" ]
        ]
    let fsKernel = Gpu.D3D9Reader.decodeBytes psBytes |> ok
    // Simple flipped-Y D3D vertex shader (matching user/gpu-worker/Dxbc.fs)
    let vsKernel =
        let b = Builder()
        let pos = b.Fresh() in b.Emit(Instr.LoadInput(pos, Vec(F32, 4), 0))
        b.Emit(Instr.StoreBuiltin(Builtin.Position, pos))
        b.Emit(Instr.Return)
        flipVertexPositionY {
            Name = "vs"; Stage = Stage.Vertex
            Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "pos" } ]
            Outputs = []; Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0
            Body = b.Take(); NextId = b.NextId
        }
    // Two triangles in D3D clip space (+Y up):
    // Left half [-1, 0]: CW on screen (D3D front-facing): (-1,+1) -> (0,+1) -> (-1,-1), (0,+1) -> (0,-1) -> (-1,-1)
    // Right half [0, +1]: CCW on screen (D3D back-facing): (0,+1) -> (0,-1) -> (+1,+1), (+1,+1) -> (0,-1) -> (+1,-1)
    let verts = [|
        // Left (CW in D3D = front -> must be GREEN)
        -1f;  1f; 0.5f; 1f;   0f;  1f; 0.5f; 1f;  -1f; -1f; 0.5f; 1f;
         0f;  1f; 0.5f; 1f;   0f; -1f; 0.5f; 1f;  -1f; -1f; 0.5f; 1f;
        // Right (CCW in D3D = back -> must be RED)
         0f;  1f; 0.5f; 1f;   0f; -1f; 0.5f; 1f;   1f;  1f; 0.5f; 1f;
         1f;  1f; 0.5f; 1f;   0f; -1f; 0.5f; 1f;   1f; -1f; 0.5f; 1f
    |]
    // Pipeline uses FrontFace.CCW (matching d3d9 Engine.fs:1275-1279 & VirglDevice.fs:524)
    let px = renderSoftware TextureFormat.RGBA8Unorm 4u 2u vsKernel fsKernel FrontFace.CCW verts Option.None
    // Pixel (0, 0) is left (D3D front -> green: 0,255,0,255); pixel (3, 0) is right (D3D back -> red: 255,0,0,255)
    let left = px.[0], px.[1], px.[2], px.[3]
    let right = px.[12], px.[13], px.[14], px.[15]
    if left <> (0uy, 255uy, 0uy, 255uy) then
        Error (sprintf "D3D9 vFace front (CW) pixel mismatch: expected green (0,255,0,255), got %A" left)
    elif right <> (255uy, 0uy, 0uy, 255uy) then
        Error (sprintf "D3D9 vFace back (CCW) pixel mismatch: expected red (255,0,0,255), got %A" right)
    else Ok ()

// --- Bug #1b: DXBC SV_IsFrontFace winding sign (DxbcReader.fs) --------------

let private testBug01DxbcIsFrontFaceWinding () : Result<unit, string> =
    // ps_5_0: dcl_input_ps_sgv constant v0.x, is_front_face; dcl_output o0.xyzw; movc o0, v0.xxxx, green, red; ret
    let ins = [ "SV_IsFrontFace", 0, 9, 1, 0, 1, 1 ]
    let outs = [ "SV_Target", 0, 64, 3, 0, 15, 0 ]
    let body =
        List.concat [
            DxbcAsm.op (99 ||| 0x800) (DxbcAsm.dstMask 1 1 0 @ [ 9u ]) // dcl_input_ps_sgv constant v0.x, is_front_face
            DxbcAsm.op 101 (DxbcAsm.dstMask 2 15 0)                    // dcl_output o0.xyzw
            DxbcAsm.op 55 (                                            // movc o0.xyzw, v0.xxxx, green, red
                DxbcAsm.dstMask 2 15 0
                @ DxbcAsm.srcSwiz 1 "xxxx" 0
                @ DxbcAsm.immVec4 (f32Bits 0f) (f32Bits 1f) (f32Bits 0f) (f32Bits 1f)
                @ DxbcAsm.immVec4 (f32Bits 1f) (f32Bits 0f) (f32Bits 0f) (f32Bits 1f))
            DxbcAsm.op 62 []                                           // ret
        ]
    let dxbc = DxbcAsm.buildPs50 ins outs body
    let fsKernel = Gpu.DxbcReader.decodeBytes dxbc |> ok
    let vsKernel =
        let b = Builder()
        let pos = b.Fresh() in b.Emit(Instr.LoadInput(pos, Vec(F32, 4), 0))
        b.Emit(Instr.StoreBuiltin(Builtin.Position, pos))
        b.Emit(Instr.Return)
        flipVertexPositionY {
            Name = "vs"; Stage = Stage.Vertex
            Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "pos" } ]
            Outputs = []; Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0
            Body = b.Take(); NextId = b.NextId
        }
    let verts = [|
        // Left (D3D CW front -> green)
        -1f;  1f; 0.5f; 1f;   0f;  1f; 0.5f; 1f;  -1f; -1f; 0.5f; 1f;
         0f;  1f; 0.5f; 1f;   0f; -1f; 0.5f; 1f;  -1f; -1f; 0.5f; 1f;
        // Right (D3D CCW back -> red)
         0f;  1f; 0.5f; 1f;   0f; -1f; 0.5f; 1f;   1f;  1f; 0.5f; 1f;
         1f;  1f; 0.5f; 1f;   0f; -1f; 0.5f; 1f;   1f; -1f; 0.5f; 1f
    |]
    let px = renderSoftware TextureFormat.RGBA8Unorm 4u 2u vsKernel fsKernel FrontFace.CCW verts Option.None
    let left = px.[0], px.[1], px.[2], px.[3]
    let right = px.[12], px.[13], px.[14], px.[15]
    if left <> (0uy, 255uy, 0uy, 255uy) then
        Error (sprintf "DXBC SV_IsFrontFace front (CW) pixel mismatch: expected green, got %A" left)
    elif right <> (255uy, 0uy, 0uy, 255uy) then
        Error (sprintf "DXBC SV_IsFrontFace back (CCW) pixel mismatch: expected red, got %A" right)
    else Ok ()

// --- Bug #2a: VirGL TGSI Atan2 across all 4 quadrants + axes + (0,0) --------

let private testBug02VirglAtan2 () : Result<unit, string> =
    let makeKernel ty =
        let b = Builder()
        let y = b.Fresh() in b.Emit(Instr.LoadInput(y, ty, 0))
        let x = b.Fresh() in b.Emit(Instr.LoadInput(x, ty, 1))
        let r = b.Fresh() in b.Emit(Instr.Bin(r, ty, BinOp.Atan2, y, x))
        b.Emit(Instr.StoreOutput(0, r))
        b.Emit(Instr.Return)
        { Name = "atan2_fs"; Stage = Stage.Fragment
          Inputs = [ { Index = 0; Ty = ty; Name = "y" }; { Index = 1; Ty = ty; Name = "x" } ]
          Outputs = [ { Index = 0; Ty = ty; Name = "o" } ]
          Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId }

    // Scalar Atan2 across all 4 quadrants, axes, and (0,0)
    let scalarTgsi = emitTgsi (makeKernel (Scalar F32)) |> ok
    let cases = [
        ( 1f,  1f,  MathF.PI / 4f)
        ( 1f, -1f,  3f * MathF.PI / 4f)
        (-1f, -1f, -3f * MathF.PI / 4f)
        (-1f,  1f, -MathF.PI / 4f)
        ( 1f,  0f,  MathF.PI / 2f)
        (-1f,  0f, -MathF.PI / 2f)
        ( 0f,  1f,  0f)
        ( 0f, -1f,  MathF.PI)
        ( 0f,  0f,  0f)
        ( 3f,  4f,  MathF.Atan2(3f, 4f))
        (-4f,  3f,  MathF.Atan2(-4f, 3f))
        (100f, 1f,  MathF.Atan2(100f, 1f))
    ]
    for y, x, expected in cases do
        let outs = evalTgsi scalarTgsi (Map.ofList [ 0, [| y; 0f; 0f; 0f |]; 1, [| x; 0f; 0f; 0f |] ])
        assertNear (sprintf "TGSI atan2(%g,%g)" y x) expected outs.[0].[0] 1e-5f

    // Vec4 Atan2 (all 4 quadrants in one instruction)
    let vecTgsi = emitTgsi (makeKernel (Vec(F32, 4))) |> ok
    let vOuts = evalTgsi vecTgsi (Map.ofList [ 0, [| 1f; 1f; -1f; -1f |]; 1, [| 1f; -1f; -1f; 1f |] ])
    let expectedVec = [| MathF.PI / 4f; 3f * MathF.PI / 4f; -3f * MathF.PI / 4f; -MathF.PI / 4f |]
    for i in 0 .. 3 do
        assertNear (sprintf "TGSI vec4 atan2 lane %d" i) expectedVec.[i] vOuts.[0].[i] 1e-5f
    Ok ()

// --- Bug #2b: VirGL TGSI Asin, Acos, Atan -----------------------------------

let private testBug02VirglAsinAcosAtan () : Result<unit, string> =
    let makeUnKernel op ty =
        let b = Builder()
        let x = b.Fresh() in b.Emit(Instr.LoadInput(x, ty, 0))
        let r = b.Fresh() in b.Emit(Instr.Un(r, ty, op, x))
        b.Emit(Instr.StoreOutput(0, r))
        b.Emit(Instr.Return)
        { Name = "trig_fs"; Stage = Stage.Fragment
          Inputs = [ { Index = 0; Ty = ty; Name = "x" } ]
          Outputs = [ { Index = 0; Ty = ty; Name = "o" } ]
          Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId }

    let asinTgsi = emitTgsi (makeUnKernel UnOp.Asin (Scalar F32)) |> ok
    for x in [ -1f; -0.8660254f; -0.5f; 0f; 0.5f; 0.8660254f; 1f ] do
        let outs = evalTgsi asinTgsi (Map.ofList [ 0, [| x; 0f; 0f; 0f |] ])
        assertNear (sprintf "TGSI asin(%g)" x) (MathF.Asin x) outs.[0].[0] 1e-5f

    let acosTgsi = emitTgsi (makeUnKernel UnOp.Acos (Scalar F32)) |> ok
    for x in [ -1f; -0.5f; 0f; 0.5f; 1f ] do
        let outs = evalTgsi acosTgsi (Map.ofList [ 0, [| x; 0f; 0f; 0f |] ])
        assertNear (sprintf "TGSI acos(%g)" x) (MathF.Acos x) outs.[0].[0] 1e-5f

    let atanTgsi = emitTgsi (makeUnKernel UnOp.Atan (Scalar F32)) |> ok
    for x in [ -100f; -10f; -1f; -0.5f; 0f; 0.5f; 1f; 10f; 100f ] do
        let outs = evalTgsi atanTgsi (Map.ofList [ 0, [| x; 0f; 0f; 0f |] ])
        assertNear (sprintf "TGSI atan(%g)" x) (MathF.Atan x) outs.[0].[0] 1e-5f

    // Also test Vec4 Asin/Acos/Atan
    let vecAsin = emitTgsi (makeUnKernel UnOp.Asin (Vec(F32, 4))) |> ok
    let aOut = evalTgsi vecAsin (Map.ofList [ 0, [| -1f; -0.5f; 0.5f; 1f |] ])
    let expAsin = [| -MathF.PI / 2f; -MathF.PI / 6f; MathF.PI / 6f; MathF.PI / 2f |]
    for i in 0 .. 3 do assertNear (sprintf "TGSI vec4 asin[%d]" i) expAsin.[i] aOut.[0].[i] 1e-5f
    Ok ()

// --- Bug #4: D3D9 pow(0, 0) = 1 and nrm(0) = 0 (D3D9Alu.fs) -----------------

let private testBug04D3D9PowAndNrmZero () : Result<unit, string> =
    let fullScreenVerts (v1: float32 * float32 * float32 * float32) =
        let a, b, c, d = v1
        [| -1f; -1f; 0.5f; 1f;  a; b; c; d;
            3f; -1f; 0.5f; 1f;  a; b; c; d;
           -1f;  3f; 0.5f; 1f;  a; b; c; d |]

    let runFloatPs (psBytes: byte[]) (v0: float32 * float32 * float32 * float32) =
        let fsKernel = Gpu.D3D9Reader.decodeBytes psBytes |> ok
        let vsKernel = makePassThroughVs 0 false
        let bytes = renderSoftware TextureFormat.RGBA32Float 1u 1u vsKernel fsKernel FrontFace.CCW (fullScreenVerts v0) Option.None
        BitConverter.ToSingle(bytes, 0),
        BitConverter.ToSingle(bytes, 4),
        BitConverter.ToSingle(bytes, 8),
        BitConverter.ToSingle(bytes, 12)

    // ps_3_0: dcl_texcoord0 v0; pow oC0.x, v0.x, v0.y; pow oC0.y, v0.z, v0.w; mov oC0.zw, v0.zw
    let powPs =
        D3D9Asm.program D3D9Asm.ps30 [
            D3D9Asm.dcl 5u (D3D9Asm.dst 1u 0 "xyzw")
            D3D9Asm.op 32 [ D3D9Asm.dst 8u 0 "x"; D3D9Asm.src 1u 0 "xxxx"; D3D9Asm.src 1u 0 "yyyy" ]
            D3D9Asm.op 32 [ D3D9Asm.dst 8u 0 "y"; D3D9Asm.src 1u 0 "zzzz"; D3D9Asm.src 1u 0 "wwww" ]
            D3D9Asm.op 1  [ D3D9Asm.dst 8u 0 "zw"; D3D9Asm.src 1u 0 "zzzz" ]
        ]
    // pow(0, 0) = 1.0, pow(+Inf, 0) = 1.0
    let r0, r1, _, _ = runFloatPs powPs (0f, 0f, Single.PositiveInfinity, 0f)
    assertNear "D3D9 pow(0, 0)" 1f r0 1e-6f
    assertNear "D3D9 pow(+Inf, 0)" 1f r1 1e-6f
    // pow(0, 2) = 0.0, pow(2, 3) = 8.0
    let r2, r3, _, _ = runFloatPs powPs (0f, 2f, 2f, 3f)
    assertNear "D3D9 pow(0, 2)" 0f r2 1e-6f
    assertNear "D3D9 pow(2, 3)" 8f r3 1e-4f

    // ps_3_0: dcl_texcoord0 v0; nrm oC0, v0
    let nrmPs =
        D3D9Asm.program D3D9Asm.ps30 [
            D3D9Asm.dcl 5u (D3D9Asm.dst 1u 0 "xyzw")
            D3D9Asm.op 36 [ D3D9Asm.dst 8u 0 "xyzw"; D3D9Asm.src 1u 0 "xyzw" ]
        ]
    // nrm(0, 0, 0, 0) = (0, 0, 0, 0) — NOT NaN
    let nx, ny, nz, nw = runFloatPs nrmPs (0f, 0f, 0f, 0f)
    assertNear "D3D9 nrm(0).x" 0f nx 0f
    assertNear "D3D9 nrm(0).y" 0f ny 0f
    assertNear "D3D9 nrm(0).z" 0f nz 0f
    assertNear "D3D9 nrm(0).w" 0f nw 0f
    // nrm(0, 0, 0, 1) = (0, 0, 0, 0) — NOT FLT_MAX
    let nx2, ny2, nz2, nw2 = runFloatPs nrmPs (0f, 0f, 0f, 1f)
    assertNear "D3D9 nrm(0,0,0,1).x" 0f nx2 0f
    assertNear "D3D9 nrm(0,0,0,1).y" 0f ny2 0f
    assertNear "D3D9 nrm(0,0,0,1).z" 0f nz2 0f
    assertNear "D3D9 nrm(0,0,0,1).w" 0f nw2 0f
    // nrm(3, 4, 0, 5) = (0.6, 0.8, 0, 1.0)
    let nx3, ny3, nz3, nw3 = runFloatPs nrmPs (3f, 4f, 0f, 5f)
    assertNear "D3D9 nrm(3,4,0,5).x" 0.6f nx3 1e-5f
    assertNear "D3D9 nrm(3,4,0,5).y" 0.8f ny3 1e-5f
    assertNear "D3D9 nrm(3,4,0,5).z" 0.0f nz3 1e-5f
    assertNear "D3D9 nrm(3,4,0,5).w" 1.0f nw3 1e-5f
    Ok ()

// --- Bug #8: VirGL TGSI DCL MEMORY[0], SHARED (Backends/Virgl.fs) -----------

let private testBug08VirglDclMemoryShared () : Result<unit, string> =
    let b = Builder()
    let tid = b.Fresh() in b.Emit(Instr.LoadBuiltin(tid, Scalar U32, Builtin.WorkitemIdX))
    let four = b.Fresh() in b.Emit(Instr.Const(four, Scalar U32, CU32 4u))
    let off = b.Fresh() in b.Emit(Instr.Bin(off, Scalar U32, BinOp.Mul, tid, four))
    let one = b.Fresh() in b.Emit(Instr.Const(one, Scalar U32, CU32 1u))
    b.Emit(Instr.StoreShared(off, tid))
    b.Emit(Instr.Barrier)
    let prev = b.Fresh() in b.Emit(Instr.AtomicShared(prev, Scalar U32, AAdd, off, one))
    let loaded = b.Fresh() in b.Emit(Instr.LoadShared(loaded, Scalar U32, off))
    let sum = b.Fresh() in b.Emit(Instr.Bin(sum, Scalar U32, BinOp.Add, prev, loaded))
    b.Emit(Instr.StoreBuffer(0, off, sum))
    b.Emit(Instr.Return)
    let k : Kernel = {
        Name = "shared_cs"; Stage = Stage.Compute (64, 1, 1)
        Inputs = []; Outputs = []; Uniforms = []
        Buffers = [ { Binding = 0; ElementTy = Scalar U32; Name = "out" } ]
        Textures = []; SharedBytes = 256; Body = b.Take(); NextId = b.NextId
    }
    let tgsi = emitTgsi k |> ok
    let declIdx = tgsi.IndexOf("DCL MEMORY[0], SHARED")
    let bodyIdx = tgsi.IndexOf("0: ")
    if declIdx < 0 then Error (sprintf "missing DCL MEMORY[0], SHARED in TGSI:\n%s" tgsi)
    elif declIdx > bodyIdx then Error "DCL MEMORY[0], SHARED emitted after body instructions"
    elif not (tgsi.Contains("STORE MEMORY[0]")) || not (tgsi.Contains("LOAD ")) || not (tgsi.Contains("ATOMUADD ")) then
        Error (sprintf "missing shared memory instructions:\n%s" tgsi)
    else
        // Compute kernel without shared memory must NOT declare MEMORY[0], SHARED
        let b2 = Builder()
        let z = b2.Fresh() in b2.Emit(Instr.Const(z, Scalar U32, CU32 0u))
        b2.Emit(Instr.StoreBuffer(0, z, z))
        b2.Emit(Instr.Return)
        let plain : Kernel = {
            Name = "plain_cs"; Stage = Stage.Compute (1, 1, 1)
            Inputs = []; Outputs = []; Uniforms = []
            Buffers = [ { Binding = 0; ElementTy = Scalar U32; Name = "out" } ]
            Textures = []; SharedBytes = 0; Body = b2.Take(); NextId = b2.NextId
        }
        let plainTgsi = emitTgsi plain |> ok
        if plainTgsi.Contains("DCL MEMORY[0], SHARED") then
            Error "plain compute shader unexpectedly emitted DCL MEMORY[0], SHARED"
        else Ok ()

// --- Bug #9: DXBC discard + sample (op 69) defers KILL (DxbcReader.fs) ------

let private testBug09DxbcDiscardBeforeSample () : Result<unit, string> =
    // ps_5_0: dcl_resource_texture2d t0; dcl_sampler s0; dcl_input_ps linear v0.xyzw; dcl_output o0.xyzw;
    //         discard_nz v0.z; sample o0.xyzw, v0.xyxx, t0.xyzw, s0; ret
    let ins = [ "TEXCOORD", 0, 0, 3, 0, 15, 15 ]
    let outs = [ "SV_Target", 0, 64, 3, 0, 15, 0 ]
    let body =
        List.concat [
            DxbcAsm.op (88 ||| (3 <<< 11)) [ 0x00100000u ||| (7u <<< 12); 0u; 0x5555u ] // dcl_resource_texture2d (float) t0
            DxbcAsm.op 90 [ 0x00100000u ||| (6u <<< 12); 0u ]                            // dcl_sampler s0
            DxbcAsm.op (98 ||| (2 <<< 11)) (DxbcAsm.dstMask 1 15 0)                      // dcl_input_ps linear v0.xyzw
            DxbcAsm.op 101 (DxbcAsm.dstMask 2 15 0)                                      // dcl_output o0.xyzw
            DxbcAsm.op (13 ||| (128 <<< 11)) (DxbcAsm.srcScalar 1 2 0)                   // discard_nz v0.z
            DxbcAsm.op 69 (                                                              // sample o0.xyzw, v0.xyxx, t0.xyzw, s0
                DxbcAsm.dstMask 2 15 0
                @ DxbcAsm.srcSwiz 1 "xyxx" 0
                @ DxbcAsm.srcSwiz 7 "xyzw" 0
                @ [ 0x00100000u ||| (6u <<< 12); 0u ])
            DxbcAsm.op 62 []                                                             // ret
        ]
    let dxbc = DxbcAsm.buildPs50 ins outs body
    let kernel = Gpu.DxbcReader.decodeBytes dxbc |> ok
    // Flatten instructions in order and check that SampleTextureWithSampler precedes Discard!
    let rec flatten (blk: Block) =
        [ for i in blk.Instrs do
            yield i
            match i with
            | Instr.If(_, t, e) -> yield! flatten t; yield! flatten e
            | Instr.Loop bd -> yield! flatten bd
            | _ -> () ]
    let flat = flatten kernel.Body
    let sampleIdx = flat |> List.tryFindIndex (function Instr.SampleTextureWithSampler _ -> true | _ -> false)
    let discardIdx = flat |> List.tryFindIndex (function Instr.Discard -> true | _ -> false)
    match sampleIdx, discardIdx with
    | Some si, Some di when si < di -> Ok ()
    | Some si, Some di -> Error (sprintf "DXBC discard (at %d) emitted BEFORE sample (at %d)" di si)
    | _ -> Error (sprintf "expected both SampleTextureWithSampler and Discard in IR (sample=%A, discard=%A)" sampleIdx discardIdx)

// --- Bug #10: VirGL bottom_edge_rule default & VirglState round-trip --------

let private testBug10VirglBottomEdgeRule () : Result<unit, string> =
    // 1) CreateRasterizer defaults bottom_edge_rule (bit 30) to 0 for positive-Y viewports.
    let cb = VirglCommandBuffer()
    cb.CreateRasterizer(1u, true, CullMode.None, false, false)
    let words = cb.ToArray()
    let s0Default = words.[2]
    if (s0Default &&& (1u <<< 30)) <> 0u then
        Error (sprintf "CreateRasterizer defaulted bottom_edge_rule=1 (s0=0x%08x)" s0Default)
    else
    // 2) Explicit bottomEdgeRule=true sets bit 30 = 1.
    let cb2 = VirglCommandBuffer()
    cb2.CreateRasterizer(2u, true, CullMode.None, false, false, bottomEdgeRule = true)
    let s0Flipped = cb2.ToArray().[2]
    if (s0Flipped &&& (1u <<< 30)) = 0u then
        Error (sprintf "CreateRasterizer(bottomEdgeRule=true) did not set bit 30 (s0=0x%08x)" s0Flipped)
    else
    // 3) VirglDevice.buildSampleSceneWords() emits bottom_edge_rule = 0 with positive scaleY.
    let sampleWords = VirglDevice.buildSampleSceneWords ()
    let cmds = decodeAndValidateStream sampleWords |> ok
    let rsCmd = cmds |> List.find (fun c -> c.Cmd = ContextCmd.CreateObject && c.ObjType = ObjectType.Rasterizer)
    let sampleS0 = sampleWords.[rsCmd.Offset + 2]
    if (sampleS0 &&& (1u <<< 30)) <> 0u then
        Error (sprintf "buildSampleSceneWords() has bottom_edge_rule=1 with positive viewport (s0=0x%08x)" sampleS0)
    else
    // 4) Round-trip: VirglCommandBuffer default CreateRasterizer + positive SetViewportState
    //    is ACCEPTED by Rbt.Gpu.Frontends.Virgl.Context (VirglState.fs:1123).
    use dev = SoftwareDevice.create () |> ok
    use ctx = new Virgl.Context(dev)
    ctx.CreateResource(1u, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 0u, 0u) |> ok
    ctx.CreateResource(2u, 0u, 64u, 16u, 48u, 1u, 1u, 1u, 0u, 0u, 0u) |> ok
    let triVerts = floatsToBytes [| -1f; -1f; 0f; 1f;  3f; -1f; 0f; 1f;  -1f; 3f; 0f; 1f |]
    ctx.TransferWrite(2u, 0u, 0u, 0u, 0u, 48u, 1u, 1u, 48u, 0u, triVerts) |> ok
    let vsTgsi = "VERT\nDCL IN[0]\nDCL OUT[0], POSITION\nMOV OUT[0], IN[0]\nEND\n"
    let fsTgsi = "FRAG\nDCL OUT[0], COLOR\nIMM[0] FLT32 { 0.0, 1.0, 0.0, 1.0 }\nMOV OUT[0], IMM[0]\nEND\n"
    let stream = VirglCommandBuffer()
    stream.CreateSurface(10u, 1u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u)
    stream.SetFramebufferState(0u, [| 10u |])
    stream.CreateBlend(11u, ColorWriteMask.All, Option.None)
    stream.BindObject(ObjectType.Blend, 11u)
    stream.CreateDsa(12u, false, false, CompareFunction.Always)
    stream.BindObject(ObjectType.Dsa, 12u)
    stream.CreateRasterizer(13u, true, CullMode.None, false, false)
    stream.BindObject(ObjectType.Rasterizer, 13u)
    stream.CreateVertexElements(14u, [| (0u, 0u, 0u, Pipe.FmtR32G32B32A32Float) |])
    stream.BindObject(ObjectType.VertexElements, 14u)
    stream.SetVertexBuffers [| (16u, 0u, 2u) |]
    stream.CreateShader(15u, Pipe.ShaderVertex, vsTgsi, 0u)
    stream.BindShader(15u, Pipe.ShaderVertex)
    stream.CreateShader(16u, Pipe.ShaderFragment, fsTgsi, 0u)
    stream.BindShader(16u, Pipe.ShaderFragment)
    stream.SetViewportState(0u, 2f, 2f, 0.5f, 2f, 2f, 0.5f)
    stream.DrawVbo(0u, 3u, Pipe.PrimTriangles, false, 1u, 0, 0u, 0u, 2u)
    match ctx.Submit(stream.ToArray()) with
    | Error e -> Error ("Virgl.fs -> VirglState.fs round-trip failed: " + e)
    | Ok () ->
        let px = ctx.Readback 1u |> ok
        if (px.[0], px.[1], px.[2], px.[3]) <> (0uy, 255uy, 0uy, 255uy) then
            Error (sprintf "round-trip pixel mismatch: got (%d,%d,%d,%d)" px.[0] px.[1] px.[2] px.[3])
        else Ok ()

// --- Bugs #11, #12, #18: Strict D3D9 cube texldb, dcl_volume, _centroid, ps_2_0 c32 ---

let private testBug11_12_18D3D9StrictRejections () : Result<unit, string> =
    let expectReject label bytes =
        match Gpu.D3D9Reader.decodeBytes bytes with
        | Error _ -> ()
        | Ok _ -> failwithf "%s: expected rejection, but decoder accepted it silently" label

    // Bug #11: cube sampler + texldb (control 2) must be rejected (never silently drop coord.w bias)
    let cubeTexldb =
        D3D9Asm.program D3D9Asm.ps30 [
            D3D9Asm.dcl 5u (D3D9Asm.dst 1u 0 "xyzw")
            D3D9Asm.dcl 0x18000000u (D3D9Asm.dst 10u 0 "xyzw") // dcl_cube s0 (0x98000000u)
            D3D9Asm.opCtrl 66 2 [ D3D9Asm.dst 8u 0 "xyzw"; D3D9Asm.src 1u 0 "xyzw"; D3D9Asm.src 10u 0 "xyzw" ]
        ]
    expectReject "Bug #11 cube texldb" cubeTexldb

    // Bug #12: dcl_volume (0xa0000000u) must be rejected (never silently downgrade to 2D)
    let volumeDecl =
        D3D9Asm.program D3D9Asm.ps30 [
            D3D9Asm.dcl 5u (D3D9Asm.dst 1u 0 "xyzw")
            D3D9Asm.dcl 0x20000000u (D3D9Asm.dst 10u 0 "xyzw") // dcl_volume s0 (0xa0000000u)
            D3D9Asm.op 66 [ D3D9Asm.dst 8u 0 "xyzw"; D3D9Asm.src 1u 0 "xyzw"; D3D9Asm.src 10u 0 "xyzw" ]
        ]
    expectReject "Bug #12 dcl_volume" volumeDecl

    // Bug #18a: destination _centroid modifier (bit 22 = modifier 4) must be rejected (never silently dropped)
    let centroidDcl =
        D3D9Asm.program D3D9Asm.ps30 [
            D3D9Asm.dcl 5u (D3D9Asm.dst 1u 0 "xyzw" ||| (4u <<< 20))
            D3D9Asm.op 1 [ D3D9Asm.dst 8u 0 "xyzw"; D3D9Asm.src 1u 0 "xyzw" ]
        ]
    expectReject "Bug #18a _centroid modifier" centroidDcl

    // Bug #18b: ps_2_0 def c32 must be rejected so it never collides with PixelFog c32/c33
    let ps20DefC32 =
        D3D9Asm.program D3D9Asm.ps20 [
            D3D9Asm.def 32 [ 1f; 0f; 0f; 1f ]
            D3D9Asm.op 1 [ D3D9Asm.dst 8u 0 "xyzw"; D3D9Asm.src 2u 32 "xyzw" ]
        ]
    expectReject "Bug #18b ps_2_0 def c32" ps20DefC32
    Ok ()

// --- Bug #13: D3D9 vs_2_0 table fog uses post-divide oPos.z / oPos.w --------

let private testBug13D3D9TableFogPostDivideZ () : Result<unit, string> =
    // vs_2_0: dcl_position v0; dcl_color0 v1; mov oPos, v0; mov oD0, v1
    let vs2Bytes =
        D3D9Asm.program D3D9Asm.vs20 [
            D3D9Asm.dcl 0u (D3D9Asm.dst 1u 0 "xyzw")
            D3D9Asm.dcl 10u (D3D9Asm.dst 1u 1 "xyzw")
            D3D9Asm.op 1 [ D3D9Asm.dst 4u 0 "xyzw"; D3D9Asm.src 1u 0 "xyzw" ]
            D3D9Asm.op 1 [ D3D9Asm.dst 5u 0 "xyzw"; D3D9Asm.src 1u 1 "xyzw" ]
        ]
    // ps_2_0: dcl v0; mov oC0, v0
    let ps2Bytes =
        D3D9Asm.program D3D9Asm.ps20 [
            D3D9Asm.dcl 0u (D3D9Asm.dst 1u 0 "xyzw")
            D3D9Asm.op 1 [ D3D9Asm.dst 8u 0 "xyzw"; D3D9Asm.src 1u 0 "xyzw" ]
        ]
    let vsKernel = Gpu.D3D9Reader.decodeFogVertex vs2Bytes |> ok
    let fsKernel = Gpu.D3D9Reader.decodeWithFog Gpu.D3D9Reader.PixelFog.Linear ps2Bytes |> ok

    // Perspective vertices with z = 2.0, w = 4.0 -> z/w = 0.5 (midway in [0,1] Z-fog!).
    // Raw pre-divide oPos.z = 2.0 would saturate [0,1] linear Z-fog to 100% fog!
    // Diffuse = (1, 0, 0, 1) [red], Fog color c32 = (0, 0, 1, 1) [blue], c33 = (start=0, end=1, 0, 0).
    // Expected at z/w = 0.5: factor = (1 - 0.5)/(1 - 0) = 0.5 -> (0.5, 0, 0.5, 1)!
    let verts = [|
        -4f; -4f; 2f; 4f;   1f; 0f; 0f; 1f;
        12f; -4f; 2f; 4f;   1f; 0f; 0f; 1f;
        -4f; 12f; 2f; 4f;   1f; 0f; 0f; 1f
    |]
    let setup (dev: IGpuDevice) =
        let cData = Array.zeroCreate<float32> (34 * 4)
        // c32 = fog color (0, 0, 1, 1)
        cData.[32 * 4 + 2] <- 1f
        cData.[32 * 4 + 3] <- 1f
        // c33 = (start=0, end=1, density=0, 0)
        cData.[33 * 4 + 0] <- 0f
        cData.[33 * 4 + 1] <- 1f
        let cBytes = floatsToBytes cData
        let cb = dev.CreateBuffer { Size = uint64 cBytes.Length; Usage = BufferUsage.Uniform ||| BufferUsage.CopyDst; Label = "c" }
        dev.WriteBuffer(cb, 0UL, cBytes)
        let bgl =
            dev.CreateBindGroupLayout {
                Entries = [| { Binding = uint32 Gpu.D3D9Reader.pixelConstantBinding; Visibility = ShaderStage.Fragment; Type = BindingType.UniformBuffer } |]
                Label = "bgl"
            }
        let bg =
            dev.CreateBindGroup {
                Layout = bgl
                Entries = [| { Binding = uint32 Gpu.D3D9Reader.pixelConstantBinding; Resource = BufferBinding(cb, 0UL, uint64 cBytes.Length) } |]
                Label = "bg"
            }
        [| bgl |], Some bg

    let out = renderSoftware TextureFormat.RGBA32Float 1u 1u vsKernel fsKernel FrontFace.CCW verts (Some setup)
    let r = BitConverter.ToSingle(out, 0)
    let g = BitConverter.ToSingle(out, 4)
    let b = BitConverter.ToSingle(out, 8)
    let a = BitConverter.ToSingle(out, 12)
    assertNear "table fog R at z=2,w=4 (z/w=0.5)" 0.5f r 1e-4f
    assertNear "table fog G at z=2,w=4 (z/w=0.5)" 0.0f g 1e-4f
    assertNear "table fog B at z=2,w=4 (z/w=0.5)" 0.5f b 1e-4f
    assertNear "table fog A at z=2,w=4 (z/w=0.5)" 1.0f a 1e-4f
    Ok ()

// --- Bug #17: VirGL non-finite IMMs, offset_units/scale/clamp, sampler bias/border, faceIn nextIn ---

let private testBug17VirglPrecisionAndState () : Result<unit, string> =
    // 17a: Non-finite F32 immediates (NaN, +Inf, -Inf) emit exact UINT32 IEEE-754 bits, NOT 0.0 / +-FLT_MAX.
    let b = Builder()
    let cNan = b.Fresh() in b.Emit(Instr.Const(cNan, Scalar F32, CF32 Single.NaN))
    let cPInf = b.Fresh() in b.Emit(Instr.Const(cPInf, Scalar F32, CF32 Single.PositiveInfinity))
    let cNInf = b.Fresh() in b.Emit(Instr.Const(cNInf, Scalar F32, CF32 Single.NegativeInfinity))
    let cOne = b.Fresh() in b.Emit(Instr.Const(cOne, Scalar F32, CF32 1.0f))
    let v = b.Fresh() in b.Emit(Instr.Compose(v, Vec(F32, 4), [ cNan; cPInf; cNInf; cOne ]))
    b.Emit(Instr.StoreOutput(0, v))
    b.Emit(Instr.Return)
    let kImm : Kernel = {
        Name = "imm_fs"; Stage = Stage.Fragment; Inputs = []
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "o" } ]
        Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = b.Take(); NextId = b.NextId
    }
    let tgsiImm = emitTgsi kImm |> ok
    let nanBits = string (f32Bits Single.NaN)
    let pinfBits = string (f32Bits Single.PositiveInfinity)
    let ninfBits = string (f32Bits Single.NegativeInfinity)
    if not (tgsiImm.Contains("UINT32 { " + nanBits)) then
        Error (sprintf "NaN immediate was clamped instead of emitting UINT32 bits:\n%s" tgsiImm)
    elif not (tgsiImm.Contains("UINT32 { " + pinfBits)) then
        Error (sprintf "+Inf immediate was clamped instead of emitting UINT32 bits:\n%s" tgsiImm)
    elif not (tgsiImm.Contains("UINT32 { " + ninfBits)) then
        Error (sprintf "-Inf immediate was clamped instead of emitting UINT32 bits:\n%s" tgsiImm)
    else
    // Evaluate emitted TGSI to confirm exact non-finite round-trip!
    let immOuts = evalTgsi tgsiImm Map.empty
    if not (Single.IsNaN immOuts.[0].[0]) || not (Single.IsPositiveInfinity immOuts.[0].[1]) || not (Single.IsNegativeInfinity immOuts.[0].[2]) then
        Error (sprintf "evaluated non-finite TGSI outputs mismatch: %A" immOuts.[0])
    else

    // 17b: CreateRasterizer encodes offset_tri (bit 20) and offset_units / offset_scale / offset_clamp.
    let cbRs = VirglCommandBuffer()
    cbRs.CreateRasterizer(1u, true, CullMode.Back, true, true, offsetUnits = 2.0f, offsetScale = 1.5f, offsetClamp = 0.25f)
    let rw = cbRs.ToArray()
    if (rw.[2] &&& (1u <<< 20)) = 0u then Error "CreateRasterizer missing VIRGL_OBJ_RS_S0_OFFSET_TRI (bit 20)"
    elif rw.[7] <> f32Bits 2.0f || rw.[8] <> f32Bits 1.5f || rw.[9] <> f32Bits 0.25f then
        Error (sprintf "CreateRasterizer offset words mismatch: %08x %08x %08x" rw.[7] rw.[8] rw.[9])
    else

    // 17c: CreateSamplerState encodes ClampToBorder/MirrorClampToEdge, lod_bias, min/max_lod, border_color.
    let cbSmp = VirglCommandBuffer()
    cbSmp.CreateSamplerState(
        2u, Pipe.WrapClampToBorder, Pipe.WrapMirrorClampToEdge, Pipe.WrapClampToEdge,
        Pipe.FilterLinear, Pipe.FilterLinear, Pipe.MipFilterLinear, 4u, Option.None,
        lodBias = -0.5f, minLod = 1.0f, maxLod = 8.0f, borderColor = { R = 1f; G = 0.5f; B = 0.25f; A = 1f })
    let sw = cbSmp.ToArray()
    let wrapS = sw.[2] &&& 7u
    let wrapT = (sw.[2] >>> 3) &&& 7u
    if wrapS <> Pipe.WrapClampToBorder || wrapT <> Pipe.WrapMirrorClampToEdge then
        Error (sprintf "CreateSamplerState wrap modes mismatch: wrapS=%u wrapT=%u" wrapS wrapT)
    elif sw.[3] <> f32Bits (-0.5f) || sw.[4] <> f32Bits 1.0f || sw.[5] <> f32Bits 8.0f then
        Error (sprintf "CreateSamplerState LOD words mismatch: %08x %08x %08x" sw.[3] sw.[4] sw.[5])
    elif sw.[6] <> f32Bits 1f || sw.[7] <> f32Bits 0.5f || sw.[8] <> f32Bits 0.25f || sw.[9] <> f32Bits 1f then
        Error (sprintf "CreateSamplerState border_color mismatch: %08x %08x %08x %08x" sw.[6] sw.[7] sw.[8] sw.[9])
    else

    // 17d: Fragment shader using generic input + FragCoord + FrontFacing gets distinct IN[0], IN[1], IN[2] slots.
    let bf = Builder()
    let inp0 = bf.Fresh() in bf.Emit(Instr.LoadInput(inp0, Vec(F32, 4), 0))
    let fc = bf.Fresh() in bf.Emit(Instr.LoadBuiltin(fc, Vec(F32, 4), Builtin.FragCoord))
    let ff = bf.Fresh() in bf.Emit(Instr.LoadBuiltin(ff, Scalar Bool, Builtin.FrontFacing))
    let sel = bf.Fresh() in bf.Emit(Instr.Select(sel, Vec(F32, 4), ff, inp0, fc))
    bf.Emit(Instr.StoreOutput(0, sel))
    bf.Emit(Instr.Return)
    let kFace : Kernel = {
        Name = "face_fs"; Stage = Stage.Fragment
        Inputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "v0" } ]
        Outputs = [ { Index = 0; Ty = Vec(F32, 4); Name = "o0" } ]
        Uniforms = []; Buffers = []; Textures = []; SharedBytes = 0; Body = bf.Take(); NextId = bf.NextId
    }
    let tgsiFace = emitTgsi kFace |> ok
    if not (tgsiFace.Contains("DCL IN[0], GENERIC[0], PERSPECTIVE")) ||
       not (tgsiFace.Contains("DCL IN[1], POSITION")) ||
       not (tgsiFace.Contains("DCL IN[2], FACE, CONSTANT")) then
        Error (sprintf "unexpected IN declarations for FragCoord+FrontFacing:\n%s" tgsiFace)
    else Ok ()

// --- Bug #19: VirglState Swizzle.specialize remaps sampled channels ---------

let private testBug19VirglSwizzleSpecialize () : Result<unit, string> =
    use dev = SoftwareDevice.create () |> ok
    use ctx = new Virgl.Context(dev)
    // Resource 1: 2x2 RGBA8 target; Resource 2: 2x2 RGBA8 sampled texture; Resource 3: VBO
    ctx.CreateResource(1u, 2u, 67u, 2u, 2u, 2u, 1u, 1u, 0u, 0u, 0u) |> ok
    ctx.CreateResource(2u, 2u, 67u, 8u, 2u, 2u, 1u, 1u, 0u, 0u, 0u) |> ok
    ctx.CreateResource(3u, 0u, 64u, 16u, 96u, 1u, 1u, 1u, 0u, 0u, 0u) |> ok
    // Upload texel (R=40, G=80, B=160, A=200) to all 4 texels of Resource 2
    let texPixels = Array.concat (List.replicate 4 [| 40uy; 80uy; 160uy; 200uy |])
    ctx.TransferWrite(2u, 0u, 0u, 0u, 0u, 2u, 2u, 1u, 8u, 0u, texPixels) |> ok
    let verts = floatsToBytes [|
        -1f; -1f; 0f; 1f;  0.5f; 0.5f; 0f; 1f;
         3f; -1f; 0f; 1f;  0.5f; 0.5f; 0f; 1f;
        -1f;  3f; 0f; 1f;  0.5f; 0.5f; 0f; 1f
    |]
    ctx.TransferWrite(3u, 0u, 0u, 0u, 0u, 96u, 1u, 1u, 96u, 0u, verts) |> ok
    let vsTgsi = "VERT\nDCL IN[0]\nDCL IN[1]\nDCL OUT[0], POSITION\nDCL OUT[1], GENERIC[0]\nMOV OUT[0], IN[0]\nMOV OUT[1], IN[1]\nEND\n"
    let fsTgsi = "FRAG\nDCL IN[0], GENERIC[0], PERSPECTIVE\nDCL OUT[0], COLOR\nDCL SAMP[0]\nDCL SVIEW[0], 2D, FLOAT\nTEX OUT[0], IN[0], SAMP[0], 2D\nEND\n"
    // Swizzle: R<-B (2), G<-R (0), B<-0 (4), A<-1 (5) => packed = 2 | (0<<3) | (4<<6) | (5<<9)
    let swizzlePacked = 2u ||| (0u <<< 3) ||| (4u <<< 6) ||| (5u <<< 9)
    let cb = VirglCommandBuffer()
    cb.CreateSurface(10u, 1u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u)
    cb.SetFramebufferState(0u, [| 10u |])
    cb.CreateBlend(11u, ColorWriteMask.All, Option.None)
    cb.BindObject(ObjectType.Blend, 11u)
    cb.CreateDsa(12u, false, false, CompareFunction.Always)
    cb.BindObject(ObjectType.Dsa, 12u)
    cb.CreateRasterizer(13u, true, CullMode.None, false, false)
    cb.BindObject(ObjectType.Rasterizer, 13u)
    cb.CreateVertexElements(14u, [| (0u, 0u, 0u, Pipe.FmtR32G32B32A32Float); (16u, 0u, 0u, Pipe.FmtR32G32B32A32Float) |])
    cb.BindObject(ObjectType.VertexElements, 14u)
    cb.SetVertexBuffers [| (32u, 0u, 3u) |]
    cb.CreateShader(15u, Pipe.ShaderVertex, vsTgsi, 0u)
    cb.BindShader(15u, Pipe.ShaderVertex)
    cb.CreateShader(16u, Pipe.ShaderFragment, fsTgsi, 0u)
    cb.BindShader(16u, Pipe.ShaderFragment)
    cb.CreateSamplerView(17u, 2u, Pipe.FmtR8G8B8A8Unorm, Pipe.Texture2D, 0u, 0u, 0u, 0u, swizzlePacked)
    cb.SetSamplerViews(Pipe.ShaderFragment, 0u, [| 17u |])
    cb.CreateSamplerState(18u, Pipe.WrapClampToEdge, Pipe.WrapClampToEdge, Pipe.WrapClampToEdge, Pipe.FilterNearest, Pipe.FilterNearest, Pipe.MipFilterNone, 1u, Option.None)
    cb.BindSamplerStates(Pipe.ShaderFragment, 0u, [| 18u |])
    cb.SetViewportState(0u, 1f, 1f, 0.5f, 1f, 1f, 0.5f)
    cb.DrawVbo(0u, 3u, Pipe.PrimTriangles, false, 1u, 0, 0u, 0u, 2u)
    ctx.Submit(cb.ToArray()) |> ok
    let px = ctx.Readback 1u |> ok
    // Expected: (B=160, R=40, 0, 255)
    let got = px.[0], px.[1], px.[2], px.[3]
    if got <> (160uy, 40uy, 0uy, 255uy) then
        Error (sprintf "VirGL Swizzle.specialize pixel mismatch: expected (160,40,0,255), got %A" got)
    else Ok ()

// --- Bug #20: Operation.BlitResolve emits real VIRGL_CCMD_BLIT & copies pixels ---

let private testBug20VirglBlitResolve () : Result<unit, string> =
    let makeBlitStream (dstId: uint32) (srcId: uint32) (w: uint32) (h: uint32) =
        let cb = VirglCommandBuffer()
        cb.CreateSurface(10u, srcId, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u)
        cb.SetFramebufferState(0u, [| 10u |])
        cb.Clear(Pipe.ClearColor0, 64f / 255f, 128f / 255f, 191f / 255f, 1.0f, 1.0, 0u)
        cb.Blit(0xFu, Pipe.FilterNearest, false, 0u, 0u, w, h,
                dstId, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, w, h, 1u,
                srcId, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, w, h, 1u)
        cb.ToArray()

    // (a) VirglDevice backend: verify real VIRGL_CCMD_BLIT (cmd 16, payload 21) packet is emitted!
    let recorder = PacketRecorder()
    use vdev = new VirglDevice(recorder) :> IGpuDevice
    use vctx = new Virgl.Context(vdev)
    vctx.CreateResource(1u, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 0u, 0u) |> ok
    vctx.CreateResource(2u, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 0u, 0u) |> ok
    vctx.Submit(makeBlitStream 2u 1u 4u 4u) |> ok
    let hasBlitPacket = recorder.Decoded |> Seq.exists (fun d -> d.Cmd = ContextCmd.Blit && d.PayloadLen = 21)
    if not hasBlitPacket then
        Error "Operation.BlitResolve did not emit VIRGL_CCMD_BLIT packet on VirglDevice"
    else

    // (b) SoftwareDevice backend: verify real pixel resolution from src -> dst!
    use sdev = SoftwareDevice.create () |> ok
    use sctx = new Virgl.Context(sdev)
    sctx.CreateResource(1u, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 0u, 0u) |> ok
    sctx.CreateResource(2u, 2u, 67u, 2u, 4u, 4u, 1u, 1u, 0u, 0u, 0u) |> ok
    sctx.Submit(makeBlitStream 2u 1u 4u 4u) |> ok
    let resolved = sctx.Readback 2u |> ok
    let mutable mismatch : string option = Option.None
    for i in 0 .. 15 do
        let r, g, b, a = resolved.[4 * i], resolved.[4 * i + 1], resolved.[4 * i + 2], resolved.[4 * i + 3]
        if (r, g, b, a) <> (64uy, 128uy, 191uy, 255uy) && mismatch.IsNone then
            mismatch <- Some (sprintf "BlitResolve pixel %d mismatch: expected (64,128,191,255), got (%d,%d,%d,%d)" i r g b a)
    match mismatch with
    | Some err -> Error err
    | Option.None ->
        // (c) General Operation.Blit supports self-blit and scissored blit; invalid boxes/masks/scissors are rejected.
        let expectOk label (build: VirglCommandBuffer -> unit) =
            let cb = VirglCommandBuffer()
            build cb
            match sctx.Submit(cb.ToArray()) with
            | Ok () -> ()
            | Error e -> failwithf "BlitResolve %s: expected Ok, got Error: %s" label e
        let expectBad label (build: VirglCommandBuffer -> unit) =
            let cb = VirglCommandBuffer()
            build cb
            match sctx.Submit(cb.ToArray()) with
            | Error _ -> ()
            | Ok () -> failwithf "BlitResolve %s: expected rejection" label
        expectOk "self-blit" (fun cb ->
            cb.Blit(0xFu, Pipe.FilterNearest, false, 0u, 0u, 4u, 4u,
                    1u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u,
                    1u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u))
        expectOk "scissored" (fun cb ->
            cb.Blit(0xFu, Pipe.FilterNearest, true, 0u, 0u, 2u, 2u,
                    2u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u,
                    1u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u))
        expectBad "inverted-scissor" (fun cb ->
            cb.Blit(0xFu, Pipe.FilterNearest, true, 3u, 0u, 1u, 2u,
                    2u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u,
                    1u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u))
        expectBad "out-of-bounds" (fun cb ->
            cb.Blit(0xFu, Pipe.FilterNearest, false, 0u, 0u, 8u, 8u,
                    2u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 8u, 8u, 1u,
                    1u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 8u, 8u, 1u))
        expectBad "empty-mask" (fun cb ->
            cb.Blit(0u, Pipe.FilterNearest, false, 0u, 0u, 4u, 4u,
                    2u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u,
                    1u, 0u, Pipe.FmtR8G8B8A8Unorm, 0u, 0u, 0u, 4u, 4u, 1u))
        Ok ()

let tests : (string * (unit -> Result<unit, string>)) list = [
    "semantic_bug01_d3d9_vface_winding",             testBug01D3D9VFaceWinding
    "semantic_bug01_dxbc_isfrontface_winding",       testBug01DxbcIsFrontFaceWinding
    "semantic_bug02_virgl_tgsi_atan2_all_quadrants", testBug02VirglAtan2
    "semantic_bug02_virgl_tgsi_asin_acos_atan",      testBug02VirglAsinAcosAtan
    "semantic_bug04_d3d9_pow_zero_zero_and_nrm_zero", testBug04D3D9PowAndNrmZero
    "semantic_bug08_virgl_tgsi_dcl_memory_shared",   testBug08VirglDclMemoryShared
    "semantic_bug09_dxbc_discard_before_sample",     testBug09DxbcDiscardBeforeSample
    "semantic_bug10_virgl_bottom_edge_rule",         testBug10VirglBottomEdgeRule
    "semantic_bug11_12_18_d3d9_strict_rejections",   testBug11_12_18D3D9StrictRejections
    "semantic_bug13_d3d9_table_fog_post_divide_z",   testBug13D3D9TableFogPostDivideZ
    "semantic_bug17_virgl_precision_and_state",      testBug17VirglPrecisionAndState
    "semantic_bug19_virgl_swizzle_specialize",       testBug19VirglSwizzleSpecialize
    "semantic_bug20_virgl_blit_resolve",             testBug20VirglBlitResolve
]
