module Gpu.SpirV

// General-purpose Vulkan 1.0 SPIR-V backend for Gpu.Ir.
//
// Lowers Compute, Vertex, and Fragment kernels directly into valid SPIR-V 1.0
// modules (core Vulkan 1.0, no extensions required except ImageQuery when
// TextureSize is used). Uses GLSL.std.450 for transcendental/vector math.
//
// Resource conventions:
//   Buffers  -> StorageClass Uniform, BufferBlock { elem[] }, set 0, binding b
//   Uniforms -> StorageClass Uniform, Block { vec4<u32>[256] }, set u.Set, binding u.Binding
//   Textures -> StorageClass UniformConstant, OpTypeSampledImage(Dim2D, F32), set 0, binding t.Binding
//               (separate-sampler use: OpTypeImage(Dim2D | DimCube, F32) + OpTypeSampler)
//   Shared   -> StorageClass Workgroup, u32[SharedBytes / 4]
//   Inputs   -> StorageClass Input, Location decl.Index (Flat for int/uint in Fragment)
//   Outputs  -> StorageClass Output, Location decl.Index
//   Position -> gl_PerVertex Block struct { vec4<f32> Position } (BuiltIn Position)

open System
open System.Collections.Generic
open Gpu.Ir

// --- SPIR-V opcodes ---------------------------------------------------------

let private OpExtInstImport           = 11u
let private OpExtInst                 = 12u
let private OpMemoryModel             = 14u
let private OpEntryPoint              = 15u
let private OpExecutionMode           = 16u
let private OpCapability              = 17u
let private OpTypeVoid                = 19u
let private OpTypeBool                = 20u
let private OpTypeInt                 = 21u
let private OpTypeFloat               = 22u
let private OpTypeVector              = 23u
let private OpTypeMatrix              = 24u
let private OpTypeImage               = 25u
let private OpTypeSampler             = 26u
let private OpTypeSampledImage        = 27u
let private OpTypeArray               = 28u
let private OpTypeRuntimeArray        = 29u
let private OpTypeStruct              = 30u
let private OpTypePointer             = 32u
let private OpTypeFunction            = 33u
let private OpConstantTrue            = 41u
let private OpConstantFalse           = 42u
let private OpConstant                = 43u
let private OpConstantComposite       = 44u
let private OpFunction                = 54u
let private OpFunctionEnd             = 56u
let private OpVariable                = 59u
let private OpLoad                    = 61u
let private OpStore                   = 62u
let private OpAccessChain             = 65u
let private OpDecorate                = 71u
let private OpMemberDecorate          = 72u
let private OpCompositeConstruct      = 80u
let private OpCompositeExtract        = 81u
let private OpCompositeInsert         = 82u
let private OpSampledImage            = 86u
let private OpImageSampleImplicitLod  = 87u
let private OpImageSampleExplicitLod  = 88u
let private OpImageFetch              = 95u
let private OpImage                   = 100u
let private OpImageQuerySizeLod       = 103u
let private OpConvertFToU             = 109u
let private OpConvertFToS             = 110u
let private OpConvertSToF             = 111u
let private OpConvertUToF             = 112u
let private OpBitcast                 = 124u
let private OpSNegate                 = 126u
let private OpFNegate                 = 127u
let private OpIAdd                    = 128u
let private OpFAdd                    = 129u
let private OpISub                    = 130u
let private OpFSub                    = 131u
let private OpIMul                    = 132u
let private OpFMul                    = 133u
let private OpUDiv                    = 134u
let private OpSDiv                    = 135u
let private OpFDiv                    = 136u
let private OpUMod                    = 137u
let private OpSRem                    = 138u
let private OpFRem                    = 140u
let private OpVectorTimesScalar       = 142u
let private OpMatrixTimesVector       = 145u
let private OpDot                     = 148u
let private OpLogicalEqual            = 164u
let private OpLogicalNotEqual         = 165u
let private OpLogicalOr               = 166u
let private OpLogicalAnd              = 167u
let private OpLogicalNot              = 168u
let private OpSelect                  = 169u
let private OpIEqual                  = 170u
let private OpINotEqual               = 171u
let private OpUGreaterThan            = 172u
let private OpSGreaterThan            = 173u
let private OpUGreaterThanEqual       = 174u
let private OpSGreaterThanEqual       = 175u
let private OpULessThan               = 176u
let private OpSLessThan               = 177u
let private OpULessThanEqual          = 178u
let private OpSLessThanEqual          = 179u
let private OpFOrdEqual               = 180u
let private OpFOrdNotEqual            = 182u
let private OpFUnordNotEqual          = 183u
let private OpFOrdLessThan            = 184u
let private OpFOrdGreaterThan         = 186u
let private OpFOrdLessThanEqual       = 188u
let private OpFOrdGreaterThanEqual    = 190u
let private OpShiftRightLogical       = 194u
let private OpShiftRightArithmetic    = 195u
let private OpShiftLeftLogical        = 196u
let private OpBitwiseOr               = 197u
let private OpBitwiseXor              = 198u
let private OpBitwiseAnd              = 199u
let private OpNot                     = 200u
let private OpDPdx                    = 207u
let private OpDPdy                    = 208u
let private OpControlBarrier          = 224u
let private OpAtomicExchange          = 229u
let private OpAtomicIAdd              = 234u
let private OpAtomicSMin              = 236u
let private OpAtomicUMin              = 237u
let private OpAtomicSMax              = 238u
let private OpAtomicUMax              = 239u
let private OpAtomicAnd               = 240u
let private OpAtomicOr                = 241u
let private OpAtomicXor               = 242u
let private OpLoopMerge               = 246u
let private OpSelectionMerge          = 247u
let private OpLabel                   = 248u
let private OpBranch                  = 249u
let private OpBranchConditional       = 250u
let private OpKill                    = 252u
let private OpReturn                  = 253u

// --- SPIR-V enums -----------------------------------------------------------

let private CapShader                 = 1u
let private CapImageQuery             = 50u

let private MemLogical                = 0u
let private MemGLSL450                = 1u

let private ExecVertex                = 0u
let private ExecFragment              = 4u
let private ExecGLCompute             = 5u

let private ExecModeOriginUpperLeft   = 7u
let private ExecModeLocalSize         = 17u

let private SCUniformConstant         = 0u
let private SCInput                   = 1u
let private SCUniform                 = 2u
let private SCOutput                  = 3u
let private SCWorkgroup               = 4u
let private SCFunction                = 7u

let private BuiltInPosition           = 0u
let private BuiltInFragCoord          = 15u
let private BuiltInFrontFacing        = 17u
let private BuiltInNumWorkgroups      = 24u
let private BuiltInWorkgroupId        = 26u
let private BuiltInLocalInvocationId  = 27u
let private BuiltInGlobalInvocationId = 28u
let private BuiltInVertexIndex        = 42u
let private BuiltInInstanceIndex      = 43u
let private BuiltInFragDepth          = 22u

let private DecBlock                  = 2u
let private DecBufferBlock            = 3u
let private DecArrayStride            = 6u
let private DecBuiltIn                = 11u
let private DecFlat                   = 14u
let private DecLocation               = 30u
let private DecBinding                = 33u
let private DecDescriptorSet          = 34u
let private DecOffset                 = 35u

let private Dim2D                     = 1u
let private DimCube                   = 3u
let private ImgFmtUnknown             = 0u
let private ImgOperandLod             = 2u

let private ScopeDevice               = 1u
let private ScopeWorkgroup            = 2u
let private MemSemRelaxed             = 0u
let private MemSemAcqRelWorkgroup     = 0x108u // AcquireRelease (0x8) | WorkgroupMemory (0x100)

// GLSL.std.450 extended instruction IDs
let private GLSL_Round                = 1u
let private GLSL_Trunc                = 3u
let private GLSL_FAbs                 = 4u
let private GLSL_SAbs                 = 5u
let private GLSL_FSign                = 6u
let private GLSL_SSign                = 7u
let private GLSL_Floor                = 8u
let private GLSL_Ceil                 = 9u
let private GLSL_Fract                = 10u
let private GLSL_Sin                  = 13u
let private GLSL_Cos                  = 14u
let private GLSL_Tan                  = 15u
let private GLSL_Asin                 = 16u
let private GLSL_Acos                 = 17u
let private GLSL_Atan                 = 18u
let private GLSL_Atan2                = 25u
let private GLSL_Pow                  = 26u
let private GLSL_Exp2                 = 29u
let private GLSL_Log2                 = 30u
let private GLSL_Sqrt                 = 31u
let private GLSL_InverseSqrt          = 32u
let private GLSL_FMin                 = 37u
let private GLSL_UMin                 = 38u
let private GLSL_SMin                 = 39u
let private GLSL_FMax                 = 40u
let private GLSL_UMax                 = 41u
let private GLSL_SMax                 = 42u
let private GLSL_Step                 = 48u
let private GLSL_Length               = 66u
let private GLSL_Distance             = 67u
let private GLSL_Cross                = 68u
let private GLSL_Normalize            = 69u
let private GLSL_Reflect              = 71u

let private UboVec4Count              = 256u // 4 KiB per uniform buffer

// --- helpers ----------------------------------------------------------------

let private encodeString (s: string) : uint32[] =
    let bs = Gpu.RbtCompat.utf8Bytes (s + "\x00")
    let padded = Array.zeroCreate<byte> (((bs.Length + 3) / 4) * 4)
    Array.blit bs 0 padded 0 bs.Length
    Array.init (padded.Length / 4) (fun i -> Gpu.RbtCompat.readU32LE padded (i * 4))

let private tyByteSize = function
    | Scalar _ -> 4
    | Vec (_, n) -> n * 4
    | Ptr _ -> 4

let private isPow2 (n: int) = n > 0 && (n &&& (n - 1)) = 0

let private log2Int (n: int) =
    let mutable v = n
    let mutable s = 0
    while v > 1 do
        v <- v >>> 1
        s <- s + 1
    s

// --- SPIR-V module builder --------------------------------------------------

type private SpvBuilder() =
    let mutable nextId = 1u
    let capabilities = List<uint32>()
    let extImports   = List<uint32>()
    let memoryModel  = List<uint32>()
    let entryPoint   = List<uint32>()
    let execModes    = List<uint32>()
    let annotations  = List<uint32>()
    let typesConsts  = List<uint32>()
    let funcDecls    = List<uint32>()
    let funcVars     = List<uint32>()
    let funcBody     = List<uint32>()

    let typePool = Dictionary<string, uint32>()
    let constPool = Dictionary<string, uint32>()
    let capSet = HashSet<uint32>()

    let write (dst: List<uint32>) (op: uint32) (words: uint32[]) =
        dst.Add((uint32 (1 + words.Length) <<< 16) ||| op)
        dst.AddRange(words)

    member _.Fresh() =
        let id = nextId
        nextId <- nextId + 1u
        id

    member _.Capability(c: uint32) =
        if capSet.Add c then write capabilities OpCapability [| c |]

    member this.ExtInstImport(name: string) =
        let id = this.Fresh()
        let ws = Array.append [| id |] (encodeString name)
        write extImports OpExtInstImport ws
        id

    member _.MemoryModel(addr: uint32, model: uint32) =
        write memoryModel OpMemoryModel [| addr; model |]

    member _.EntryPoint(model: uint32, fnId: uint32, name: string, iface: uint32[]) =
        let words = List<uint32>()
        words.Add model
        words.Add fnId
        words.AddRange(encodeString name)
        words.AddRange(iface)
        write entryPoint OpEntryPoint (words.ToArray())

    member _.ExecutionMode(fnId: uint32, mode: uint32, extra: uint32[]) =
        let words = Array.append [| fnId; mode |] extra
        write execModes OpExecutionMode words

    member _.Decorate(target: uint32, dec: uint32, extra: uint32[]) =
        write annotations OpDecorate (Array.append [| target; dec |] extra)

    member _.MemberDecorate(structTy: uint32, memberIdx: uint32, dec: uint32, extra: uint32[]) =
        write annotations OpMemberDecorate (Array.append [| structTy; memberIdx; dec |] extra)

    // -- types (pooled) --

    member this.TypeVoid() =
        match typePool.TryGetValue "void" with
        | true, id -> id
        | _ -> let id = this.Fresh() in write typesConsts OpTypeVoid [| id |]; typePool.["void"] <- id; id

    member this.TypeBool() =
        match typePool.TryGetValue "bool" with
        | true, id -> id
        | _ -> let id = this.Fresh() in write typesConsts OpTypeBool [| id |]; typePool.["bool"] <- id; id

    member this.TypeInt(width: int, signed: bool) =
        let key = sprintf "i%d_%b" width signed
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeInt [| id; uint32 width; (if signed then 1u else 0u) |]
            typePool.[key] <- id; id

    member this.TypeFloat(width: int) =
        let key = sprintf "f%d" width
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeFloat [| id; uint32 width |]
            typePool.[key] <- id; id

    member this.TypeVector(elem: uint32, n: int) =
        let key = sprintf "v%d_%d" elem n
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeVector [| id; elem; uint32 n |]
            typePool.[key] <- id; id

    member this.TypeMatrix(columnTy: uint32, columns: int) =
        let key = sprintf "m%d_%d" columnTy columns
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeMatrix [| id; columnTy; uint32 columns |]
            typePool.[key] <- id; id

    member this.TypeImage(sampledTy: uint32, dim: uint32, ?arrayed: uint32) =
        let arr = defaultArg arrayed 0u
        let key = sprintf "img_%d_%d_%d" sampledTy dim arr
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeImage [| id; sampledTy; dim; 0u; arr; 0u; 1u; ImgFmtUnknown |]
            typePool.[key] <- id; id

    member this.TypeSampler() =
        match typePool.TryGetValue "sampler" with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeSampler [| id |]
            typePool.["sampler"] <- id; id

    member this.TypeSampledImage(imgTy: uint32) =
        let key = sprintf "simg_%d" imgTy
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeSampledImage [| id; imgTy |]
            typePool.[key] <- id; id

    member this.TypeArray(elem: uint32, lenConstId: uint32) =
        let key = sprintf "arr_%d_%d" elem lenConstId
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeArray [| id; elem; lenConstId |]
            typePool.[key] <- id; id

    member this.TypeRuntimeArray(elem: uint32, stride: int) =
        let key = sprintf "rarr_%d_%d" elem stride
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeRuntimeArray [| id; elem |]
            this.Decorate(id, DecArrayStride, [| uint32 stride |])
            typePool.[key] <- id; id

    member this.TypeStructFresh(members: uint32[]) =
        let id = this.Fresh()
        write typesConsts OpTypeStruct (Array.append [| id |] members)
        id

    member this.TypePointer(sc: uint32, pointee: uint32) =
        let key = sprintf "ptr_%d_%d" sc pointee
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypePointer [| id; sc; pointee |]
            typePool.[key] <- id; id

    member this.TypeFunction(retTy: uint32) =
        let key = sprintf "fn_%d" retTy
        match typePool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpTypeFunction [| id; retTy |]
            typePool.[key] <- id; id

    // -- constants (pooled) --

    member this.ConstBool(b: bool) =
        let key = if b then "b_true" else "b_false"
        match constPool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            let t = this.TypeBool()
            write typesConsts (if b then OpConstantTrue else OpConstantFalse) [| t; id |]
            constPool.[key] <- id; id

    member this.Const32(tyId: uint32, bits: uint32) =
        let key = sprintf "c32_%d_%d" tyId bits
        match constPool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpConstant [| tyId; id; bits |]
            constPool.[key] <- id; id

    member this.ConstF32(f: float32) =
        this.Const32(this.TypeFloat(32), Gpu.RbtCompat.singleToUInt32Bits f)

    member this.ConstI32(i: int32) =
        this.Const32(this.TypeInt(32, true), uint32 i)

    member this.ConstU32(u: uint32) =
        this.Const32(this.TypeInt(32, false), u)

    member this.ConstComposite(tyId: uint32, members: uint32[]) =
        let key = sprintf "comp_%d_%s" tyId (members |> Array.map string |> String.concat "_")
        match constPool.TryGetValue key with
        | true, id -> id
        | _ ->
            let id = this.Fresh()
            write typesConsts OpConstantComposite (Array.append [| tyId; id |] members)
            constPool.[key] <- id; id

    member this.GlobalVar(ptrTy: uint32, sc: uint32) =
        let id = this.Fresh()
        write typesConsts OpVariable [| ptrTy; id; sc |]
        id

    // -- function emission --

    member this.BeginFunction(retTy: uint32, fnTy: uint32) =
        let fnId = this.Fresh()
        let entryLbl = this.Fresh()
        write funcDecls OpFunction [| retTy; fnId; 0u; fnTy |]
        write funcDecls OpLabel [| entryLbl |]
        fnId

    member this.FuncVar(ptrTy: uint32) =
        let id = this.Fresh()
        write funcVars OpVariable [| ptrTy; id; SCFunction |]
        id

    member this.Emit(op: uint32, words: uint32[]) =
        write funcBody op words

    member this.EmitRes(op: uint32, resTy: uint32, operands: uint32[]) =
        let id = this.Fresh()
        write funcBody op (Array.append [| resTy; id |] operands)
        id

    member this.Label(lblId: uint32) =
        write funcBody OpLabel [| lblId |]

    member this.EndFunction() =
        write funcBody OpReturn [||]
        write funcBody OpFunctionEnd [||]

    member this.EndFunctionNoReturn() =
        write funcBody OpFunctionEnd [||]

    member _.Build() : uint32[] =
        let buf = List<uint32>()
        buf.Add(0x07230203u)    // magic
        buf.Add(0x00010000u)    // SPIR-V 1.0
        buf.Add(0x00000017u)    // generator
        buf.Add(nextId)         // bound
        buf.Add(0u)             // schema
        buf.AddRange(capabilities)
        buf.AddRange(extImports)
        buf.AddRange(memoryModel)
        buf.AddRange(entryPoint)
        buf.AddRange(execModes)
        buf.AddRange(annotations)
        buf.AddRange(typesConsts)
        buf.AddRange(funcDecls)
        buf.AddRange(funcVars)
        buf.AddRange(funcBody)
        buf.ToArray()

// --- emitter ----------------------------------------------------------------

let private collectLocals (root: Block) : (ValueId * Ty) list =
    let acc = List<ValueId * Ty>()
    let rec walk (blk: Block) =
        for i in blk.Instrs do
            match i with
            | Instr.AllocLocal(v, t) -> acc.Add(v, t)
            | Instr.If(_, t, e) -> walk t; walk e
            | Instr.Loop body -> walk body
            | _ -> ()
    walk root
    List.ofSeq acc

let private scanUses (root: Block) =
    let usedBuiltins = HashSet<Builtin>()
    let sepTexBindings = HashSet<int>()
    let cubeTexBindings = HashSet<int>()
    let arrayTexBindings = HashSet<int>()
    let sepSampBindings = HashSet<int>() // shared: one sampler may serve both dimensions
    let valTypes = Dictionary<ValueId, Ty>()
    let mutable usesTexSize = false
    let mutable usesPositionStore = false
    let mutable usesFragDepthStore = false
    let isVec3 vid = match valTypes.TryGetValue vid with true, Vec(_, 3) -> true | _ -> false
    let rec walk (blk: Block) =
        for i in blk.Instrs do
            match i with
            | Instr.Const(v, t, _) | Instr.Bin(v, t, _, _, _) | Instr.Un(v, t, _, _)
            | Instr.Extract(v, t, _, _) | Instr.Insert(v, t, _, _, _) | Instr.Compose(v, t, _)
            | Instr.Select(v, t, _, _, _) | Instr.AllocLocal(v, t) | Instr.LoadLocal(v, t, _)
            | Instr.LoadInput(v, t, _) | Instr.LoadUniform(v, t, _, _) | Instr.LoadUniformOffset(v, t, _, _, _)
            | Instr.LoadBuffer(v, t, _, _) | Instr.LoadShared(v, t, _) | Instr.AtomicBuffer(v, t, _, _, _, _)
            | Instr.AtomicShared(v, t, _, _, _) | Instr.Dfdx(v, t, _) | Instr.Dfdy(v, t, _)
            | Instr.MatrixTimesVector(v, t, _, _) ->
                valTypes.[v] <- t
            | Instr.LoadBuiltin(v, t, btn) ->
                valTypes.[v] <- t
                usedBuiltins.Add btn |> ignore
            | Instr.StoreBuiltin(Builtin.Position, _) -> usesPositionStore <- true
            | Instr.StoreBuiltin(Builtin.FragDepth, _) -> usesFragDepthStore <- true
            | Instr.TextureSize(v, t, tb, _) ->
                valTypes.[v] <- t
                usesTexSize <- true
                match t with Vec(_, 3) -> arrayTexBindings.Add tb |> ignore | _ -> ()
            | Instr.SampleTexture(v, t, tb, uv) | Instr.SampleTextureLod(v, t, tb, uv, _) ->
                valTypes.[v] <- t
                if isVec3 uv then arrayTexBindings.Add tb |> ignore
            | Instr.TexelFetch(v, t, tb, c, _) ->
                valTypes.[v] <- t
                if isVec3 c then arrayTexBindings.Add tb |> ignore
            | Instr.SampleTextureWithSampler(v, t, tb, sb, uv)
            | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, _) ->
                valTypes.[v] <- t
                sepTexBindings.Add tb |> ignore
                sepSampBindings.Add sb |> ignore
                if isVec3 uv then arrayTexBindings.Add tb |> ignore
            | Instr.SampleCubeWithSampler(v, t, tb, sb, _) ->
                valTypes.[v] <- t
                cubeTexBindings.Add tb |> ignore
                sepSampBindings.Add sb |> ignore
            | Instr.If(_, t, e) -> walk t; walk e
            | Instr.Loop body -> walk body
            | _ -> ()
    walk root
    usedBuiltins, sepTexBindings, cubeTexBindings, arrayTexBindings, sepSampBindings, usesTexSize, usesPositionStore, usesFragDepthStore

let emit (k: Kernel) : Result<uint32[], string> =
    match Validate.kernel k with
    | Error e -> Error (sprintf "ir validation: %s" e)
    | Ok () ->
    try
        let b = SpvBuilder()
        let usedBuiltins, sepTexBindings, cubeTexBindings, arrayTexBindings, sepSampBindings, usesTexSize, usesPosStore, usesDepthStore = scanUses k.Body

        b.Capability(CapShader)
        if usesTexSize then b.Capability(CapImageQuery)
        let glsl = b.ExtInstImport("GLSL.std.450")
        b.MemoryModel(MemLogical, MemGLSL450)

        let tVoid  = b.TypeVoid()
        let tFn    = b.TypeFunction(tVoid)
        let tBool  = b.TypeBool()
        let tInt   = b.TypeInt(32, true)
        let tUint  = b.TypeInt(32, false)
        let tFloat = b.TypeFloat(32)
        let tV2F   = b.TypeVector(tFloat, 2)
        let tV3F   = b.TypeVector(tFloat, 3)
        let tV4F   = b.TypeVector(tFloat, 4)
        let tV3U   = b.TypeVector(tUint, 3)
        let tV4U   = b.TypeVector(tUint, 4)

        let scalarSpv = function
            | F32 -> tFloat | I32 -> tInt | U32 -> tUint | Bool -> tBool

        let tySpv = function
            | Scalar s -> scalarSpv s
            | Vec (s, n) -> b.TypeVector(scalarSpv s, n)
            | Ptr _ -> failwith "SpirV: flat Ptr type is not supported"

        let interfaceIds = List<uint32>()

        // -- Builtins (inputs) --
        let builtinVars = Dictionary<Builtin, uint32>()
        let ensureVec3UintBuiltin (btn: Builtin) (spvBuiltin: uint32) =
            match builtinVars.TryGetValue btn with
            | true, v -> v
            | _ ->
                let v = b.GlobalVar(b.TypePointer(SCInput, tV3U), SCInput)
                b.Decorate(v, DecBuiltIn, [| spvBuiltin |])
                interfaceIds.Add v
                builtinVars.[btn] <- v
                v

        let ensureScalarBuiltin (btn: Builtin) (spvTy: uint32) (spvBuiltin: uint32) =
            match builtinVars.TryGetValue btn with
            | true, v -> v
            | _ ->
                let v = b.GlobalVar(b.TypePointer(SCInput, spvTy), SCInput)
                b.Decorate(v, DecBuiltIn, [| spvBuiltin |])
                interfaceIds.Add v
                builtinVars.[btn] <- v
                v

        for btn in usedBuiltins do
            match btn with
            | Builtin.WorkitemIdX | Builtin.WorkitemIdY | Builtin.WorkitemIdZ ->
                ensureVec3UintBuiltin Builtin.WorkitemIdX BuiltInLocalInvocationId |> ignore
            | Builtin.WorkgroupIdX | Builtin.WorkgroupIdY | Builtin.WorkgroupIdZ ->
                ensureVec3UintBuiltin Builtin.WorkgroupIdX BuiltInWorkgroupId |> ignore
            | Builtin.GlobalInvocationIdX | Builtin.GlobalInvocationIdY | Builtin.GlobalInvocationIdZ ->
                ensureVec3UintBuiltin Builtin.GlobalInvocationIdX BuiltInGlobalInvocationId |> ignore
            | Builtin.NumWorkgroupsX | Builtin.NumWorkgroupsY | Builtin.NumWorkgroupsZ ->
                ensureVec3UintBuiltin Builtin.NumWorkgroupsX BuiltInNumWorkgroups |> ignore
            | Builtin.VertexIndex ->
                ensureScalarBuiltin Builtin.VertexIndex tInt BuiltInVertexIndex |> ignore
            | Builtin.InstanceIndex ->
                ensureScalarBuiltin Builtin.InstanceIndex tInt BuiltInInstanceIndex |> ignore
            | Builtin.FragCoord ->
                ensureScalarBuiltin Builtin.FragCoord tV4F BuiltInFragCoord |> ignore
            | Builtin.FrontFacing ->
                ensureScalarBuiltin Builtin.FrontFacing tBool BuiltInFrontFacing |> ignore
            | _ -> ()

        // -- Builtins (outputs) --
        let perVertexVar =
            if usesPosStore then
                let s = b.TypeStructFresh([| tV4F |])
                b.Decorate(s, DecBlock, [||])
                b.MemberDecorate(s, 0u, DecBuiltIn, [| BuiltInPosition |])
                let v = b.GlobalVar(b.TypePointer(SCOutput, s), SCOutput)
                interfaceIds.Add v
                Some v
            else None

        let fragDepthVar =
            if usesDepthStore then
                let v = b.GlobalVar(b.TypePointer(SCOutput, tFloat), SCOutput)
                b.Decorate(v, DecBuiltIn, [| BuiltInFragDepth |])
                interfaceIds.Add v
                Some v
            else None

        // -- Stage inputs / outputs --
        let inputVars = Dictionary<int, uint32 * Ty>()
        for d in k.Inputs do
            let v = b.GlobalVar(b.TypePointer(SCInput, tySpv d.Ty), SCInput)
            b.Decorate(v, DecLocation, [| uint32 d.Index |])
            match k.Stage, d.Ty with
            | Fragment, (Scalar I32 | Scalar U32 | Vec(I32, _) | Vec(U32, _)) ->
                b.Decorate(v, DecFlat, [||])
            | _ -> ()
            interfaceIds.Add v
            inputVars.[d.Index] <- (v, d.Ty)

        let outputVars = Dictionary<int, uint32 * Ty>()
        for d in k.Outputs do
            let v = b.GlobalVar(b.TypePointer(SCOutput, tySpv d.Ty), SCOutput)
            b.Decorate(v, DecLocation, [| uint32 d.Index |])
            interfaceIds.Add v
            outputVars.[d.Index] <- (v, d.Ty)

        // -- Storage buffers (BufferBlock, StorageClass Uniform) --
        let bufVars = Dictionary<int, uint32 * Ty>()
        for bf in k.Buffers do
            let elemSpv = tySpv bf.ElementTy
            let rarr = b.TypeRuntimeArray(elemSpv, tyByteSize bf.ElementTy)
            let s = b.TypeStructFresh([| rarr |])
            b.Decorate(s, DecBufferBlock, [||])
            b.MemberDecorate(s, 0u, DecOffset, [| 0u |])
            let v = b.GlobalVar(b.TypePointer(SCUniform, s), SCUniform)
            b.Decorate(v, DecDescriptorSet, [| 0u |])
            b.Decorate(v, DecBinding, [| uint32 bf.Binding |])
            bufVars.[bf.Binding] <- (v, bf.ElementTy)

        // -- Uniform buffers (std140 Block { vec4<u32>[256] }) --
        let uniVars = Dictionary<int * int, uint32>()
        let kUboLen = b.ConstU32(UboVec4Count)
        let uboArrTy =
            if not k.Uniforms.IsEmpty then
                let arr = b.TypeArray(tV4U, kUboLen)
                b.Decorate(arr, DecArrayStride, [| 16u |])
                arr
            else 0u
        for u in k.Uniforms do
            let key = (u.Set, u.Binding)
            if not (uniVars.ContainsKey key) then
                let s = b.TypeStructFresh([| uboArrTy |])
                b.Decorate(s, DecBlock, [||])
                b.MemberDecorate(s, 0u, DecOffset, [| 0u |])
                let v = b.GlobalVar(b.TypePointer(SCUniform, s), SCUniform)
                b.Decorate(v, DecDescriptorSet, [| uint32 u.Set |])
                b.Decorate(v, DecBinding, [| uint32 u.Binding |])
                uniVars.[key] <- v

        // -- Textures (combined or separate image + sampler) --
        let texVars = Dictionary<int, uint32>()
        let sepTexVars = Dictionary<int, uint32>()
        let sepSampVars = Dictionary<int, uint32>()
        let isCube (tex: TextureDecl) = cubeTexBindings.Contains tex.Binding
        let isArray (tex: TextureDecl) = arrayTexBindings.Contains tex.Binding
        let imageTypes dim arrayed present =
            if present then
                let img = b.TypeImage(tFloat, dim, arrayed)
                (img, b.TypeSampledImage(img))
            else (0u, 0u)
        let tImg2D, tSampledImg = imageTypes Dim2D 0u (k.Textures |> List.exists (fun t -> not (isCube t) && not (isArray t)))
        let tImg2DArr, tSampledImgArr = imageTypes Dim2D 1u (k.Textures |> List.exists isArray)
        let tImgCube, tSampledCube = imageTypes DimCube 0u (k.Textures |> List.exists isCube)
        let tSampler = if sepSampBindings.Count > 0 then b.TypeSampler() else 0u
        for tex in k.Textures do
            if isCube tex || sepTexBindings.Contains tex.Binding then
                let imgTy = if isCube tex then tImgCube elif isArray tex then tImg2DArr else tImg2D
                let v = b.GlobalVar(b.TypePointer(SCUniformConstant, imgTy), SCUniformConstant)
                b.Decorate(v, DecDescriptorSet, [| 0u |])
                b.Decorate(v, DecBinding, [| uint32 tex.Binding |])
                sepTexVars.[tex.Binding] <- v
            else
                let sTy = if isArray tex then tSampledImgArr else tSampledImg
                let v = b.GlobalVar(b.TypePointer(SCUniformConstant, sTy), SCUniformConstant)
                b.Decorate(v, DecDescriptorSet, [| 0u |])
                b.Decorate(v, DecBinding, [| uint32 tex.Binding |])
                texVars.[tex.Binding] <- v
        for sb in sepSampBindings do
            let v = b.GlobalVar(b.TypePointer(SCUniformConstant, tSampler), SCUniformConstant)
            b.Decorate(v, DecDescriptorSet, [| 0u |])
            b.Decorate(v, DecBinding, [| uint32 sb |])
            sepSampVars.[sb] <- v

        // -- Workgroup shared memory --
        let sharedVar =
            if k.SharedBytes > 0 then
                let words = uint32 ((k.SharedBytes + 3) / 4)
                let arrTy = b.TypeArray(tUint, b.ConstU32(words))
                Some (b.GlobalVar(b.TypePointer(SCWorkgroup, arrTy), SCWorkgroup))
            else None

        // Pre-used constants
        let kI0 = b.ConstI32 0
        let kU0 = b.ConstU32 0u
        let kU1 = b.ConstU32 1u
        let kU2 = b.ConstU32 2u
        let kU3 = b.ConstU32 3u
        let kU4 = b.ConstU32 4u
        let kF0 = b.ConstF32 0.0f

        let mainId = b.BeginFunction(tVoid, tFn)

        // Declare ALL function-scope local variables at top of entry block
        let localSlots = Dictionary<ValueId, uint32 * Ty>()
        for (vid, lty) in collectLocals k.Body do
            let ptrTy = b.TypePointer(SCFunction, tySpv lty)
            let varId = b.FuncVar(ptrTy)
            localSlots.[vid] <- (varId, lty)

        let valId = Dictionary<ValueId, uint32>()
        let valTy = Dictionary<ValueId, Ty>()
        let loopStack = Stack<uint32 * uint32>() // (mergeLbl, continueLbl)
        let mutable terminated = false

        let getV (v: ValueId) =
            match valId.TryGetValue v with
            | true, id -> id
            | _ -> failwithf "SpirV: undefined IR value %%%d" v
        let getT (v: ValueId) =
            match valTy.TryGetValue v with
            | true, t -> t
            | _ -> failwithf "SpirV: missing type for IR value %%%d" v
        let setV (v: ValueId) (id: uint32) (t: Ty) =
            valId.[v] <- id
            valTy.[v] <- t

        let loadSeparate (imgTy: uint32) (sampledTy: uint32) (tb: int) (sb: int) : uint32 =
            let img = b.EmitRes(OpLoad, imgTy, [| sepTexVars.[tb] |])
            let smp = b.EmitRes(OpLoad, tSampler, [| sepSampVars.[sb] |])
            b.EmitRes(OpSampledImage, sampledTy, [| img; smp |])

        let rec emitConstVal (t: Ty) (c: Const) : uint32 =
            match t, c with
            | Scalar F32, CF32 f -> b.ConstF32 f
            | Scalar I32, CI32 i -> b.ConstI32 i
            | Scalar U32, CU32 u -> b.ConstU32 u
            | Scalar Bool, CBool bv -> b.ConstBool bv
            | Vec (s, _), CVec cs ->
                let elems = cs |> List.map (emitConstVal (Scalar s)) |> List.toArray
                b.ConstComposite(tySpv t, elems)
            | Scalar F32, CI32 i -> b.ConstF32 (float32 i)
            | Scalar U32, CI32 i -> b.ConstU32 (uint32 i)
            | Scalar I32, CU32 u -> b.ConstI32 (int32 u)
            | _ -> failwithf "SpirV: constant %s incompatible with type %s" (Print.constVal c) (Print.ty t)

        let elemIndexFromByteOff (offV: ValueId) (elemByteSz: int) : uint32 =
            let offId = getV offV
            let offTy = getT offV
            let offU =
                match offTy with
                | Scalar U32 -> offId
                | Scalar I32 -> b.EmitRes(OpBitcast, tUint, [| offId |])
                | _ -> failwithf "SpirV: byte offset must be i32/u32, got %s" (Print.ty offTy)
            if elemByteSz = 1 then offU
            elif isPow2 elemByteSz then
                let sh = b.ConstU32(uint32 (log2Int elemByteSz))
                b.EmitRes(OpShiftRightLogical, tUint, [| offU; sh |])
            else
                let d = b.ConstU32(uint32 elemByteSz)
                b.EmitRes(OpUDiv, tUint, [| offU; d |])

        let readUniformWord (uboVar: uint32) (wordIdxU: uint32) : uint32 =
            let vecIdx = b.EmitRes(OpShiftRightLogical, tUint, [| wordIdxU; kU2 |])
            let laneIdx = b.EmitRes(OpBitwiseAnd, tUint, [| wordIdxU; kU3 |])
            let ptrTyU = b.TypePointer(SCUniform, tUint)
            let p = b.EmitRes(OpAccessChain, ptrTyU, [| uboVar; kI0; vecIdx; laneIdx |])
            b.EmitRes(OpLoad, tUint, [| p |])

        let castWordToScalar (s: ScalarTy) (w: uint32) : uint32 =
            match s with
            | U32 -> w
            | I32 -> b.EmitRes(OpBitcast, tInt, [| w |])
            | F32 -> b.EmitRes(OpBitcast, tFloat, [| w |])
            | Bool -> b.EmitRes(OpINotEqual, tBool, [| w; kU0 |])

        let emitLoadUniform (dstTy: Ty) (set: int) (binding: int) (byteOffU: uint32) : uint32 =
            let uboVar = uniVars.[(set, binding)]
            let baseWord = b.EmitRes(OpShiftRightLogical, tUint, [| byteOffU; kU2 |])
            match dstTy with
            | Scalar s ->
                castWordToScalar s (readUniformWord uboVar baseWord)
            | Vec (s, n) ->
                let comps =
                    Array.init n (fun i ->
                        let wi =
                            if i = 0 then baseWord
                            else b.EmitRes(OpIAdd, tUint, [| baseWord; b.ConstU32(uint32 i) |])
                        castWordToScalar s (readUniformWord uboVar wi))
                b.EmitRes(OpCompositeConstruct, tySpv dstTy, comps)
            | Ptr _ -> failwith "SpirV: cannot load Ptr from uniform"

        let emitBinOp (resTy: Ty) (op: BinOp) (xV: ValueId) (yV: ValueId) : uint32 =
            let x = getV xV
            let y = getV yV
            let xt = getT xV
            let yt = getT yV
            let spvRes = tySpv resTy
            let opScalar =
                match xt with
                | Scalar s | Vec(s, _) -> s
                | Ptr _ -> failwith "SpirV: binop on Ptr"
            let ext2 (gid: uint32) (a: uint32) (c: uint32) =
                b.EmitRes(OpExtInst, spvRes, [| glsl; gid; a; c |])
            // Handle Vec<F32, n> * F32 or F32 * Vec<F32, n>
            match op, xt, yt with
            | BinOp.Mul, Vec(F32, _), Scalar F32 ->
                b.EmitRes(OpVectorTimesScalar, spvRes, [| x; y |])
            | BinOp.Mul, Scalar F32, Vec(F32, _) ->
                b.EmitRes(OpVectorTimesScalar, spvRes, [| y; x |])
            | _ ->
            match op with
            | BinOp.Add ->
                match opScalar with
                | F32 -> b.EmitRes(OpFAdd, spvRes, [| x; y |])
                | I32 | U32 -> b.EmitRes(OpIAdd, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Add on Bool"
            | BinOp.Sub ->
                match opScalar with
                | F32 -> b.EmitRes(OpFSub, spvRes, [| x; y |])
                | I32 | U32 -> b.EmitRes(OpISub, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Sub on Bool"
            | BinOp.Mul ->
                match opScalar with
                | F32 -> b.EmitRes(OpFMul, spvRes, [| x; y |])
                | I32 | U32 -> b.EmitRes(OpIMul, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Mul on Bool"
            | BinOp.Div ->
                match opScalar with
                | F32 -> b.EmitRes(OpFDiv, spvRes, [| x; y |])
                | I32 -> b.EmitRes(OpSDiv, spvRes, [| x; y |])
                | U32 -> b.EmitRes(OpUDiv, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Div on Bool"
            | BinOp.Rem ->
                match opScalar with
                | F32 -> b.EmitRes(OpFRem, spvRes, [| x; y |])
                | I32 -> b.EmitRes(OpSRem, spvRes, [| x; y |])
                | U32 -> b.EmitRes(OpUMod, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Rem on Bool"
            | BinOp.And ->
                match opScalar with
                | Bool -> b.EmitRes(OpLogicalAnd, spvRes, [| x; y |])
                | _ -> b.EmitRes(OpBitwiseAnd, spvRes, [| x; y |])
            | BinOp.Or ->
                match opScalar with
                | Bool -> b.EmitRes(OpLogicalOr, spvRes, [| x; y |])
                | _ -> b.EmitRes(OpBitwiseOr, spvRes, [| x; y |])
            | BinOp.Xor ->
                match opScalar with
                | Bool -> b.EmitRes(OpLogicalNotEqual, spvRes, [| x; y |])
                | _ -> b.EmitRes(OpBitwiseXor, spvRes, [| x; y |])
            | BinOp.Shl -> b.EmitRes(OpShiftLeftLogical, spvRes, [| x; y |])
            | BinOp.LShr -> b.EmitRes(OpShiftRightLogical, spvRes, [| x; y |])
            | BinOp.AShr -> b.EmitRes(OpShiftRightArithmetic, spvRes, [| x; y |])
            | BinOp.Eq ->
                match opScalar with
                | F32 -> b.EmitRes(OpFOrdEqual, spvRes, [| x; y |])
                | Bool -> b.EmitRes(OpLogicalEqual, spvRes, [| x; y |])
                | _ -> b.EmitRes(OpIEqual, spvRes, [| x; y |])
            | BinOp.Ne ->
                match opScalar with
                | F32 -> b.EmitRes(OpFUnordNotEqual, spvRes, [| x; y |])
                | Bool -> b.EmitRes(OpLogicalNotEqual, spvRes, [| x; y |])
                | _ -> b.EmitRes(OpINotEqual, spvRes, [| x; y |])
            | BinOp.Lt ->
                match opScalar with
                | F32 -> b.EmitRes(OpFOrdLessThan, spvRes, [| x; y |])
                | I32 -> b.EmitRes(OpSLessThan, spvRes, [| x; y |])
                | U32 -> b.EmitRes(OpULessThan, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Lt on Bool"
            | BinOp.Le ->
                match opScalar with
                | F32 -> b.EmitRes(OpFOrdLessThanEqual, spvRes, [| x; y |])
                | I32 -> b.EmitRes(OpSLessThanEqual, spvRes, [| x; y |])
                | U32 -> b.EmitRes(OpULessThanEqual, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Le on Bool"
            | BinOp.Gt ->
                match opScalar with
                | F32 -> b.EmitRes(OpFOrdGreaterThan, spvRes, [| x; y |])
                | I32 -> b.EmitRes(OpSGreaterThan, spvRes, [| x; y |])
                | U32 -> b.EmitRes(OpUGreaterThan, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Gt on Bool"
            | BinOp.Ge ->
                match opScalar with
                | F32 -> b.EmitRes(OpFOrdGreaterThanEqual, spvRes, [| x; y |])
                | I32 -> b.EmitRes(OpSGreaterThanEqual, spvRes, [| x; y |])
                | U32 -> b.EmitRes(OpUGreaterThanEqual, spvRes, [| x; y |])
                | Bool -> failwith "SpirV: Ge on Bool"
            | BinOp.Min ->
                match opScalar with
                | F32 -> ext2 GLSL_FMin x y
                | I32 -> ext2 GLSL_SMin x y
                | U32 -> ext2 GLSL_UMin x y
                | Bool -> failwith "SpirV: Min on Bool"
            | BinOp.Max ->
                match opScalar with
                | F32 -> ext2 GLSL_FMax x y
                | I32 -> ext2 GLSL_SMax x y
                | U32 -> ext2 GLSL_UMax x y
                | Bool -> failwith "SpirV: Max on Bool"
            | BinOp.Dot -> b.EmitRes(OpDot, spvRes, [| x; y |])
            | BinOp.Pow -> ext2 GLSL_Pow x y
            | BinOp.Atan2 -> ext2 GLSL_Atan2 x y
            | BinOp.Step -> ext2 GLSL_Step x y
            | BinOp.Cross -> ext2 GLSL_Cross x y
            | BinOp.Reflect -> ext2 GLSL_Reflect x y
            | BinOp.Distance -> ext2 GLSL_Distance x y

        let emitUnOp (resTy: Ty) (op: UnOp) (xV: ValueId) : uint32 =
            let x = getV xV
            let xt = getT xV
            let spvRes = tySpv resTy
            let opScalar =
                match xt with
                | Scalar s | Vec(s, _) -> s
                | Ptr _ -> failwith "SpirV: unop on Ptr"
            let ext1 (gid: uint32) = b.EmitRes(OpExtInst, spvRes, [| glsl; gid; x |])
            match op with
            | UnOp.Neg ->
                match opScalar with
                | F32 -> b.EmitRes(OpFNegate, spvRes, [| x |])
                | _ -> b.EmitRes(OpSNegate, spvRes, [| x |])
            | UnOp.Not ->
                match opScalar with
                | Bool -> b.EmitRes(OpLogicalNot, spvRes, [| x |])
                | _ -> b.EmitRes(OpNot, spvRes, [| x |])
            | UnOp.BitNot -> b.EmitRes(OpNot, spvRes, [| x |])
            | UnOp.Abs ->
                match opScalar with
                | F32 -> ext1 GLSL_FAbs
                | _ -> ext1 GLSL_SAbs
            | UnOp.Sqrt -> ext1 GLSL_Sqrt
            | UnOp.Rsqrt -> ext1 GLSL_InverseSqrt
            | UnOp.Rcp ->
                let one =
                    match resTy with
                    | Scalar F32 -> b.ConstF32 1.0f
                    | Vec (F32, n) -> b.ConstComposite(spvRes, Array.create n (b.ConstF32 1.0f))
                    | _ -> failwith "SpirV: Rcp requires float"
                b.EmitRes(OpFDiv, spvRes, [| one; x |])
            | UnOp.Floor -> ext1 GLSL_Floor
            | UnOp.Ceil -> ext1 GLSL_Ceil
            | UnOp.Trunc -> ext1 GLSL_Trunc
            | UnOp.Round -> ext1 GLSL_Round
            | UnOp.Fract -> ext1 GLSL_Fract
            | UnOp.Sign ->
                match opScalar with
                | F32 -> ext1 GLSL_FSign
                | _ -> ext1 GLSL_SSign
            | UnOp.Sin -> ext1 GLSL_Sin
            | UnOp.Cos -> ext1 GLSL_Cos
            | UnOp.Tan -> ext1 GLSL_Tan
            | UnOp.Asin -> ext1 GLSL_Asin
            | UnOp.Acos -> ext1 GLSL_Acos
            | UnOp.Atan -> ext1 GLSL_Atan
            | UnOp.Exp2 -> ext1 GLSL_Exp2
            | UnOp.Log2 -> ext1 GLSL_Log2
            | UnOp.Length -> ext1 GLSL_Length
            | UnOp.Normalize -> ext1 GLSL_Normalize
            | UnOp.FToI -> b.EmitRes(OpConvertFToS, spvRes, [| x |])
            | UnOp.FToU -> b.EmitRes(OpConvertFToU, spvRes, [| x |])
            | UnOp.IToF -> b.EmitRes(OpConvertSToF, spvRes, [| x |])
            | UnOp.UToF -> b.EmitRes(OpConvertUToF, spvRes, [| x |])
            | UnOp.BitcastFToI | UnOp.BitcastIToF | UnOp.BitcastFToU | UnOp.BitcastUToF ->
                b.EmitRes(OpBitcast, spvRes, [| x |])

        let emitAtomic (resTy: Ty) (op: AtomicOp) (ptr: uint32) (scope: uint32) (xId: uint32) : uint32 =
            let isSigned =
                match resTy with
                | Scalar I32 -> true
                | _ -> false
            let opcode =
                match op, isSigned with
                | AAdd, _     -> OpAtomicIAdd
                | AMin, true  -> OpAtomicSMin
                | AMin, false -> OpAtomicUMin
                | AMax, true  -> OpAtomicSMax
                | AMax, false -> OpAtomicUMax
                | AAnd, _     -> OpAtomicAnd
                | AOr, _      -> OpAtomicOr
                | AXor, _     -> OpAtomicXor
                | AXchg, _    -> OpAtomicExchange
            b.EmitRes(opcode, tySpv resTy, [| ptr; b.ConstU32 scope; b.ConstU32 MemSemRelaxed; xId |])

        let emitLoadBuiltin (resTy: Ty) (btn: Builtin) : uint32 =
            let loadVec3Comp (key: Builtin) (comp: uint32) =
                let v = builtinVars.[key]
                let ptrTyU = b.TypePointer(SCInput, tUint)
                let p = b.EmitRes(OpAccessChain, ptrTyU, [| v; b.ConstU32 comp |])
                let u = b.EmitRes(OpLoad, tUint, [| p |])
                match resTy with
                | Scalar I32 -> b.EmitRes(OpBitcast, tInt, [| u |])
                | Scalar U32 -> u
                | _ -> failwithf "SpirV: unexpected type %s for builtin %s" (Print.ty resTy) (Print.builtin btn)
            match btn with
            | Builtin.WorkitemIdX -> loadVec3Comp Builtin.WorkitemIdX 0u
            | Builtin.WorkitemIdY -> loadVec3Comp Builtin.WorkitemIdX 1u
            | Builtin.WorkitemIdZ -> loadVec3Comp Builtin.WorkitemIdX 2u
            | Builtin.WorkgroupIdX -> loadVec3Comp Builtin.WorkgroupIdX 0u
            | Builtin.WorkgroupIdY -> loadVec3Comp Builtin.WorkgroupIdX 1u
            | Builtin.WorkgroupIdZ -> loadVec3Comp Builtin.WorkgroupIdX 2u
            | Builtin.GlobalInvocationIdX -> loadVec3Comp Builtin.GlobalInvocationIdX 0u
            | Builtin.GlobalInvocationIdY -> loadVec3Comp Builtin.GlobalInvocationIdX 1u
            | Builtin.GlobalInvocationIdZ -> loadVec3Comp Builtin.GlobalInvocationIdX 2u
            | Builtin.NumWorkgroupsX -> loadVec3Comp Builtin.NumWorkgroupsX 0u
            | Builtin.NumWorkgroupsY -> loadVec3Comp Builtin.NumWorkgroupsX 1u
            | Builtin.NumWorkgroupsZ -> loadVec3Comp Builtin.NumWorkgroupsX 2u
            | Builtin.VertexIndex ->
                let v = b.EmitRes(OpLoad, tInt, [| builtinVars.[Builtin.VertexIndex] |])
                match resTy with
                | Scalar U32 -> b.EmitRes(OpBitcast, tUint, [| v |])
                | _ -> v
            | Builtin.InstanceIndex ->
                let v = b.EmitRes(OpLoad, tInt, [| builtinVars.[Builtin.InstanceIndex] |])
                match resTy with
                | Scalar U32 -> b.EmitRes(OpBitcast, tUint, [| v |])
                | _ -> v
            | Builtin.FragCoord ->
                b.EmitRes(OpLoad, tV4F, [| builtinVars.[Builtin.FragCoord] |])
            | Builtin.FrontFacing ->
                b.EmitRes(OpLoad, tBool, [| builtinVars.[Builtin.FrontFacing] |])
            | _ -> failwithf "SpirV: builtin %s cannot be loaded" (Print.builtin btn)

        let rec emitBlock (blk: Block) =
            for ins in blk.Instrs do
                if terminated then () else
                match ins with
                | Instr.Const(v, t, c) ->
                    setV v (emitConstVal t c) t
                | Instr.Bin(v, t, op, x, y) ->
                    setV v (emitBinOp t op x y) t
                | Instr.Un(v, t, op, x) ->
                    setV v (emitUnOp t op x) t
                | Instr.Extract(v, t, x, idx) ->
                    setV v (b.EmitRes(OpCompositeExtract, tySpv t, [| getV x; uint32 idx |])) t
                | Instr.Insert(v, t, x, idx, y) ->
                    setV v (b.EmitRes(OpCompositeInsert, tySpv t, [| getV y; getV x; uint32 idx |])) t
                | Instr.Compose(v, t, xs) ->
                    let ids = xs |> List.map getV |> List.toArray
                    setV v (b.EmitRes(OpCompositeConstruct, tySpv t, ids)) t
                | Instr.MatrixTimesVector(v, t, columns, x) ->
                    let columnTy = tySpv t
                    let ids = [| for c in columns -> getV c |]
                    let matrix = b.EmitRes(OpCompositeConstruct, b.TypeMatrix(columnTy, ids.Length), ids)
                    setV v (b.EmitRes(OpMatrixTimesVector, columnTy, [| matrix; getV x |])) t
                | Instr.Select(v, t, c, a, d) ->
                    let condId =
                        match getT c, t with
                        | Scalar Bool, Vec (_, n) ->
                            let cv = getV c
                            b.EmitRes(OpCompositeConstruct, b.TypeVector(tBool, n), Array.create n cv)
                        | _ -> getV c
                    setV v (b.EmitRes(OpSelect, tySpv t, [| condId; getV a; getV d |])) t
                | Instr.AllocLocal _ ->
                    // Already emitted at top of function entry block.
                    ()
                | Instr.LoadLocal(v, t, slot) ->
                    let varId, _ = localSlots.[slot]
                    setV v (b.EmitRes(OpLoad, tySpv t, [| varId |])) t
                | Instr.StoreLocal(slot, x) ->
                    let varId, _ = localSlots.[slot]
                    b.Emit(OpStore, [| varId; getV x |])
                | Instr.LoadInput(v, t, idx) ->
                    let inVar, _ = inputVars.[idx]
                    setV v (b.EmitRes(OpLoad, tySpv t, [| inVar |])) t
                | Instr.StoreOutput(idx, x) ->
                    let outVar, _ = outputVars.[idx]
                    b.Emit(OpStore, [| outVar; getV x |])
                | Instr.LoadBuiltin(v, t, btn) ->
                    setV v (emitLoadBuiltin t btn) t
                | Instr.StoreBuiltin(Builtin.Position, x) ->
                    let pv = perVertexVar.Value
                    let ptrTy = b.TypePointer(SCOutput, tV4F)
                    let p = b.EmitRes(OpAccessChain, ptrTy, [| pv; kI0 |])
                    b.Emit(OpStore, [| p; getV x |])
                | Instr.StoreBuiltin(Builtin.FragDepth, x) ->
                    b.Emit(OpStore, [| fragDepthVar.Value; getV x |])
                | Instr.StoreBuiltin(btn, _) ->
                    failwithf "SpirV: cannot store builtin %s" (Print.builtin btn)
                | Instr.LoadUniform(v, t, set, binding) ->
                    setV v (emitLoadUniform t set binding kU0) t
                | Instr.LoadUniformOffset(v, t, set, binding, off) ->
                    let offU =
                        match getT off with
                        | Scalar U32 -> getV off
                        | Scalar I32 -> b.EmitRes(OpBitcast, tUint, [| getV off |])
                        | other -> failwithf "SpirV: uniform offset must be i32/u32, got %s" (Print.ty other)
                    setV v (emitLoadUniform t set binding offU) t
                | Instr.LoadBuffer(v, t, binding, off) ->
                    let bufVar, elemTy = bufVars.[binding]
                    let idxU = elemIndexFromByteOff off (tyByteSize elemTy)
                    let ptrTy = b.TypePointer(SCUniform, tySpv elemTy)
                    let p = b.EmitRes(OpAccessChain, ptrTy, [| bufVar; kI0; idxU |])
                    setV v (b.EmitRes(OpLoad, tySpv t, [| p |])) t
                | Instr.StoreBuffer(binding, off, x) ->
                    let bufVar, elemTy = bufVars.[binding]
                    let idxU = elemIndexFromByteOff off (tyByteSize elemTy)
                    let ptrTy = b.TypePointer(SCUniform, tySpv elemTy)
                    let p = b.EmitRes(OpAccessChain, ptrTy, [| bufVar; kI0; idxU |])
                    b.Emit(OpStore, [| p; getV x |])
                | Instr.SampleTexture(v, t, binding, uv) ->
                    let sTy = if arrayTexBindings.Contains binding then tSampledImgArr else tSampledImg
                    let sampledImg = b.EmitRes(OpLoad, sTy, [| texVars.[binding] |])
                    let res =
                        match k.Stage with
                        | Fragment ->
                            b.EmitRes(OpImageSampleImplicitLod, tySpv t, [| sampledImg; getV uv |])
                        | _ ->
                            b.EmitRes(OpImageSampleExplicitLod, tySpv t, [| sampledImg; getV uv; ImgOperandLod; kF0 |])
                    setV v res t
                | Instr.SampleTextureLod(v, t, binding, uv, lod) ->
                    let sTy = if arrayTexBindings.Contains binding then tSampledImgArr else tSampledImg
                    let sampledImg = b.EmitRes(OpLoad, sTy, [| texVars.[binding] |])
                    let res = b.EmitRes(OpImageSampleExplicitLod, tySpv t, [| sampledImg; getV uv; ImgOperandLod; getV lod |])
                    setV v res t
                | Instr.SampleCubeWithSampler(v, t, tb, sb, dir) -> // fragment-only (validated)
                    let sampledImg = loadSeparate tImgCube tSampledCube tb sb
                    setV v (b.EmitRes(OpImageSampleImplicitLod, tySpv t, [| sampledImg; getV dir |])) t
                | Instr.SampleTextureWithSampler(v, t, tb, sb, uv) ->
                    let imgT, sTy = if arrayTexBindings.Contains tb then tImg2DArr, tSampledImgArr else tImg2D, tSampledImg
                    let sampledImg = loadSeparate imgT sTy tb sb
                    let res =
                        match k.Stage with
                        | Fragment ->
                            b.EmitRes(OpImageSampleImplicitLod, tySpv t, [| sampledImg; getV uv |])
                        | _ ->
                            b.EmitRes(OpImageSampleExplicitLod, tySpv t, [| sampledImg; getV uv; ImgOperandLod; kF0 |])
                    setV v res t
                | Instr.SampleTextureLodWithSampler(v, t, tb, sb, uv, lod) ->
                    let imgT, sTy = if arrayTexBindings.Contains tb then tImg2DArr, tSampledImgArr else tImg2D, tSampledImg
                    let sampledImg = loadSeparate imgT sTy tb sb
                    let res = b.EmitRes(OpImageSampleExplicitLod, tySpv t, [| sampledImg; getV uv; ImgOperandLod; getV lod |])
                    setV v res t
                | Instr.TexelFetch(v, t, binding, coord, lod) ->
                    let imgT, sTy = if arrayTexBindings.Contains binding then tImg2DArr, tSampledImgArr else tImg2D, tSampledImg
                    let img =
                        if sepTexBindings.Contains binding then
                            b.EmitRes(OpLoad, imgT, [| sepTexVars.[binding] |])
                        else
                            let sampledImg = b.EmitRes(OpLoad, sTy, [| texVars.[binding] |])
                            b.EmitRes(OpImage, imgT, [| sampledImg |])
                    let res = b.EmitRes(OpImageFetch, tySpv t, [| img; getV coord; ImgOperandLod; getV lod |])
                    setV v res t
                | Instr.TextureSize(v, t, binding, lod) ->
                    let imgT, sTy = if arrayTexBindings.Contains binding then tImg2DArr, tSampledImgArr else tImg2D, tSampledImg
                    let img =
                        if sepTexBindings.Contains binding then
                            b.EmitRes(OpLoad, imgT, [| sepTexVars.[binding] |])
                        else
                            let sampledImg = b.EmitRes(OpLoad, sTy, [| texVars.[binding] |])
                            b.EmitRes(OpImage, imgT, [| sampledImg |])
                    let res = b.EmitRes(OpImageQuerySizeLod, tySpv t, [| img; getV lod |])
                    setV v res t
                | Instr.Dfdx(v, t, x) ->
                    setV v (b.EmitRes(OpDPdx, tySpv t, [| getV x |])) t
                | Instr.Dfdy(v, t, x) ->
                    setV v (b.EmitRes(OpDPdy, tySpv t, [| getV x |])) t
                | Instr.Discard ->
                    b.Emit(OpKill, [||])
                    terminated <- true
                | Instr.LoadShared(v, t, off) ->
                    let sv = sharedVar.Value
                    let idxU = elemIndexFromByteOff off 4
                    let ptrTy = b.TypePointer(SCWorkgroup, tUint)
                    let p = b.EmitRes(OpAccessChain, ptrTy, [| sv; idxU |])
                    let w = b.EmitRes(OpLoad, tUint, [| p |])
                    let res =
                        match t with
                        | Scalar s -> castWordToScalar s w
                        | _ -> failwithf "SpirV: LoadShared supports 32-bit scalars, got %s" (Print.ty t)
                    setV v res t
                | Instr.StoreShared(off, x) ->
                    let sv = sharedVar.Value
                    let idxU = elemIndexFromByteOff off 4
                    let ptrTy = b.TypePointer(SCWorkgroup, tUint)
                    let p = b.EmitRes(OpAccessChain, ptrTy, [| sv; idxU |])
                    let xu =
                        match getT x with
                        | Scalar U32 -> getV x
                        | Scalar I32 | Scalar F32 -> b.EmitRes(OpBitcast, tUint, [| getV x |])
                        | _ -> failwithf "SpirV: StoreShared supports 32-bit scalars, got %s" (Print.ty (getT x))
                    b.Emit(OpStore, [| p; xu |])
                | Instr.AtomicBuffer(v, t, op, binding, off, x) ->
                    let bufVar, elemTy = bufVars.[binding]
                    let idxU = elemIndexFromByteOff off (tyByteSize elemTy)
                    let ptrTy = b.TypePointer(SCUniform, tySpv elemTy)
                    let p = b.EmitRes(OpAccessChain, ptrTy, [| bufVar; kI0; idxU |])
                    setV v (emitAtomic t op p ScopeDevice (getV x)) t
                | Instr.AtomicShared(v, t, op, off, x) ->
                    let sv = sharedVar.Value
                    let idxU = elemIndexFromByteOff off 4
                    let ptrTy = b.TypePointer(SCWorkgroup, tUint)
                    let p = b.EmitRes(OpAccessChain, ptrTy, [| sv; idxU |])
                    let xu =
                        match getT x with
                        | Scalar U32 -> getV x
                        | _ -> b.EmitRes(OpBitcast, tUint, [| getV x |])
                    let oldU = emitAtomic (Scalar U32) op p ScopeWorkgroup xu
                    let res =
                        match t with
                        | Scalar I32 -> b.EmitRes(OpBitcast, tInt, [| oldU |])
                        | _ -> oldU
                    setV v res t
                | Instr.Barrier ->
                    b.Emit(OpControlBarrier, [| b.ConstU32 ScopeWorkgroup; b.ConstU32 ScopeWorkgroup; b.ConstU32 MemSemAcqRelWorkgroup |])
                | Instr.LoadImage _ | Instr.StoreImage _ ->
                    failwith "SpirV: storage LoadImage/StoreImage not yet implemented"
                | Instr.If(cond, thenBlk, elseBlk) ->
                    let thenLbl = b.Fresh()
                    let elseLbl = b.Fresh()
                    let mergeLbl = b.Fresh()
                    b.Emit(OpSelectionMerge, [| mergeLbl; 0u |])
                    b.Emit(OpBranchConditional, [| getV cond; thenLbl; elseLbl |])

                    b.Label(thenLbl)
                    terminated <- false
                    emitBlock thenBlk
                    if not terminated then b.Emit(OpBranch, [| mergeLbl |])

                    b.Label(elseLbl)
                    terminated <- false
                    emitBlock elseBlk
                    if not terminated then b.Emit(OpBranch, [| mergeLbl |])

                    b.Label(mergeLbl)
                    terminated <- false
                | Instr.Loop body ->
                    let headerLbl = b.Fresh()
                    let bodyLbl = b.Fresh()
                    let continueLbl = b.Fresh()
                    let mergeLbl = b.Fresh()

                    b.Emit(OpBranch, [| headerLbl |])
                    b.Label(headerLbl)
                    b.Emit(OpLoopMerge, [| mergeLbl; continueLbl; 0u |])
                    b.Emit(OpBranch, [| bodyLbl |])

                    b.Label(bodyLbl)
                    loopStack.Push(mergeLbl, continueLbl)
                    terminated <- false
                    emitBlock body
                    loopStack.Pop() |> ignore
                    if not terminated then b.Emit(OpBranch, [| continueLbl |])

                    b.Label(continueLbl)
                    b.Emit(OpBranch, [| headerLbl |])

                    b.Label(mergeLbl)
                    terminated <- false
                | Instr.Break ->
                    let mergeLbl, _ = loopStack.Peek()
                    b.Emit(OpBranch, [| mergeLbl |])
                    terminated <- true
                | Instr.Continue ->
                    let _, continueLbl = loopStack.Peek()
                    b.Emit(OpBranch, [| continueLbl |])
                    terminated <- true
                | Instr.Return ->
                    b.Emit(OpReturn, [||])
                    terminated <- true

        emitBlock k.Body
        if terminated then
            b.EndFunctionNoReturn()
        else
            b.EndFunction()

        // EntryPoint & ExecutionMode
        let execModel =
            match k.Stage with
            | Vertex -> ExecVertex
            | Fragment -> ExecFragment
            | Compute _ -> ExecGLCompute
        b.EntryPoint(execModel, mainId, "main", interfaceIds.ToArray())
        match k.Stage with
        | Compute (x, y, z) ->
            b.ExecutionMode(mainId, ExecModeLocalSize, [| uint32 x; uint32 y; uint32 z |])
        | Fragment ->
            b.ExecutionMode(mainId, ExecModeOriginUpperLeft, [||])
        | Vertex -> ()

        Ok (b.Build())
    with ex ->
        Error (sprintf "SpirV.emit: %s" ex.Message)
