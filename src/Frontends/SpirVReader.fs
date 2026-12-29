module Gpu.SpirVReader

// Pure-F# SPIR-V 1.0–1.5 binary word decoder lowering to Gpu.Ir.Kernel.
//
// Supports:
//   - Capabilities, GLSL.std.450 ext-inst import, OpEntryPoint (Vertex,
//     Fragment, GLCompute), OpExecutionMode (LocalSize), OpName/OpMemberName
//   - OpDecorate / OpMemberDecorate (Location, BuiltIn, DescriptorSet, Binding,
//     Block, BufferBlock, Offset, ArrayStride)
//   - Types: Void, Bool, Int, Float, Vector, Matrix, Image, Sampler,
//     SampledImage, Array, RuntimeArray, Struct, Pointer, Function
//   - Constants: True/False/Int/Float/Composite/Null/SpecConstant
//   - Variables, Load, Store, AccessChain (incl. gl_PerVertex, std140 UBOs,
//     Gpu.SpirV vec4<u32>[] UBOs, SSBOs, Workgroup shared memory, Function/Private locals)
//   - ALU, vector, matrix, conversion, comparison, bitwise, Select,
//     GLSL.std.450 extended ops, DPdx/DPdy, Kill, atomics, ControlBarrier
//   - ImageSampleImplicitLod, ImageSampleExplicitLod, SampledImage,
//     ImageFetch, Image, ImageQuerySizeLod, ImageRead, ImageWrite
//   - CompositeConstruct, CompositeExtract, CompositeInsert, VectorShuffle,
//     VectorExtractDynamic, VectorInsertDynamic
//   - Structured control flow: OpSelectionMerge, OpLoopMerge, OpBranch,
//     OpBranchConditional, OpSwitch, OpPhi, OpReturn, OpKill, OpUnreachable
//
// Pure F#, zero native P/Invokes.

open System
open System.Collections.Generic
open Gpu.Ir

// --- SPIR-V constants -------------------------------------------------------

let private SpvMagic = 0x07230203u

// Opcodes
let private OpNop                      = 0u
let private OpUndef                    = 1u
let private OpName                     = 5u
let private OpMemberName               = 6u
let private OpExtInstImport            = 11u
let private OpExtInst                  = 12u
let private OpMemoryModel              = 14u
let private OpEntryPoint               = 15u
let private OpExecutionMode            = 16u
let private OpCapability               = 17u
let private OpTypeVoid                 = 19u
let private OpTypeBool                 = 20u
let private OpTypeInt                  = 21u
let private OpTypeFloat                = 22u
let private OpTypeVector               = 23u
let private OpTypeMatrix               = 24u
let private OpTypeImage                = 25u
let private OpTypeSampler              = 26u
let private OpTypeSampledImage         = 27u
let private OpTypeArray                = 28u
let private OpTypeRuntimeArray         = 29u
let private OpTypeStruct               = 30u
let private OpTypePointer              = 32u
let private OpTypeFunction             = 33u
let private OpConstantTrue             = 41u
let private OpConstantFalse            = 42u
let private OpConstant                 = 43u
let private OpConstantComposite        = 44u
let private OpConstantNull             = 46u
let private OpSpecConstantTrue         = 48u
let private OpSpecConstantFalse        = 49u
let private OpSpecConstant             = 50u
let private OpSpecConstantComposite    = 51u
let private OpFunction                 = 54u
let private OpFunctionParameter        = 55u
let private OpFunctionEnd              = 56u
let private OpFunctionCall             = 57u
let private OpVariable                 = 59u
let private OpLoad                     = 61u
let private OpStore                    = 62u
let private OpAccessChain              = 65u
let private OpInBoundsAccessChain      = 66u
let private OpDecorate                 = 71u
let private OpMemberDecorate           = 72u
let private OpVectorExtractDynamic     = 77u
let private OpVectorInsertDynamic      = 78u
let private OpVectorShuffle            = 79u
let private OpCompositeConstruct       = 80u
let private OpCompositeExtract         = 81u
let private OpCompositeInsert          = 82u
let private OpCopyObject               = 83u
let private OpTranspose                = 84u
let private OpSampledImage             = 86u
let private OpImageSampleImplicitLod   = 87u
let private OpImageSampleExplicitLod   = 88u
let private OpImageFetch               = 95u
let private OpImageRead                = 98u
let private OpImageWrite               = 99u
let private OpImage                    = 100u
let private OpImageQuerySizeLod        = 103u
let private OpConvertFToU              = 109u
let private OpConvertFToS              = 110u
let private OpConvertSToF              = 111u
let private OpConvertUToF              = 112u
let private OpUConvert                 = 113u
let private OpSConvert                 = 114u
let private OpFConvert                 = 115u
let private OpBitcast                  = 124u
let private OpSNegate                  = 126u
let private OpFNegate                  = 127u
let private OpIAdd                     = 128u
let private OpFAdd                     = 129u
let private OpISub                     = 130u
let private OpFSub                     = 131u
let private OpIMul                     = 132u
let private OpFMul                     = 133u
let private OpUDiv                     = 134u
let private OpSDiv                     = 135u
let private OpFDiv                     = 136u
let private OpUMod                     = 137u
let private OpSRem                     = 138u
let private OpSMod                     = 139u
let private OpFRem                     = 140u
let private OpFMod                     = 141u
let private OpVectorTimesScalar        = 142u
let private OpMatrixTimesScalar        = 143u
let private OpVectorTimesMatrix        = 144u
let private OpMatrixTimesVector        = 145u
let private OpMatrixTimesMatrix        = 146u
let private OpOuterProduct             = 147u
let private OpDot                      = 148u
let private OpLogicalEqual             = 164u
let private OpLogicalNotEqual          = 165u
let private OpLogicalOr                = 166u
let private OpLogicalAnd               = 167u
let private OpLogicalNot               = 168u
let private OpSelect                   = 169u
let private OpIEqual                   = 170u
let private OpINotEqual                = 171u
let private OpUGreaterThan             = 172u
let private OpSGreaterThan             = 173u
let private OpUGreaterThanEqual        = 174u
let private OpSGreaterThanEqual        = 175u
let private OpULessThan                = 176u
let private OpSLessThan                = 177u
let private OpULessThanEqual           = 178u
let private OpSLessThanEqual           = 179u
let private OpFOrdEqual                = 180u
let private OpFUnordEqual              = 181u
let private OpFOrdNotEqual             = 182u
let private OpFUnordNotEqual           = 183u
let private OpFOrdLessThan             = 184u
let private OpFUnordLessThan           = 185u
let private OpFOrdGreaterThan          = 186u
let private OpFUnordGreaterThan        = 187u
let private OpFOrdLessThanEqual        = 188u
let private OpFUnordLessThanEqual      = 189u
let private OpFOrdGreaterThanEqual     = 190u
let private OpFUnordGreaterThanEqual   = 191u
let private OpShiftRightLogical        = 194u
let private OpShiftRightArithmetic     = 195u
let private OpShiftLeftLogical         = 196u
let private OpBitwiseOr                = 197u
let private OpBitwiseXor               = 198u
let private OpBitwiseAnd               = 199u
let private OpNot                      = 200u
let private OpDPdx                     = 207u
let private OpDPdy                     = 208u
let private OpDPdxFine                 = 210u
let private OpDPdyFine                 = 211u
let private OpDPdxCoarse               = 213u
let private OpDPdyCoarse               = 214u
let private OpControlBarrier           = 224u
let private OpMemoryBarrier            = 225u
let private OpAtomicExchange           = 229u
let private OpAtomicIAdd               = 234u
let private OpAtomicSMin               = 236u
let private OpAtomicUMin               = 237u
let private OpAtomicSMax               = 238u
let private OpAtomicUMax               = 239u
let private OpAtomicAnd                = 240u
let private OpAtomicOr                 = 241u
let private OpAtomicXor                = 242u
let private OpPhi                      = 245u
let private OpLoopMerge                = 246u
let private OpSelectionMerge           = 247u
let private OpLabel                    = 248u
let private OpBranch                   = 249u
let private OpBranchConditional        = 250u
let private OpSwitch                   = 251u
let private OpKill                     = 252u
let private OpReturn                   = 253u
let private OpUnreachable              = 254u
let private OpTerminateInvocation      = 4416u

// Execution models
let private ExecVertex    = 0u
let private ExecFragment  = 4u
let private ExecGLCompute = 5u

// Execution modes
let private ExecModeLocalSize = 17u

// Storage classes
let private SCUniformConstant = 0u
let private SCInput           = 1u
let private SCUniform         = 2u
let private SCOutput          = 3u
let private SCWorkgroup       = 4u
let private SCPrivate         = 6u
let private SCFunction        = 7u
let private SCStorageBuffer   = 12u

// Decorations
let private DecBlock         = 2u
let private DecBufferBlock   = 3u
let private DecArrayStride   = 6u
let private DecBuiltIn       = 11u
let private DecLocation      = 30u
let private DecBinding       = 33u
let private DecDescriptorSet = 34u
let private DecOffset        = 35u

// BuiltIns
let private BuiltInPosition           = 0u
let private BuiltInFragCoord          = 15u
let private BuiltInFrontFacing        = 17u
let private BuiltInFragDepth          = 22u
let private BuiltInNumWorkgroups      = 24u
let private BuiltInWorkgroupId        = 26u
let private BuiltInLocalInvocationId  = 27u
let private BuiltInGlobalInvocationId = 28u
let private BuiltInVertexIndex        = 42u
let private BuiltInInstanceIndex      = 43u

// Image operands
let private ImgOperandLod = 0x2u

// GLSL.std.450 op IDs
let private GLSL_Round       = 1u
let private GLSL_RoundEven   = 2u
let private GLSL_Trunc       = 3u
let private GLSL_FAbs        = 4u
let private GLSL_SAbs        = 5u
let private GLSL_FSign       = 6u
let private GLSL_SSign       = 7u
let private GLSL_Floor       = 8u
let private GLSL_Ceil        = 9u
let private GLSL_Fract       = 10u
let private GLSL_Radians     = 11u
let private GLSL_Degrees     = 12u
let private GLSL_Sin         = 13u
let private GLSL_Cos         = 14u
let private GLSL_Tan         = 15u
let private GLSL_Asin        = 16u
let private GLSL_Acos        = 17u
let private GLSL_Atan        = 18u
let private GLSL_Atan2       = 25u
let private GLSL_Pow         = 26u
let private GLSL_Exp         = 27u
let private GLSL_Log         = 28u
let private GLSL_Exp2        = 29u
let private GLSL_Log2        = 30u
let private GLSL_Sqrt        = 31u
let private GLSL_InverseSqrt = 32u
let private GLSL_FMin        = 37u
let private GLSL_UMin        = 38u
let private GLSL_SMin        = 39u
let private GLSL_FMax        = 40u
let private GLSL_UMax        = 41u
let private GLSL_SMax        = 42u
let private GLSL_FClamp      = 43u
let private GLSL_UClamp      = 44u
let private GLSL_SClamp      = 45u
let private GLSL_FMix        = 46u
let private GLSL_Step        = 48u
let private GLSL_SmoothStep  = 49u
let private GLSL_Fma         = 50u
let private GLSL_Length      = 66u
let private GLSL_Distance    = 67u
let private GLSL_Cross       = 68u
let private GLSL_Normalize   = 69u
let private GLSL_Reflect     = 71u
let private GLSL_NMin        = 79u
let private GLSL_NMax        = 80u
let private GLSL_NClamp      = 81u

// --- Internal representation ------------------------------------------------

exception private DecodeError of string
let private fail msg = raise (DecodeError msg)

type private RawInstr = {
    Op: uint32
    Ops: uint32[]
}

type private SpvTy =
    | SVoid
    | SBool
    | SInt of width: int * signed: bool
    | SFloat of width: int
    | SVec of elem: SpvTy * count: int
    | SMat of colTy: SpvTy * cols: int
    | SImage of sampledTy: SpvTy * dim: uint32 * sampled: uint32
    | SSampler
    | SSampledImage of imgTy: SpvTy
    | SArray of elem: SpvTy * len: int
    | SRuntimeArray of elem: SpvTy
    | SStruct of typeId: uint32 * members: SpvTy[]
    | SPtr of sc: uint32 * pointee: SpvTy
    | SFunc of retTy: SpvTy * paramTys: SpvTy[]

type private SpvConst =
    | CTrue
    | CFalse
    | CInt of bits: uint32 * signed: bool
    | CFloat of bits: uint32
    | CComp of memberIds: uint32[]
    | CNull

type private EntryPointInfo = {
    ExecModel: uint32
    FnId: uint32
    Name: string
    InterfaceIds: uint32[]
}

type private BasicBlock = {
    LabelId: uint32
    Instrs: RawInstr list
    mutable MergeOp: RawInstr option // OpSelectionMerge or OpLoopMerge
    mutable Term: RawInstr option            // OpBranch / OpBranchConditional / OpSwitch / OpReturn / OpKill / OpUnreachable
}

type private FuncInfo = {
    FnId: uint32
    EntryLabel: uint32
    Blocks: Dictionary<uint32, BasicBlock>
    BlockOrder: List<uint32>
}

// Runtime lowering values tracked per SPIR-V ID
type private LowerVal =
    | VScalar of ValueId * Ty
    | VMat of colVals: ValueId[] * cols: int * rows: int
    | VArr of elemVals: ValueId[] * elemTy: Ty
    | VStruct of fieldVals: LowerVal[] * structTypeId: uint32
    | VImgRef of texBinding: int * isSeparate: bool
    | VSampRef of sampBinding: int
    | VSampledImg of texBinding: int * sampBinding: int option
    | VPtr of PtrTarget

and private PtrTarget =
    | PInput of loc: int * ty: Ty * vecComp: int option
    | POutput of loc: int * ty: Ty * vecComp: int option
    | PBuiltinIn of builtin: uint32 * comp: int option
    | PBuiltinOut of builtin: uint32 // Position or FragDepth
    | PUniform of set: int * binding: int * offsetVal: ValueId * constOff: int option * spvTy: SpvTy
    | PBuffer of binding: int * elemIrTy: Ty * offsetVal: ValueId * constOff: int option * spvTy: SpvTy
    | PShared of baseByteOff: int * offsetVal: ValueId * constOff: int option * spvTy: SpvTy
    | PLocal of LocalTarget * subPath: int list

and private LocalTarget =
    | LScalar of slot: ValueId * ty: Ty
    | LMat of colSlots: ValueId[] * cols: int * rows: int
    | LArr of elemSlots: ValueId[] * elemTy: Ty
    | LStruct of fieldTargets: LocalTarget[] * structTypeId: uint32

// --- Helpers ----------------------------------------------------------------

let private decodeString (ops: uint32[]) (startIdx: int) : string * int =
    let bs = List<byte>()
    let mutable i = startIdx
    let mutable doneStr = false
    while i < ops.Length && not doneStr do
        let w = ops.[i]
        let b0 = byte (w &&& 0xFFu)
        let b1 = byte ((w >>> 8) &&& 0xFFu)
        let b2 = byte ((w >>> 16) &&& 0xFFu)
        let b3 = byte ((w >>> 24) &&& 0xFFu)
        if b0 = 0uy then doneStr <- true
        else
            bs.Add b0
            if b1 = 0uy then doneStr <- true
            else
                bs.Add b1
                if b2 = 0uy then doneStr <- true
                else
                    bs.Add b2
                    if b3 = 0uy then doneStr <- true
                    else bs.Add b3
        i <- i + 1
    System.Text.Encoding.UTF8.GetString(bs.ToArray()), i

let private scalarToIr = function
    | SBool -> Bool
    | SInt (_, true) -> I32
    | SInt (_, false) -> U32
    | SFloat _ -> F32
    | other -> fail (sprintf "expected scalar type, got %A" other)

let private tyToIrOpt (t: SpvTy) : Ty option =
    match t with
    | SBool -> Some (Scalar Bool)
    | SInt (_, true) -> Some (Scalar I32)
    | SInt (_, false) -> Some (Scalar U32)
    | SFloat _ -> Some (Scalar F32)
    | SVec (e, n) when n >= 2 && n <= 4 ->
        match e with
        | SBool -> Some (Vec (Bool, n))
        | SInt (_, true) -> Some (Vec (I32, n))
        | SInt (_, false) -> Some (Vec (U32, n))
        | SFloat _ -> Some (Vec (F32, n))
        | _ -> Option.None
    | _ -> Option.None

let private tyToIr (t: SpvTy) : Ty =
    match tyToIrOpt t with
    | Some ir -> ir
    | Option.None -> fail (sprintf "type %A cannot be lowered directly to Gpu.Ir.Ty" t)

let private irTyScalar = function
    | Scalar s | Vec (s, _) -> s
    | Ptr _ -> U32

let private irTyWidth = function
    | Scalar _ -> 1
    | Vec (_, n) -> n
    | Ptr _ -> 1

let private irTyBytes = function
    | Scalar _ -> 4
    | Vec (_, n) -> n * 4
    | Ptr _ -> 4

let private alignUp (v: int) (a: int) =
    if a <= 1 then v else ((v + a - 1) / a) * a

// --- Module parser ----------------------------------------------------------

type private ParsedModule = {
    GlslExtId: uint32 option
    EntryPoints: EntryPointInfo list
    LocalSizes: Dictionary<uint32, int * int * int>
    Names: Dictionary<uint32, string>
    MemberNames: Dictionary<uint32 * uint32, string>
    Decorations: Dictionary<uint32, List<uint32 * uint32[]>>
    MemberDecorations: Dictionary<uint32 * uint32, List<uint32 * uint32[]>>
    Types: Dictionary<uint32, SpvTy>
    Consts: Dictionary<uint32, SpvConst>
    GlobalVars: List<uint32 * uint32 * uint32 * uint32 option> // (ptrTyId, varId, sc, initIdOpt)
    Funcs: Dictionary<uint32, FuncInfo>
}

let private parseModule (words: uint32[]) : ParsedModule =
    if words.Length < 5 then
        fail (sprintf "SPIR-V binary too short (%d words)" words.Length)
    if words.[0] <> SpvMagic then
        fail (sprintf "invalid SPIR-V magic 0x%08x (expected 0x%08x)" words.[0] SpvMagic)
    let version = words.[1]
    let major = (version >>> 16) &&& 0xFFu
    let minor = (version >>> 8) &&& 0xFFu
    if major <> 1u || minor > 5u then
        fail (sprintf "unsupported SPIR-V version %u.%u (supported: 1.0–1.5)" major minor)

    let instrs = List<RawInstr>()
    let mutable off = 5
    while off < words.Length do
        let hdr = words.[off]
        let wc = int (hdr >>> 16)
        let op = hdr &&& 0xFFFFu
        if wc < 1 then
            fail (sprintf "invalid wordCount 0 at word %d" off)
        if off + wc > words.Length then
            fail (sprintf "instruction opcode %u at word %d overruns buffer (wc=%d, len=%d)" op off wc words.Length)
        let ops =
            if wc = 1 then [||]
            else Array.sub words (off + 1) (wc - 1)
        instrs.Add { Op = op; Ops = ops }
        off <- off + wc

    let mutable glslExtId = Option.None
    let entryPoints = List<EntryPointInfo>()
    let localSizes = Dictionary<uint32, int * int * int>()
    let names = Dictionary<uint32, string>()
    let memberNames = Dictionary<uint32 * uint32, string>()
    let decs = Dictionary<uint32, List<uint32 * uint32[]>>()
    let mDecs = Dictionary<uint32 * uint32, List<uint32 * uint32[]>>()
    let rawTypes = Dictionary<uint32, RawInstr>()
    let rawConsts = Dictionary<uint32, RawInstr>()
    let globalVars = List<uint32 * uint32 * uint32 * uint32 option>()
    let funcs = Dictionary<uint32, FuncInfo>()

    let addDec target d extra =
        match decs.TryGetValue target with
        | true, l -> l.Add(d, extra)
        | _ ->
            let l = List()
            l.Add(d, extra)
            decs.[target] <- l

    let addMDec sty midx d extra =
        let k = (sty, midx)
        match mDecs.TryGetValue k with
        | true, l -> l.Add(d, extra)
        | _ ->
            let l = List()
            l.Add(d, extra)
            mDecs.[k] <- l

    let mutable curFunc : FuncInfo option = Option.None
    let mutable curBlk : BasicBlock option = Option.None

    for ins in instrs do
        match curFunc with
        | Option.None ->
            match ins.Op with
            | op when op = OpCapability || op = OpMemoryModel || op = OpNop -> ()
            | op when op = OpExtInstImport && ins.Ops.Length >= 2 ->
                let s, _ = decodeString ins.Ops 1
                if s = "GLSL.std.450" then glslExtId <- Some ins.Ops.[0]
            | op when op = OpEntryPoint && ins.Ops.Length >= 3 ->
                let model = ins.Ops.[0]
                let fnId = ins.Ops.[1]
                let name, nextIdx = decodeString ins.Ops 2
                let iface = if nextIdx < ins.Ops.Length then Array.sub ins.Ops nextIdx (ins.Ops.Length - nextIdx) else [||]
                entryPoints.Add { ExecModel = model; FnId = fnId; Name = name; InterfaceIds = iface }
            | op when op = OpExecutionMode && ins.Ops.Length >= 2 ->
                let fnId = ins.Ops.[0]
                let mode = ins.Ops.[1]
                if mode = ExecModeLocalSize && ins.Ops.Length >= 5 then
                    localSizes.[fnId] <- (int ins.Ops.[2], int ins.Ops.[3], int ins.Ops.[4])
            | op when op = OpName && ins.Ops.Length >= 2 ->
                let s, _ = decodeString ins.Ops 1
                names.[ins.Ops.[0]] <- s
            | op when op = OpMemberName && ins.Ops.Length >= 3 ->
                let s, _ = decodeString ins.Ops 2
                memberNames.[(ins.Ops.[0], ins.Ops.[1])] <- s
            | op when op = OpDecorate && ins.Ops.Length >= 2 ->
                let extra = if ins.Ops.Length > 2 then Array.sub ins.Ops 2 (ins.Ops.Length - 2) else [||]
                addDec ins.Ops.[0] ins.Ops.[1] extra
            | op when op = OpMemberDecorate && ins.Ops.Length >= 3 ->
                let extra = if ins.Ops.Length > 3 then Array.sub ins.Ops 3 (ins.Ops.Length - 3) else [||]
                addMDec ins.Ops.[0] ins.Ops.[1] ins.Ops.[2] extra
            | op when op = OpTypeVoid || op = OpTypeBool || op = OpTypeInt || op = OpTypeFloat
                   || op = OpTypeVector || op = OpTypeMatrix || op = OpTypeImage || op = OpTypeSampler
                   || op = OpTypeSampledImage || op = OpTypeArray || op = OpTypeRuntimeArray
                   || op = OpTypeStruct || op = OpTypePointer || op = OpTypeFunction ->
                if ins.Ops.Length >= 1 then rawTypes.[ins.Ops.[0]] <- ins
            | op when op = OpConstantTrue || op = OpConstantFalse || op = OpConstant
                   || op = OpConstantComposite || op = OpConstantNull
                   || op = OpSpecConstantTrue || op = OpSpecConstantFalse
                   || op = OpSpecConstant || op = OpSpecConstantComposite || op = OpUndef ->
                if ins.Ops.Length >= 2 then rawConsts.[ins.Ops.[1]] <- ins
            | op when op = OpVariable && ins.Ops.Length >= 3 ->
                let initOpt = if ins.Ops.Length >= 4 then Some ins.Ops.[3] else Option.None
                globalVars.Add(ins.Ops.[0], ins.Ops.[1], ins.Ops.[2], initOpt)
            | op when op = OpFunction && ins.Ops.Length >= 4 ->
                let fi = { FnId = ins.Ops.[1]; EntryLabel = 0u; Blocks = Dictionary(); BlockOrder = List() }
                curFunc <- Some fi
                curBlk <- Option.None
            | _ -> ()
        | Some fi ->
            match ins.Op with
            | op when op = OpFunctionParameter -> ()
            | op when op = OpLabel && ins.Ops.Length >= 1 ->
                let lbl = ins.Ops.[0]
                if fi.BlockOrder.Count = 0 then
                    funcs.[fi.FnId] <- fi
                let blk = { LabelId = lbl; Instrs = []; MergeOp = Option.None; Term = Option.None }
                let fi' = if fi.EntryLabel = 0u then { fi with EntryLabel = lbl } else fi
                funcs.[fi'.FnId] <- fi'
                fi'.Blocks.[lbl] <- blk
                fi'.BlockOrder.Add lbl
                curFunc <- Some fi'
                curBlk <- Some blk
            | op when op = OpFunctionEnd ->
                funcs.[fi.FnId] <- fi
                curFunc <- Option.None
                curBlk <- Option.None
            | op when op = OpSelectionMerge || op = OpLoopMerge ->
                curBlk |> Option.iter (fun b -> b.MergeOp <- Some ins)
            | op when op = OpBranch || op = OpBranchConditional || op = OpSwitch
                   || op = OpReturn || op = OpKill || op = OpUnreachable || op = OpTerminateInvocation ->
                curBlk |> Option.iter (fun b -> b.Term <- Some ins)
            | _ ->
                match curBlk with
                | Some b ->
                    fi.Blocks.[b.LabelId] <- { b with Instrs = b.Instrs @ [ ins ] }
                    curBlk <- Some fi.Blocks.[b.LabelId]
                | Option.None -> ()

    // Resolve types & constants lazily (handles forward pointer references in structs)
    let types = Dictionary<uint32, SpvTy>()
    let consts = Dictionary<uint32, SpvConst>()

    let rec resolveConst (cid: uint32) : SpvConst =
        match consts.TryGetValue cid with
        | true, c -> c
        | _ ->
            match rawConsts.TryGetValue cid with
            | false, _ -> fail (sprintf "unknown constant %%%u" cid)
            | true, ins ->
                let c =
                    match ins.Op with
                    | op when op = OpConstantTrue || op = OpSpecConstantTrue -> CTrue
                    | op when op = OpConstantFalse || op = OpSpecConstantFalse -> CFalse
                    | op when op = OpConstantNull || op = OpUndef -> CNull
                    | op when op = OpConstant || op = OpSpecConstant ->
                        let ty = resolveTy ins.Ops.[0]
                        let bits = if ins.Ops.Length >= 3 then ins.Ops.[2] else 0u
                        match ty with
                        | SFloat _ -> CFloat bits
                        | SInt (_, s) -> CInt(bits, s)
                        | SBool -> if bits <> 0u then CTrue else CFalse
                        | _ -> CInt(bits, false)
                    | op when op = OpConstantComposite || op = OpSpecConstantComposite ->
                        let ms = if ins.Ops.Length > 2 then Array.sub ins.Ops 2 (ins.Ops.Length - 2) else [||]
                        CComp ms
                    | _ -> CNull
                consts.[cid] <- c
                c

    and evalConstU32 (cid: uint32) : uint32 =
        match resolveConst cid with
        | CInt (b, _) -> b
        | CNull -> 0u
        | CTrue -> 1u
        | CFalse -> 0u
        | other -> fail (sprintf "expected integer constant %%%u, got %A" cid other)

    and resolveTy (tid: uint32) : SpvTy =
        match types.TryGetValue tid with
        | true, t -> t
        | _ ->
            match rawTypes.TryGetValue tid with
            | false, _ -> fail (sprintf "unknown type %%%u" tid)
            | true, ins ->
                let t =
                    match ins.Op with
                    | op when op = OpTypeVoid -> SVoid
                    | op when op = OpTypeBool -> SBool
                    | op when op = OpTypeInt -> SInt(int ins.Ops.[1], ins.Ops.[2] <> 0u)
                    | op when op = OpTypeFloat -> SFloat(int ins.Ops.[1])
                    | op when op = OpTypeVector -> SVec(resolveTy ins.Ops.[1], int ins.Ops.[2])
                    | op when op = OpTypeMatrix -> SMat(resolveTy ins.Ops.[1], int ins.Ops.[2])
                    | op when op = OpTypeImage ->
                        let sampledTy = resolveTy ins.Ops.[1]
                        let dim = ins.Ops.[2]
                        let sampled = if ins.Ops.Length >= 7 then ins.Ops.[6] else 1u
                        SImage(sampledTy, dim, sampled)
                    | op when op = OpTypeSampler -> SSampler
                    | op when op = OpTypeSampledImage -> SSampledImage(resolveTy ins.Ops.[1])
                    | op when op = OpTypeArray -> SArray(resolveTy ins.Ops.[1], int (evalConstU32 ins.Ops.[2]))
                    | op when op = OpTypeRuntimeArray -> SRuntimeArray(resolveTy ins.Ops.[1])
                    | op when op = OpTypeStruct ->
                        let members =
                            if ins.Ops.Length > 1 then
                                Array.init (ins.Ops.Length - 1) (fun i -> resolveTy ins.Ops.[i + 1])
                            else [||]
                        SStruct(tid, members)
                    | op when op = OpTypePointer -> SPtr(ins.Ops.[1], resolveTy ins.Ops.[2])
                    | op when op = OpTypeFunction ->
                        let ret = resolveTy ins.Ops.[1]
                        let ps =
                            if ins.Ops.Length > 2 then
                                Array.init (ins.Ops.Length - 2) (fun i -> resolveTy ins.Ops.[i + 2])
                            else [||]
                        SFunc(ret, ps)
                    | op -> fail (sprintf "unsupported type opcode %u" op)
                types.[tid] <- t
                t

    // Resolve all types and constants eagerly now
    for kv in rawTypes do resolveTy kv.Key |> ignore
    for kv in rawConsts do resolveConst kv.Key |> ignore

    {
        GlslExtId = glslExtId
        EntryPoints = List.ofSeq entryPoints
        LocalSizes = localSizes
        Names = names
        MemberNames = memberNames
        Decorations = decs
        MemberDecorations = mDecs
        Types = types
        Consts = consts
        GlobalVars = globalVars
        Funcs = funcs
    }

// --- Entry point lowering ---------------------------------------------------

let private decodeEntryPoint (pm: ParsedModule) (ep: EntryPointInfo) : Kernel =
    let stage =
        match ep.ExecModel with
        | m when m = ExecVertex -> Stage.Vertex
        | m when m = ExecFragment -> Stage.Fragment
        | m when m = ExecGLCompute ->
            match pm.LocalSizes.TryGetValue ep.FnId with
            | true, sz -> Stage.Compute sz
            | _ -> Stage.Compute (1, 1, 1)
        | other -> fail (sprintf "unsupported execution model %u" other)

    let fn =
        match pm.Funcs.TryGetValue ep.FnId with
        | true, f -> f
        | _ -> fail (sprintf "entry point function %%%u not found" ep.FnId)

    let getDec target decId =
        match pm.Decorations.TryGetValue target with
        | true, ls ->
            ls |> Seq.tryPick (fun (d, extra) -> if d = decId then Some extra else Option.None)
        | _ -> Option.None

    let hasDec target decId = (getDec target decId).IsSome

    let getMDec sty midx decId =
        match pm.MemberDecorations.TryGetValue((sty, uint32 midx)) with
        | true, ls ->
            ls |> Seq.tryPick (fun (d, extra) -> if d = decId then Some extra else Option.None)
        | _ -> Option.None

    let getIntDec target decId defaultVal =
        match getDec target decId with
        | Some e when e.Length >= 1 -> int e.[0]
        | _ -> defaultVal

    let getName id fallback =
        match pm.Names.TryGetValue id with
        | true, s when s <> "" -> s
        | _ -> fallback

    let rec spvTySize (t: SpvTy) : int =
        match t with
        | SVoid -> 0
        | SBool | SInt _ | SFloat _ -> 4
        | SVec (_, n) -> n * 4
        | SMat (col, cols) -> cols * (alignUp (spvTySize col) 16)
        | SArray (elem, len) -> len * (spvTySize elem)
        | SStruct (tid, members) ->
            let mutable maxEnd = 0
            for i in 0 .. members.Length - 1 do
                let off =
                    match getMDec tid i DecOffset with
                    | Some e when e.Length >= 1 -> int e.[0]
                    | _ -> maxEnd
                let endOff = off + spvTySize members.[i]
                if endOff > maxEnd then maxEnd <- endOff
            maxEnd
        | _ -> 4

    let getArrayStride (arrTypeId: uint32) (elemTy: SpvTy) : int =
        match getDec arrTypeId DecArrayStride with
        | Some e when e.Length >= 1 -> int e.[0]
        | _ -> spvTySize elemTy

    // Track raw array type IDs for stride lookup
    let rawArrayTypeId (spvTy: SpvTy) (ptrTyIdOpt: uint32 option) = Option.None

    // IR emission state
    let mutable nextId = 0
    let fresh () = let i = nextId in nextId <- nextId + 1; i

    let topDecls = List<Instr>()          // AllocLocal + initializers placed at entry start
    let mutable curOut = List<Instr>()
    let emit ins = curOut.Add ins
    let emitConst (t: Ty) (c: Const) =
        let v = fresh ()
        emit (Instr.Const(v, t, c))
        v
    let emitF32 f = emitConst (Scalar F32) (CF32 f)
    let emitI32 i = emitConst (Scalar I32) (CI32 i)
    let emitU32 u = emitConst (Scalar U32) (CU32 u)
    let emitBool b = emitConst (Scalar Bool) (CBool b)

    let withBlock (f: unit -> unit) : Block =
        let prev = curOut
        let next = List<Instr>()
        curOut <- next
        f ()
        curOut <- prev
        { Instrs = List.ofSeq next }

    let inputDecls = List<InputDecl>()
    let outputDecls = List<OutputDecl>()
    let uniformDecls = List<UniformDecl>()
    let bufferDecls = List<BufferDecl>()
    let textureDecls = List<TextureDecl>()
    let seenUniforms = HashSet<int * int>()
    let seenBuffers = HashSet<int>()
    let seenTextures = HashSet<int>()
    let mutable sharedBytes = 0

    let vals = Dictionary<uint32, LowerVal>()
    let arrayStrides = Dictionary<uint32, int>()

    // Capture ArrayStride decorations keyed by the SpvTy? No, store by typeId when walking structs/pointers!
    let ptrTypeIds = Dictionary<uint32, uint32>() // varId -> ptrTyId

    // Register global variables
    for (ptrTyId, varId, sc, initOpt) in pm.GlobalVars do
        ptrTypeIds.[varId] <- ptrTyId
        let pointee =
            match pm.Types.[ptrTyId] with
            | SPtr (_, p) -> p
            | other -> other
        match sc with
        | c when c = SCInput ->
            match getDec varId DecBuiltIn with
            | Some extra when extra.Length >= 1 ->
                vals.[varId] <- VPtr (PBuiltinIn(extra.[0], Option.None))
            | _ ->
                match pointee with
                | SStruct (sty, _) ->
                    vals.[varId] <- VPtr (PBuiltinIn(BuiltInPosition, Option.None))
                | _ ->
                    let loc = getIntDec varId DecLocation 0
                    let irTy = tyToIr pointee
                    if not (inputDecls |> Seq.exists (fun d -> d.Index = loc)) then
                        inputDecls.Add { Index = loc; Ty = irTy; Name = getName varId (sprintf "in_%d" loc) }
                    vals.[varId] <- VPtr (PInput(loc, irTy, Option.None))

        | c when c = SCOutput ->
            match getDec varId DecBuiltIn with
            | Some extra when extra.Length >= 1 ->
                vals.[varId] <- VPtr (PBuiltinOut extra.[0])
            | _ ->
                match pointee with
                | SStruct (sty, members) ->
                    // Check for gl_PerVertex with BuiltIn Position
                    let hasPos =
                        [ 0 .. members.Length - 1 ]
                        |> List.exists (fun i ->
                            match getMDec sty i DecBuiltIn with
                            | Some e when e.Length >= 1 && e.[0] = BuiltInPosition -> true
                            | _ -> false)
                    if hasPos then
                        vals.[varId] <- VPtr (PBuiltinOut BuiltInPosition)
                    else
                        let loc = getIntDec varId DecLocation 0
                        let irTy = tyToIr members.[0]
                        if not (outputDecls |> Seq.exists (fun d -> d.Index = loc)) then
                            outputDecls.Add { Index = loc; Ty = irTy; Name = getName varId (sprintf "out_%d" loc) }
                        vals.[varId] <- VPtr (POutput(loc, irTy, Option.None))
                | _ ->
                    let loc = getIntDec varId DecLocation 0
                    let irTy = tyToIr pointee
                    if not (outputDecls |> Seq.exists (fun d -> d.Index = loc)) then
                        outputDecls.Add { Index = loc; Ty = irTy; Name = getName varId (sprintf "out_%d" loc) }
                    vals.[varId] <- VPtr (POutput(loc, irTy, Option.None))

        | c when c = SCUniform || c = SCStorageBuffer ->
            let set = getIntDec varId DecDescriptorSet 0
            let binding = getIntDec varId DecBinding 0
            let isSsbo =
                c = SCStorageBuffer
                || (match pointee with
                    | SStruct (sty, members) ->
                        hasDec sty DecBufferBlock
                        || (members |> Array.exists (function SRuntimeArray _ -> true | _ -> false))
                    | SRuntimeArray _ -> true
                    | _ -> false)
            if isSsbo then
                let elemIrTy =
                    match pointee with
                    | SStruct (_, members) when members.Length > 0 ->
                        match members.[0] with
                        | SRuntimeArray el ->
                            match tyToIrOpt el with Some t -> t | Option.None -> Scalar U32
                        | SArray (el, _) ->
                            match tyToIrOpt el with Some t -> t | Option.None -> Scalar U32
                        | el ->
                            match tyToIrOpt el with Some t -> t | Option.None -> Scalar U32
                    | SRuntimeArray el -> match tyToIrOpt el with Some t -> t | Option.None -> Scalar U32
                    | _ -> Scalar U32
                if seenBuffers.Add binding then
                    bufferDecls.Add { Binding = binding; ElementTy = elemIrTy; Name = getName varId (sprintf "buf_%d" binding) }
                let z0 = fresh ()
                topDecls.Add(Instr.Const(z0, Scalar U32, CU32 0u))
                vals.[varId] <- VPtr (PBuffer(binding, elemIrTy, z0, Some 0, pointee))
            else
                if seenUniforms.Add(set, binding) then
                    uniformDecls.Add { Set = set; Binding = binding; Ty = Vec(U32, 4); Name = getName varId (sprintf "ubo_%d_%d" set binding) }
                let z0 = fresh ()
                topDecls.Add(Instr.Const(z0, Scalar U32, CU32 0u))
                vals.[varId] <- VPtr (PUniform(set, binding, z0, Some 0, pointee))

        | c when c = SCUniformConstant ->
            let binding = getIntDec varId DecBinding 0
            match pointee with
            | SSampledImage _ ->
                if seenTextures.Add binding then
                    textureDecls.Add { Binding = binding; Name = getName varId (sprintf "tex_%d" binding) }
                vals.[varId] <- VImgRef(binding, false)
            | SImage _ ->
                if seenTextures.Add binding then
                    textureDecls.Add { Binding = binding; Name = getName varId (sprintf "img_%d" binding) }
                vals.[varId] <- VImgRef(binding, true)
            | SSampler ->
                vals.[varId] <- VSampRef binding
            | _ -> ()

        | c when c = SCWorkgroup ->
            let byteSz = max 4 (spvTySize pointee)
            let baseOff = alignUp sharedBytes 4
            sharedBytes <- baseOff + byteSz
            let z0 = fresh ()
            topDecls.Add(Instr.Const(z0, Scalar U32, CU32 (uint32 baseOff)))
            vals.[varId] <- VPtr (PShared(baseOff, z0, Some baseOff, pointee))

        | c when c = SCPrivate ->
            // Allocate as function-scope local in entry block
            let rec allocLocalTarget (t: SpvTy) : LocalTarget =
                match t with
                | SBool | SInt _ | SFloat _ | SVec _ ->
                    let irTy = tyToIr t
                    let s = fresh ()
                    topDecls.Add(Instr.AllocLocal(s, irTy))
                    LScalar(s, irTy)
                | SMat (SVec (el, rows), cols) ->
                    let colTy = Vec(scalarToIr el, rows)
                    let colsArr = Array.init cols (fun _ ->
                        let s = fresh ()
                        topDecls.Add(Instr.AllocLocal(s, colTy))
                        s)
                    LMat(colsArr, cols, rows)
                | SArray (el, len) ->
                    let eTy = tyToIr el
                    let arr = Array.init len (fun _ ->
                        let s = fresh ()
                        topDecls.Add(Instr.AllocLocal(s, eTy))
                        s)
                    LArr(arr, eTy)
                | SStruct (tid, members) ->
                    LStruct(members |> Array.map allocLocalTarget, tid)
                | other -> fail (sprintf "unsupported private variable type %A" other)
            vals.[varId] <- VPtr (PLocal(allocLocalTarget pointee, []))

        | _ -> ()

    // Helper: emit a SPIR-V constant into current block
    let rec emitSpvConst (cid: uint32) (ty: SpvTy) : LowerVal =
        let rec emitZero = function
            | SBool -> VScalar(emitBool false, Scalar Bool)
            | SInt (_, true) -> VScalar(emitI32 0, Scalar I32)
            | SInt (_, false) -> VScalar(emitU32 0u, Scalar U32)
            | SFloat _ -> VScalar(emitF32 0.0f, Scalar F32)
            | SVec (e, n) ->
                let s = scalarToIr e
                let z =
                    match s with
                    | F32 -> CF32 0.0f | I32 -> CI32 0 | U32 -> CU32 0u | Bool -> CBool false
                VScalar(emitConst (Vec(s, n)) (CVec (List.replicate n z)), Vec(s, n))
            | SMat (SVec (e, rows), cols) ->
                let colTy = Vec(scalarToIr e, rows)
                let colArr = Array.init cols (fun _ ->
                    emitConst colTy (CVec (List.replicate rows (CF32 0.0f))))
                VMat(colArr, cols, rows)
            | SArray (el, len) ->
                let eTy = tyToIr el
                let z =
                    match irTyScalar eTy with
                    | F32 -> CF32 0.0f | I32 -> CI32 0 | U32 -> CU32 0u | Bool -> CBool false
                let arr = Array.init len (fun _ ->
                    match eTy with
                    | Scalar _ -> emitConst eTy z
                    | Vec (_, n) -> emitConst eTy (CVec (List.replicate n z))
                    | _ -> emitI32 0)
                VArr(arr, eTy)
            | SStruct (tid, members) ->
                VStruct(members |> Array.map emitZero, tid)
            | other -> fail (sprintf "unsupported zero constant type %A" other)

        match pm.Consts.TryGetValue cid with
        | false, _ -> emitZero ty
        | true, sc ->
            match sc, ty with
            | CNull, _ -> emitZero ty
            | CTrue, _ -> VScalar(emitBool true, Scalar Bool)
            | CFalse, _ -> VScalar(emitBool false, Scalar Bool)
            | CInt (b, true), _ -> VScalar(emitI32 (int32 b), Scalar I32)
            | CInt (b, false), _ -> VScalar(emitU32 b, Scalar U32)
            | CFloat b, _ -> VScalar(emitF32 (BitConverter.UInt32BitsToSingle b), Scalar F32)
            | CComp members, SVec (e, n) ->
                let s = scalarToIr e
                let cs =
                    members |> Array.toList |> List.map (fun mid ->
                        match pm.Consts.[mid] with
                        | CTrue -> CBool true
                        | CFalse -> CBool false
                        | CInt (b, true) -> CI32 (int32 b)
                        | CInt (b, false) -> CU32 b
                        | CFloat b -> CF32 (BitConverter.UInt32BitsToSingle b)
                        | CNull ->
                            match s with
                            | F32 -> CF32 0.0f | I32 -> CI32 0 | U32 -> CU32 0u | Bool -> CBool false
                        | _ -> fail "invalid vector constant member")
                VScalar(emitConst (Vec(s, n)) (CVec cs), Vec(s, n))
            | CComp members, SMat (colTy, cols) ->
                let rows = match colTy with SVec (_, r) -> r | _ -> 4
                let colVals = members |> Array.map (fun mid ->
                    match emitSpvConst mid colTy with
                    | VScalar (v, _) -> v
                    | _ -> fail "invalid matrix constant column")
                VMat(colVals, cols, rows)
            | CComp members, SArray (elTy, _) ->
                let eIr = tyToIr elTy
                let elVals = members |> Array.map (fun mid ->
                    match emitSpvConst mid elTy with
                    | VScalar (v, _) -> v
                    | _ -> fail "invalid array constant element")
                VArr(elVals, eIr)
            | CComp members, SStruct (tid, mTys) ->
                let fVals = Array.init members.Length (fun i -> emitSpvConst members.[i] mTys.[i])
                VStruct(fVals, tid)
            | _ -> emitZero ty

    let getVal (id: uint32) : LowerVal =
        match vals.TryGetValue id with
        | true, v -> v
        | _ ->
            match pm.Consts.TryGetValue id with
            | true, c ->
                let ty =
                    match c with
                    | CTrue | CFalse -> SBool
                    | CInt (_, s) -> SInt(32, s)
                    | CFloat _ -> SFloat 32
                    | _ -> fail (sprintf "composite constant %%%u needs type context" id)
                emitSpvConst id ty
            | _ -> fail (sprintf "undefined SPIR-V value %%%u" id)

    let getValTyped (id: uint32) (ty: SpvTy) : LowerVal =
        match vals.TryGetValue id with
        | true, v -> v
        | _ ->
            if pm.Consts.ContainsKey id then
                emitSpvConst id ty
            else fail (sprintf "undefined SPIR-V value %%%u" id)

    let getScalarId (id: uint32) : ValueId * Ty =
        match getVal id with
        | VScalar (v, t) -> v, t
        | other -> fail (sprintf "expected scalar/vector value for %%%u, got %A" id other)

    let getScalarIdTyped (id: uint32) (ty: SpvTy) : ValueId * Ty =
        match getValTyped id ty with
        | VScalar (v, t) -> v, t
        | other -> fail (sprintf "expected scalar/vector value for %%%u, got %A" id other)

    let getConstIntOpt (id: uint32) : int option =
        match pm.Consts.TryGetValue id with
        | true, CInt (b, true) -> Some (int (int32 b))
        | true, CInt (b, false) -> Some (int b)
        | true, CNull -> Some 0
        | _ -> Option.None

    let coerceScalarTy (v: ValueId) (actualTy: Ty) (expectedTy: Ty) : ValueId =
        if actualTy = expectedTy then v
        else
            match actualTy, expectedTy with
            | Scalar I32, Scalar U32 ->
                let f = fresh ()
                emit (Instr.Un(f, Scalar F32, UnOp.BitcastIToF, v))
                let u = fresh ()
                emit (Instr.Un(u, Scalar U32, UnOp.BitcastFToU, f))
                u
            | Scalar U32, Scalar I32 ->
                let f = fresh ()
                emit (Instr.Un(f, Scalar F32, UnOp.BitcastUToF, v))
                let i = fresh ()
                emit (Instr.Un(i, Scalar I32, UnOp.BitcastFToI, f))
                i
            | Scalar F32, Scalar I32 ->
                let r = fresh () in emit (Instr.Un(r, Scalar I32, UnOp.BitcastFToI, v)); r
            | Scalar F32, Scalar U32 ->
                let r = fresh () in emit (Instr.Un(r, Scalar U32, UnOp.BitcastFToU, v)); r
            | Scalar I32, Scalar F32 ->
                let r = fresh () in emit (Instr.Un(r, Scalar F32, UnOp.BitcastIToF, v)); r
            | Scalar U32, Scalar F32 ->
                let r = fresh () in emit (Instr.Un(r, Scalar F32, UnOp.BitcastUToF, v)); r
            | _ -> v

    let toU32Id (id: uint32) : ValueId =
        let v, t = getScalarId id
        coerceScalarTy v t (Scalar U32)

    let emitAddOff (baseOff: ValueId) (baseConst: int option) (delta: ValueId) (deltaConst: int option) : ValueId * int option =
        match baseConst, deltaConst with
        | Some b, Some d ->
            let sum = b + d
            emitU32 (uint32 sum), Some sum
        | Some 0, Option.None -> delta, Option.None
        | Option.None, Some 0 -> baseOff, Option.None
        | _ ->
            let r = fresh ()
            emit (Instr.Bin(r, Scalar U32, BinOp.Add, baseOff, delta))
            r, Option.None

    let emitMulConstU32 (idxId: ValueId) (idxConst: int option) (stride: int) : ValueId * int option =
        match idxConst with
        | Some i ->
            let p = i * stride
            emitU32 (uint32 p), Some p
        | Option.None ->
            if stride = 1 then idxId, Option.None
            else
                let st = emitU32 (uint32 stride)
                let r = fresh ()
                emit (Instr.Bin(r, Scalar U32, BinOp.Mul, idxId, st))
                r, Option.None

    let rec allocLocalTargetIn (t: SpvTy) : LocalTarget =
        match t with
        | SBool | SInt _ | SFloat _ | SVec _ ->
            let irTy = tyToIr t
            let s = fresh ()
            topDecls.Add(Instr.AllocLocal(s, irTy))
            LScalar(s, irTy)
        | SMat (SVec (el, rows), cols) ->
            let colTy = Vec(scalarToIr el, rows)
            let colsArr = Array.init cols (fun _ ->
                let s = fresh ()
                topDecls.Add(Instr.AllocLocal(s, colTy))
                s)
            LMat(colsArr, cols, rows)
        | SArray (el, len) ->
            let eTy = tyToIr el
            let arr = Array.init len (fun _ ->
                let s = fresh ()
                topDecls.Add(Instr.AllocLocal(s, eTy))
                s)
            LArr(arr, eTy)
        | SStruct (tid, members) ->
            LStruct(members |> Array.map allocLocalTargetIn, tid)
        | other -> fail (sprintf "unsupported local variable type %A" other)

    let rec loadFromLocal (lt: LocalTarget) (subPath: int list) : LowerVal =
        match lt, subPath with
        | LScalar (s, ty), [] ->
            let r = fresh ()
            emit (Instr.LoadLocal(r, ty, s))
            VScalar(r, ty)
        | LScalar (s, ty), [ comp ] ->
            let r = fresh ()
            emit (Instr.LoadLocal(r, ty, s))
            let scTy = Scalar (irTyScalar ty)
            let e = fresh ()
            emit (Instr.Extract(e, scTy, r, comp))
            VScalar(e, scTy)
        | LMat (cols, nCols, rows), [] ->
            let colTy = Vec(F32, rows)
            let loaded = cols |> Array.map (fun s ->
                let r = fresh ()
                emit (Instr.LoadLocal(r, colTy, s))
                r)
            VMat(loaded, nCols, rows)
        | LMat (cols, _, rows), [ c ] ->
            let colTy = Vec(F32, rows)
            let r = fresh ()
            emit (Instr.LoadLocal(r, colTy, cols.[c]))
            VScalar(r, colTy)
        | LMat (cols, _, rows), [ c; row ] ->
            let colTy = Vec(F32, rows)
            let r = fresh ()
            emit (Instr.LoadLocal(r, colTy, cols.[c]))
            let e = fresh ()
            emit (Instr.Extract(e, Scalar F32, r, row))
            VScalar(e, Scalar F32)
        | LArr (els, eTy), [] ->
            let loaded = els |> Array.map (fun s ->
                let r = fresh ()
                emit (Instr.LoadLocal(r, eTy, s))
                r)
            VArr(loaded, eTy)
        | LArr (els, eTy), idx :: rest ->
            loadFromLocal (LScalar(els.[idx], eTy)) rest
        | LStruct (fs, tid), [] ->
            VStruct(fs |> Array.map (fun f -> loadFromLocal f []), tid)
        | LStruct (fs, _), idx :: rest ->
            loadFromLocal fs.[idx] rest
        | _ -> fail (sprintf "invalid local access path %A" subPath)

    let rec storeToLocal (lt: LocalTarget) (subPath: int list) (v: LowerVal) : unit =
        match lt, subPath, v with
        | LScalar (s, ty), [], VScalar (vid, vty) ->
            let cv = coerceScalarTy vid vty ty
            emit (Instr.StoreLocal(s, cv))
        | LScalar (s, ty), [ comp ], VScalar (vid, _) ->
            let old = fresh ()
            emit (Instr.LoadLocal(old, ty, s))
            let upd = fresh ()
            emit (Instr.Insert(upd, ty, old, comp, vid))
            emit (Instr.StoreLocal(s, upd))
        | LMat (cols, _, _), [], VMat (cVals, _, _) ->
            for i in 0 .. cols.Length - 1 do
                emit (Instr.StoreLocal(cols.[i], cVals.[i]))
        | LMat (cols, _, _), [ c ], VScalar (vid, _) ->
            emit (Instr.StoreLocal(cols.[c], vid))
        | LMat (cols, _, rows), [ c; row ], VScalar (vid, _) ->
            let colTy = Vec(F32, rows)
            let old = fresh ()
            emit (Instr.LoadLocal(old, colTy, cols.[c]))
            let upd = fresh ()
            emit (Instr.Insert(upd, colTy, old, row, vid))
            emit (Instr.StoreLocal(cols.[c], upd))
        | LArr (els, eTy), [], VArr (eVals, _) ->
            for i in 0 .. els.Length - 1 do
                emit (Instr.StoreLocal(els.[i], eVals.[i]))
        | LArr (els, eTy), idx :: rest, _ ->
            storeToLocal (LScalar(els.[idx], eTy)) rest v
        | LStruct (fs, _), [], VStruct (fVals, _) ->
            for i in 0 .. fs.Length - 1 do
                storeToLocal fs.[i] [] fVals.[i]
        | LStruct (fs, _), idx :: rest, _ ->
            storeToLocal fs.[idx] rest v
        | _ -> fail (sprintf "invalid local store path %A" subPath)

    // Builtin loads
    let emitLoadBuiltin (btn: uint32) (comp: int option) (expectedTy: SpvTy) : LowerVal =
        let loadVec3Comp xBtn yBtn zBtn c =
            let b = match c with 0 -> xBtn | 1 -> yBtn | _ -> zBtn
            let r = fresh ()
            emit (Instr.LoadBuiltin(r, Scalar U32, b))
            VScalar(r, Scalar U32)
        let loadVec3 xBtn yBtn zBtn =
            let x = fresh () in emit (Instr.LoadBuiltin(x, Scalar U32, xBtn))
            let y = fresh () in emit (Instr.LoadBuiltin(y, Scalar U32, yBtn))
            let z = fresh () in emit (Instr.LoadBuiltin(z, Scalar U32, zBtn))
            let v = fresh () in emit (Instr.Compose(v, Vec(U32, 3), [ x; y; z ]))
            VScalar(v, Vec(U32, 3))
        match btn, comp with
        | b, Some c when b = BuiltInLocalInvocationId ->
            loadVec3Comp Builtin.WorkitemIdX Builtin.WorkitemIdY Builtin.WorkitemIdZ c
        | b, Option.None when b = BuiltInLocalInvocationId ->
            loadVec3 Builtin.WorkitemIdX Builtin.WorkitemIdY Builtin.WorkitemIdZ
        | b, Some c when b = BuiltInWorkgroupId ->
            loadVec3Comp Builtin.WorkgroupIdX Builtin.WorkgroupIdY Builtin.WorkgroupIdZ c
        | b, Option.None when b = BuiltInWorkgroupId ->
            loadVec3 Builtin.WorkgroupIdX Builtin.WorkgroupIdY Builtin.WorkgroupIdZ
        | b, Some c when b = BuiltInGlobalInvocationId ->
            loadVec3Comp Builtin.GlobalInvocationIdX Builtin.GlobalInvocationIdY Builtin.GlobalInvocationIdZ c
        | b, Option.None when b = BuiltInGlobalInvocationId ->
            loadVec3 Builtin.GlobalInvocationIdX Builtin.GlobalInvocationIdY Builtin.GlobalInvocationIdZ
        | b, Some c when b = BuiltInNumWorkgroups ->
            loadVec3Comp Builtin.NumWorkgroupsX Builtin.NumWorkgroupsY Builtin.NumWorkgroupsZ c
        | b, Option.None when b = BuiltInNumWorkgroups ->
            loadVec3 Builtin.NumWorkgroupsX Builtin.NumWorkgroupsY Builtin.NumWorkgroupsZ
        | b, _ when b = BuiltInVertexIndex ->
            let r = fresh ()
            let irTy = tyToIr expectedTy
            emit (Instr.LoadBuiltin(r, irTy, Builtin.VertexIndex))
            VScalar(r, irTy)
        | b, _ when b = BuiltInInstanceIndex ->
            let r = fresh ()
            let irTy = tyToIr expectedTy
            emit (Instr.LoadBuiltin(r, irTy, Builtin.InstanceIndex))
            VScalar(r, irTy)
        | b, Some c when b = BuiltInFragCoord ->
            let fc = fresh ()
            emit (Instr.LoadBuiltin(fc, Vec(F32, 4), Builtin.FragCoord))
            let r = fresh ()
            emit (Instr.Extract(r, Scalar F32, fc, c))
            VScalar(r, Scalar F32)
        | b, Option.None when b = BuiltInFragCoord ->
            let fc = fresh ()
            emit (Instr.LoadBuiltin(fc, Vec(F32, 4), Builtin.FragCoord))
            VScalar(fc, Vec(F32, 4))
        | b, _ when b = BuiltInFrontFacing ->
            let ff = fresh ()
            emit (Instr.LoadBuiltin(ff, Scalar Bool, Builtin.FrontFacing))
            VScalar(ff, Scalar Bool)
        | other, _ -> fail (sprintf "unsupported BuiltIn load %u" other)

    let rec loadMemoryAt (kind: int) (setOrBinding: int * int) (offId: ValueId) (offConst: int option) (spvTy: SpvTy) : LowerVal =
        let emitLoad (irTy: Ty) (oId: ValueId) =
            let r = fresh ()
            match kind with
            | 0 -> emit (Instr.LoadUniformOffset(r, irTy, fst setOrBinding, snd setOrBinding, oId))
            | 1 -> emit (Instr.LoadBuffer(r, irTy, snd setOrBinding, oId))
            | _ -> emit (Instr.LoadShared(r, irTy, oId))
            r
        match spvTy with
        | SBool | SInt _ | SFloat _ | SVec _ ->
            let irTy = tyToIr spvTy
            VScalar(emitLoad irTy offId, irTy)
        | SMat (SVec (el, rows), cols) ->
            let colTy = Vec(scalarToIr el, rows)
            let loaded = Array.init cols (fun c ->
                let cOff, _ = emitAddOff offId offConst (emitU32 (uint32 (c * 16))) (Some (c * 16))
                emitLoad colTy cOff)
            VMat(loaded, cols, rows)
        | SArray (el, len) ->
            let stride = spvTySize el
            let eTy = tyToIr el
            let loaded = Array.init len (fun i ->
                let iOff, _ = emitAddOff offId offConst (emitU32 (uint32 (i * stride))) (Some (i * stride))
                emitLoad eTy iOff)
            VArr(loaded, eTy)
        | SStruct (tid, members) ->
            let mutable cur = 0
            let fVals = Array.init members.Length (fun i ->
                let mOff =
                    match getMDec tid i DecOffset with
                    | Some e when e.Length >= 1 -> int e.[0]
                    | _ -> cur
                cur <- mOff + spvTySize members.[i]
                let fOff, fC = emitAddOff offId offConst (emitU32 (uint32 mOff)) (Some mOff)
                loadMemoryAt kind setOrBinding fOff fC members.[i])
            VStruct(fVals, tid)
        | other -> fail (sprintf "unsupported memory load type %A" other)

    // Pre-scan OpPhi instructions across the function so we can allocate local
    // slots once and emit edge stores before branches.
    let phiDefs = Dictionary<uint32, List<uint32 * Ty * ValueId * (uint32 * uint32)[]>>() // blockLbl -> list of (resId, irTy, slotId, (valId, predLbl)[])
    let phiEdgeStores = Dictionary<uint32 * uint32, List<ValueId * Ty * uint32>>()          // (predLbl, targetLbl) -> list of (slotId, irTy, valId)
    for lbl in fn.BlockOrder do
        let blk = fn.Blocks.[lbl]
        for ins in blk.Instrs do
            if ins.Op = OpPhi && ins.Ops.Length >= 2 then
                let resTy = pm.Types.[ins.Ops.[0]]
                let resId = ins.Ops.[1]
                let irTy = tyToIr resTy
                let slot = fresh ()
                topDecls.Add(Instr.AllocLocal(slot, irTy))
                let pairs =
                    [| for i in 2 .. 2 .. ins.Ops.Length - 2 ->
                        let valId = ins.Ops.[i]
                        let predLbl = ins.Ops.[i + 1]
                        valId, predLbl |]
                match phiDefs.TryGetValue lbl with
                | true, l -> l.Add(resId, irTy, slot, pairs)
                | _ ->
                    let l = List()
                    l.Add(resId, irTy, slot, pairs)
                    phiDefs.[lbl] <- l
                for (valId, predLbl) in pairs do
                    let key = (predLbl, lbl)
                    match phiEdgeStores.TryGetValue key with
                    | true, l -> l.Add(slot, irTy, valId)
                    | _ ->
                        let l = List()
                        l.Add(slot, irTy, valId)
                        phiEdgeStores.[key] <- l

    let emitPhiLoads (lbl: uint32) =
        match phiDefs.TryGetValue lbl with
        | true, list ->
            for (resId, irTy, slot, _) in list do
                let r = fresh ()
                emit (Instr.LoadLocal(r, irTy, slot))
                vals.[resId] <- VScalar(r, irTy)
        | _ -> ()

    let emitPhiStores (predLbl: uint32) (targetLbl: uint32) =
        match phiEdgeStores.TryGetValue((predLbl, targetLbl)) with
        | true, list ->
            // Stage values first to handle parallel swaps between phis cleanly.
            let staged =
                list |> Seq.map (fun (slot, irTy, valId) ->
                    let v, vt = getScalarId valId
                    let cv = coerceScalarTy v vt irTy
                    slot, cv)
                |> Seq.toArray
            for (slot, cv) in staged do
                emit (Instr.StoreLocal(slot, cv))
        | _ -> ()

    // Lower a single instruction
    let emitGlslExt (resTy: SpvTy) (resId: uint32) (extOp: uint32) (args: uint32[]) =
        let irTy = tyToIr resTy
        let s1 () = fst (getScalarIdTyped args.[0] resTy)
        let s2 () = fst (getScalarIdTyped args.[0] resTy), fst (getScalarIdTyped args.[1] resTy)
        let s3 () = fst (getScalarIdTyped args.[0] resTy), fst (getScalarIdTyped args.[1] resTy), fst (getScalarIdTyped args.[2] resTy)
        let un op =
            let r = fresh ()
            emit (Instr.Un(r, irTy, op, s1 ()))
            vals.[resId] <- VScalar(r, irTy)
        let bin op =
            let a, b = s2 ()
            let r = fresh ()
            emit (Instr.Bin(r, irTy, op, a, b))
            vals.[resId] <- VScalar(r, irTy)
        let splatLike (targetTy: Ty) (f: float32) =
            match targetTy with
            | Scalar F32 -> emitF32 f
            | Vec (F32, n) -> emitConst targetTy (CVec (List.replicate n (CF32 f)))
            | _ -> emitF32 f
        match extOp with
        | o when o = GLSL_Round || o = GLSL_RoundEven -> un UnOp.Round
        | o when o = GLSL_Trunc -> un UnOp.Trunc
        | o when o = GLSL_FAbs || o = GLSL_SAbs -> un UnOp.Abs
        | o when o = GLSL_FSign || o = GLSL_SSign -> un UnOp.Sign
        | o when o = GLSL_Floor -> un UnOp.Floor
        | o when o = GLSL_Ceil -> un UnOp.Ceil
        | o when o = GLSL_Fract -> un UnOp.Fract
        | o when o = GLSL_Radians ->
            let a = s1 ()
            let k = splatLike irTy (MathF.PI / 180.0f)
            let r = fresh ()
            emit (Instr.Bin(r, irTy, BinOp.Mul, a, k))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Degrees ->
            let a = s1 ()
            let k = splatLike irTy (180.0f / MathF.PI)
            let r = fresh ()
            emit (Instr.Bin(r, irTy, BinOp.Mul, a, k))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Sin -> un UnOp.Sin
        | o when o = GLSL_Cos -> un UnOp.Cos
        | o when o = GLSL_Tan -> un UnOp.Tan
        | o when o = GLSL_Asin -> un UnOp.Asin
        | o when o = GLSL_Acos -> un UnOp.Acos
        | o when o = GLSL_Atan -> un UnOp.Atan
        | o when o = GLSL_Atan2 -> bin BinOp.Atan2
        | o when o = GLSL_Pow -> bin BinOp.Pow
        | o when o = GLSL_Exp ->
            let a = s1 ()
            let k = splatLike irTy 1.4426950408889634f
            let scaled = fresh ()
            emit (Instr.Bin(scaled, irTy, BinOp.Mul, a, k))
            let r = fresh ()
            emit (Instr.Un(r, irTy, UnOp.Exp2, scaled))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Exp2 -> un UnOp.Exp2
        | o when o = GLSL_Log ->
            let a = s1 ()
            let l2 = fresh ()
            emit (Instr.Un(l2, irTy, UnOp.Log2, a))
            let k = splatLike irTy 0.6931471805599453f
            let r = fresh ()
            emit (Instr.Bin(r, irTy, BinOp.Mul, l2, k))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Log2 -> un UnOp.Log2
        | o when o = GLSL_Sqrt -> un UnOp.Sqrt
        | o when o = GLSL_InverseSqrt -> un UnOp.Rsqrt
        | o when o = GLSL_FMin || o = GLSL_UMin || o = GLSL_SMin || o = GLSL_NMin -> bin BinOp.Min
        | o when o = GLSL_FMax || o = GLSL_UMax || o = GLSL_SMax || o = GLSL_NMax -> bin BinOp.Max
        | o when o = GLSL_FClamp || o = GLSL_UClamp || o = GLSL_SClamp || o = GLSL_NClamp ->
            let x, lo, hi = s3 ()
            let t = fresh ()
            emit (Instr.Bin(t, irTy, BinOp.Max, x, lo))
            let r = fresh ()
            emit (Instr.Bin(r, irTy, BinOp.Min, t, hi))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_FMix ->
            let x, y = fst (getScalarIdTyped args.[0] resTy), fst (getScalarIdTyped args.[1] resTy)
            let a, aTy = getScalarId args.[2]
            let diff = fresh ()
            emit (Instr.Bin(diff, irTy, BinOp.Sub, y, x))
            let aVal =
                match aTy, irTy with
                | Scalar F32, Vec (F32, n) ->
                    let c = fresh ()
                    emit (Instr.Compose(c, irTy, List.replicate n a))
                    c
                | _ -> a
            let prod = fresh ()
            emit (Instr.Bin(prod, irTy, BinOp.Mul, diff, aVal))
            let r = fresh ()
            emit (Instr.Bin(r, irTy, BinOp.Add, x, prod))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Step ->
            let edge, eTy = getScalarId args.[0]
            let x, _ = getScalarIdTyped args.[1] resTy
            let edgeVal =
                match eTy, irTy with
                | Scalar F32, Vec (F32, n) ->
                    let c = fresh ()
                    emit (Instr.Compose(c, irTy, List.replicate n edge))
                    c
                | _ -> edge
            let r = fresh ()
            emit (Instr.Bin(r, irTy, BinOp.Step, edgeVal, x))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_SmoothStep ->
            let e0, e1, x = s3 ()
            let num = fresh () in emit (Instr.Bin(num, irTy, BinOp.Sub, x, e0))
            let den = fresh () in emit (Instr.Bin(den, irTy, BinOp.Sub, e1, e0))
            let t0 = fresh () in emit (Instr.Bin(t0, irTy, BinOp.Div, num, den))
            let z = splatLike irTy 0.0f
            let one = splatLike irTy 1.0f
            let two = splatLike irTy 2.0f
            let three = splatLike irTy 3.0f
            let t1 = fresh () in emit (Instr.Bin(t1, irTy, BinOp.Max, t0, z))
            let t = fresh () in emit (Instr.Bin(t, irTy, BinOp.Min, t1, one))
            let t2 = fresh () in emit (Instr.Bin(t2, irTy, BinOp.Mul, t, t))
            let twoT = fresh () in emit (Instr.Bin(twoT, irTy, BinOp.Mul, two, t))
            let s = fresh () in emit (Instr.Bin(s, irTy, BinOp.Sub, three, twoT))
            let r = fresh () in emit (Instr.Bin(r, irTy, BinOp.Mul, t2, s))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Fma ->
            let a, b, c = s3 ()
            let p = fresh () in emit (Instr.Bin(p, irTy, BinOp.Mul, a, b))
            let r = fresh () in emit (Instr.Bin(r, irTy, BinOp.Add, p, c))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Length ->
            let x, _ = getScalarId args.[0]
            let r = fresh ()
            emit (Instr.Un(r, irTy, UnOp.Length, x))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Distance ->
            let a, _ = getScalarId args.[0]
            let b, _ = getScalarId args.[1]
            let r = fresh ()
            emit (Instr.Bin(r, irTy, BinOp.Distance, a, b))
            vals.[resId] <- VScalar(r, irTy)
        | o when o = GLSL_Cross -> bin BinOp.Cross
        | o when o = GLSL_Normalize -> un UnOp.Normalize
        | o when o = GLSL_Reflect -> bin BinOp.Reflect
        | other -> fail (sprintf "unsupported GLSL.std.450 instruction %u" other)

    let emitMatVecMul (matId: uint32) (vecId: uint32) (resTy: SpvTy) : ValueId =
        let mVal = getVal matId
        let vId, _ = getScalarId vecId
        match mVal with
        | VMat (cols, nCols, rows) ->
            let colTy = Vec(F32, rows)
            let mutable acc = 0
            for c in 0 .. nCols - 1 do
                let sc = fresh ()
                emit (Instr.Extract(sc, Scalar F32, vId, c))
                let scaled = fresh ()
                emit (Instr.Bin(scaled, colTy, BinOp.Mul, cols.[c], sc))
                if c = 0 then acc <- scaled
                else
                    let s = fresh ()
                    emit (Instr.Bin(s, colTy, BinOp.Add, acc, scaled))
                    acc <- s
            acc
        | other -> fail (sprintf "expected matrix for OpMatrixTimesVector, got %A" other)

    let emitInstr (ins: RawInstr) =
        let ops = ins.Ops
        match ins.Op with
        | op when op = OpPhi -> () // already lowered at block entry
        | op when op = OpNop || op = OpMemoryBarrier -> ()

        | op when op = OpVariable && ops.Length >= 3 ->
            let ptrTy = pm.Types.[ops.[0]]
            let varId = ops.[1]
            let pointee = match ptrTy with SPtr (_, p) -> p | o -> o
            let lt = allocLocalTargetIn pointee
            vals.[varId] <- VPtr (PLocal(lt, []))
            if ops.Length >= 4 then
                let initVal = getValTyped ops.[3] pointee
                storeToLocal lt [] initVal

        | op when op = OpAccessChain || op = OpInBoundsAccessChain ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let basePtr = getVal ops.[2]
            let idxIds = Array.sub ops 3 (ops.Length - 3)
            match basePtr with
            | VPtr (PBuiltinIn (btn, compOpt)) ->
                let mutable c = compOpt
                for iid in idxIds do
                    c <- getConstIntOpt iid
                vals.[resId] <- VPtr (PBuiltinIn(btn, c))
            | VPtr (PBuiltinOut btn) ->
                vals.[resId] <- VPtr (PBuiltinOut btn)
            | VPtr (PInput (loc, ty, compOpt)) ->
                let mutable c = compOpt
                for iid in idxIds do c <- getConstIntOpt iid
                vals.[resId] <- VPtr (PInput(loc, ty, c))
            | VPtr (POutput (loc, ty, compOpt)) ->
                let mutable c = compOpt
                for iid in idxIds do c <- getConstIntOpt iid
                vals.[resId] <- VPtr (POutput(loc, ty, c))
            | VPtr (PLocal (lt, path)) ->
                let extra = idxIds |> Array.map (fun iid ->
                    match getConstIntOpt iid with
                    | Some i -> i
                    | Option.None -> fail "dynamic index into local variable is not supported")
                vals.[resId] <- VPtr (PLocal(lt, path @ Array.toList extra))
            | VPtr (PUniform (set, binding, offId, offConst, curTy)) ->
                let mutable oId, oC, cTy = offId, offConst, curTy
                for iid in idxIds do
                    match cTy with
                    | SStruct (tid, members) ->
                        let mIdx = match getConstIntOpt iid with Some i -> i | Option.None -> fail "dynamic struct index"
                        let mOff =
                            match getMDec tid mIdx DecOffset with
                            | Some e when e.Length >= 1 -> int e.[0]
                            | _ ->
                                let mutable acc = 0
                                for k in 0 .. mIdx - 1 do acc <- acc + spvTySize members.[k]
                                acc
                        let o2, c2 = emitAddOff oId oC (emitU32 (uint32 mOff)) (Some mOff)
                        oId <- o2; oC <- c2; cTy <- members.[mIdx]
                    | SArray (el, _) | SRuntimeArray el ->
                        let stride = spvTySize el
                        let iU = toU32Id iid
                        let iC = getConstIntOpt iid
                        let dId, dC = emitMulConstU32 iU iC stride
                        let o2, c2 = emitAddOff oId oC dId dC
                        oId <- o2; oC <- c2; cTy <- el
                    | SMat (colTy, _) ->
                        let iU = toU32Id iid
                        let iC = getConstIntOpt iid
                        let dId, dC = emitMulConstU32 iU iC 16
                        let o2, c2 = emitAddOff oId oC dId dC
                        oId <- o2; oC <- c2; cTy <- colTy
                    | SVec (el, _) ->
                        let iU = toU32Id iid
                        let iC = getConstIntOpt iid
                        let dId, dC = emitMulConstU32 iU iC 4
                        let o2, c2 = emitAddOff oId oC dId dC
                        oId <- o2; oC <- c2; cTy <- el
                    | other -> fail (sprintf "OpAccessChain into uniform type %A" other)
                vals.[resId] <- VPtr (PUniform(set, binding, oId, oC, cTy))
            | VPtr (PBuffer (binding, elemIrTy, offId, offConst, curTy)) ->
                let mutable oId, oC, cTy = offId, offConst, curTy
                for iid in idxIds do
                    match cTy with
                    | SStruct (tid, members) ->
                        let mIdx = match getConstIntOpt iid with Some i -> i | Option.None -> fail "dynamic struct index"
                        let mOff =
                            match getMDec tid mIdx DecOffset with
                            | Some e when e.Length >= 1 -> int e.[0]
                            | _ ->
                                let mutable acc = 0
                                for k in 0 .. mIdx - 1 do acc <- acc + spvTySize members.[k]
                                acc
                        let o2, c2 = emitAddOff oId oC (emitU32 (uint32 mOff)) (Some mOff)
                        oId <- o2; oC <- c2; cTy <- members.[mIdx]
                    | SArray (el, _) | SRuntimeArray el ->
                        let stride = spvTySize el
                        let iU = toU32Id iid
                        let iC = getConstIntOpt iid
                        let dId, dC = emitMulConstU32 iU iC stride
                        let o2, c2 = emitAddOff oId oC dId dC
                        oId <- o2; oC <- c2; cTy <- el
                    | SVec (el, _) ->
                        let iU = toU32Id iid
                        let iC = getConstIntOpt iid
                        let dId, dC = emitMulConstU32 iU iC 4
                        let o2, c2 = emitAddOff oId oC dId dC
                        oId <- o2; oC <- c2; cTy <- el
                    | other -> fail (sprintf "OpAccessChain into buffer type %A" other)
                vals.[resId] <- VPtr (PBuffer(binding, elemIrTy, oId, oC, cTy))
            | VPtr (PShared (baseOff, offId, offConst, curTy)) ->
                let mutable oId, oC, cTy = offId, offConst, curTy
                for iid in idxIds do
                    match cTy with
                    | SArray (el, _) | SRuntimeArray el ->
                        let stride = spvTySize el
                        let iU = toU32Id iid
                        let iC = getConstIntOpt iid
                        let dId, dC = emitMulConstU32 iU iC stride
                        let o2, c2 = emitAddOff oId oC dId dC
                        oId <- o2; oC <- c2; cTy <- el
                    | SVec (el, _) ->
                        let iU = toU32Id iid
                        let iC = getConstIntOpt iid
                        let dId, dC = emitMulConstU32 iU iC 4
                        let o2, c2 = emitAddOff oId oC dId dC
                        oId <- o2; oC <- c2; cTy <- el
                    | other -> fail (sprintf "OpAccessChain into shared type %A" other)
                vals.[resId] <- VPtr (PShared(baseOff, oId, oC, cTy))
            | other -> fail (sprintf "OpAccessChain on non-pointer %A" other)

        | op when op = OpLoad ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let ptrVal = getVal ops.[2]
            match ptrVal with
            | VImgRef (b, sep) -> vals.[resId] <- if sep then VImgRef(b, true) else VSampledImg(b, Option.None)
            | VSampRef sb -> vals.[resId] <- VSampRef sb
            | VPtr (PBuiltinIn (btn, comp)) -> vals.[resId] <- emitLoadBuiltin btn comp resTy
            | VPtr (PInput (loc, ty, compOpt)) ->
                let r = fresh ()
                emit (Instr.LoadInput(r, ty, loc))
                match compOpt with
                | Option.None -> vals.[resId] <- VScalar(r, ty)
                | Some c ->
                    let scTy = Scalar (irTyScalar ty)
                    let e = fresh ()
                    emit (Instr.Extract(e, scTy, r, c))
                    vals.[resId] <- VScalar(e, scTy)
            | VPtr (PLocal (lt, path)) -> vals.[resId] <- loadFromLocal lt path
            | VPtr (PUniform (set, binding, offId, offConst, sTy)) ->
                vals.[resId] <- loadMemoryAt 0 (set, binding) offId offConst sTy
            | VPtr (PBuffer (binding, _, offId, offConst, sTy)) ->
                vals.[resId] <- loadMemoryAt 1 (0, binding) offId offConst sTy
            | VPtr (PShared (_, offId, offConst, sTy)) ->
                vals.[resId] <- loadMemoryAt 2 (0, 0) offId offConst sTy
            | other -> fail (sprintf "OpLoad on unsupported value %A" other)

        | op when op = OpStore ->
            let ptrVal = getVal ops.[0]
            let irTyToSpv = function
                | Scalar F32 -> SFloat 32
                | Scalar I32 -> SInt(32, true)
                | Scalar U32 -> SInt(32, false)
                | Scalar Bool -> SBool
                | Vec (F32, n) -> SVec(SFloat 32, n)
                | Vec (I32, n) -> SVec(SInt(32, true), n)
                | Vec (U32, n) -> SVec(SInt(32, false), n)
                | Vec (Bool, n) -> SVec(SBool, n)
                | _ -> SFloat 32
            let rec localTargetTy (lt: LocalTarget) (path: int list) : SpvTy =
                match lt, path with
                | LScalar (_, ty), [] -> irTyToSpv ty
                | LScalar (_, ty), [ _ ] -> irTyToSpv (Scalar (irTyScalar ty))
                | LMat (_, cols, rows), [] -> SMat(SVec(SFloat 32, rows), cols)
                | LMat (_, _, rows), [ _ ] -> SVec(SFloat 32, rows)
                | LMat _, [ _; _ ] -> SFloat 32
                | LArr (els, eTy), [] -> SArray(irTyToSpv eTy, els.Length)
                | LArr (_, eTy), _ :: rest ->
                    if rest.IsEmpty then irTyToSpv eTy else irTyToSpv (Scalar (irTyScalar eTy))
                | LStruct (fs, tid), idx :: rest -> localTargetTy fs.[idx] rest
                | _ -> SFloat 32
            let valTy =
                match ptrVal with
                | VPtr (PUniform (_, _, _, _, t)) -> t
                | VPtr (PBuffer (_, _, _, _, t)) -> t
                | VPtr (PShared (_, _, _, t)) -> t
                | VPtr (PBuiltinOut b) when b = BuiltInPosition -> SVec(SFloat 32, 4)
                | VPtr (PBuiltinOut b) when b = BuiltInFragDepth -> SFloat 32
                | VPtr (POutput (_, ty, _)) -> irTyToSpv ty
                | VPtr (PLocal (lt, path)) -> localTargetTy lt path
                | _ -> SFloat 32
            let rhsVal = getValTyped ops.[1] valTy
            match ptrVal with
            | VPtr (PBuiltinOut btn) ->
                let v, _ = match rhsVal with VScalar(x, t) -> x, t | _ -> fail "expected scalar/vec for builtin output"
                if btn = BuiltInPosition then emit (Instr.StoreBuiltin(Builtin.Position, v))
                elif btn = BuiltInFragDepth then emit (Instr.StoreBuiltin(Builtin.FragDepth, v))
                else fail (sprintf "unsupported BuiltIn store %u" btn)
            | VPtr (POutput (loc, ty, compOpt)) ->
                let v, vt = match rhsVal with VScalar(x, t) -> x, t | _ -> fail "expected scalar/vec for output"
                match compOpt with
                | Option.None -> emit (Instr.StoreOutput(loc, coerceScalarTy v vt ty))
                | Some _ -> emit (Instr.StoreOutput(loc, v))
            | VPtr (PLocal (lt, path)) -> storeToLocal lt path rhsVal
            | VPtr (PBuffer (binding, elemIrTy, offId, _, _)) ->
                let v, vt = match rhsVal with VScalar(x, t) -> x, t | _ -> fail "expected scalar/vec for buffer store"
                let cv = if irTyWidth vt = irTyWidth elemIrTy then coerceScalarTy v vt elemIrTy else v
                emit (Instr.StoreBuffer(binding, offId, cv))
            | VPtr (PShared (_, offId, _, _)) ->
                let v, _ = match rhsVal with VScalar(x, t) -> x, t | _ -> fail "expected scalar/vec for shared store"
                emit (Instr.StoreShared(offId, v))
            | other -> fail (sprintf "OpStore on unsupported pointer %A" other)

        | op when op = OpCopyObject ->
            vals.[ops.[1]] <- getVal ops.[2]

        | op when op = OpCompositeConstruct ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let partIds = Array.sub ops 2 (ops.Length - 2)
            match resTy with
            | SVec (elemSpv, n) ->
                let sIr = scalarToIr elemSpv
                let irTy = Vec(sIr, n)
                let scalars = List<ValueId>()
                for pid in partIds do
                    let pv, pt = getScalarIdTyped pid elemSpv
                    match pt with
                    | Scalar _ -> scalars.Add pv
                    | Vec (_, w) ->
                        for c in 0 .. w - 1 do
                            let ex = fresh ()
                            emit (Instr.Extract(ex, Scalar sIr, pv, c))
                            scalars.Add ex
                    | _ -> ()
                let r = fresh ()
                emit (Instr.Compose(r, irTy, List.ofSeq scalars))
                vals.[resId] <- VScalar(r, irTy)
            | SMat (colTy, cols) ->
                let rows = match colTy with SVec (_, r) -> r | _ -> 4
                let cVals = partIds |> Array.map (fun pid -> fst (getScalarIdTyped pid colTy))
                vals.[resId] <- VMat(cVals, cols, rows)
            | SArray (elTy, _) ->
                let eIr = tyToIr elTy
                let eVals = partIds |> Array.map (fun pid -> fst (getScalarIdTyped pid elTy))
                vals.[resId] <- VArr(eVals, eIr)
            | SStruct (tid, mTys) ->
                let fVals = Array.init partIds.Length (fun i -> getValTyped partIds.[i] mTys.[i])
                vals.[resId] <- VStruct(fVals, tid)
            | other -> fail (sprintf "OpCompositeConstruct unsupported type %A" other)

        | op when op = OpCompositeExtract ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let mutable cur = getVal ops.[2]
            for i in 3 .. ops.Length - 1 do
                let idx = int ops.[i]
                match cur with
                | VScalar (v, vt) ->
                    let scTy = Scalar (irTyScalar vt)
                    let r = fresh ()
                    emit (Instr.Extract(r, scTy, v, idx))
                    cur <- VScalar(r, scTy)
                | VMat (cols, _, rows) ->
                    cur <- VScalar(cols.[idx], Vec(F32, rows))
                | VArr (els, eTy) ->
                    cur <- VScalar(els.[idx], eTy)
                | VStruct (fs, _) ->
                    cur <- fs.[idx]
                | other -> fail (sprintf "OpCompositeExtract on %A" other)
            vals.[resId] <- cur

        | op when op = OpCompositeInsert ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let objVal = getVal ops.[2]
            let compVal = getVal ops.[3]
            let idx = int ops.[4]
            match objVal, compVal with
            | VScalar (v, vt), VScalar (cv, _) ->
                let r = fresh ()
                emit (Instr.Insert(r, vt, v, idx, cv))
                vals.[resId] <- VScalar(r, vt)
            | VMat (cols, nC, nR), VScalar (cv, _) when ops.Length = 5 ->
                let copy = Array.copy cols
                copy.[idx] <- cv
                vals.[resId] <- VMat(copy, nC, nR)
            | VArr (els, eTy), VScalar (cv, _) ->
                let copy = Array.copy els
                copy.[idx] <- cv
                vals.[resId] <- VArr(copy, eTy)
            | _ -> fail "unsupported OpCompositeInsert"

        | op when op = OpVectorShuffle ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let v1, t1 = getScalarId ops.[2]
            let v2, _ = getScalarId ops.[3]
            let w1 = irTyWidth t1
            let irTy = tyToIr resTy
            let sIr = irTyScalar irTy
            let parts =
                [ for i in 4 .. ops.Length - 1 ->
                    let idx = ops.[i]
                    if idx = 0xFFFFFFFFu then
                        match sIr with
                        | F32 -> emitF32 0.0f | I32 -> emitI32 0 | U32 -> emitU32 0u | Bool -> emitBool false
                    elif int idx < w1 then
                        let r = fresh () in emit (Instr.Extract(r, Scalar sIr, v1, int idx)); r
                    else
                        let r = fresh () in emit (Instr.Extract(r, Scalar sIr, v2, int idx - w1)); r ]
            let r = fresh ()
            emit (Instr.Compose(r, irTy, parts))
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpVectorExtractDynamic ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let vec, vt = getScalarId ops.[2]
            let scTy = tyToIr resTy
            match getConstIntOpt ops.[3] with
            | Some i ->
                let r = fresh ()
                emit (Instr.Extract(r, scTy, vec, i))
                vals.[resId] <- VScalar(r, scTy)
            | Option.None ->
                let idxV, _ = getScalarId ops.[3]
                let mutable acc =
                    let r = fresh () in emit (Instr.Extract(r, scTy, vec, 0)); r
                for c in 1 .. irTyWidth vt - 1 do
                    let ec = fresh () in emit (Instr.Extract(ec, scTy, vec, c))
                    let ci = emitI32 c
                    let cmp = fresh () in emit (Instr.Bin(cmp, Scalar Bool, BinOp.Eq, idxV, ci))
                    let sel = fresh () in emit (Instr.Select(sel, scTy, cmp, ec, acc))
                    acc <- sel
                vals.[resId] <- VScalar(acc, scTy)

        | op when op = OpVectorInsertDynamic ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let vec, vt = getScalarId ops.[2]
            let comp, _ = getScalarId ops.[3]
            match getConstIntOpt ops.[4] with
            | Some i ->
                let r = fresh ()
                emit (Instr.Insert(r, vt, vec, i, comp))
                vals.[resId] <- VScalar(r, vt)
            | Option.None ->
                let idxV, _ = getScalarId ops.[4]
                let mutable acc = vec
                for c in 0 .. irTyWidth vt - 1 do
                    let ci = emitI32 c
                    let cmp = fresh () in emit (Instr.Bin(cmp, Scalar Bool, BinOp.Eq, idxV, ci))
                    let insV = fresh () in emit (Instr.Insert(insV, vt, acc, c, comp))
                    let sel = fresh () in emit (Instr.Select(sel, vt, cmp, insV, acc))
                    acc <- sel
                vals.[resId] <- VScalar(acc, vt)

        | op when op = OpTranspose ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            match getVal ops.[2], resTy with
            | VMat (cols, nC, nR), SMat (_, outCols) ->
                let outColTy = Vec(F32, nC)
                let out = Array.init outCols (fun r ->
                    let parts = [ for c in 0 .. nC - 1 ->
                                    let e = fresh ()
                                    emit (Instr.Extract(e, Scalar F32, cols.[c], r))
                                    e ]
                    let cv = fresh ()
                    emit (Instr.Compose(cv, outColTy, parts))
                    cv)
                vals.[resId] <- VMat(out, outCols, nC)
            | _ -> fail "invalid OpTranspose"

        | op when op = OpSampledImage ->
            let resId = ops.[1]
            match getVal ops.[2], getVal ops.[3] with
            | VImgRef (tb, _), VSampRef sb -> vals.[resId] <- VSampledImg(tb, Some sb)
            | _ -> fail "invalid OpSampledImage operands"

        | op when op = OpImage ->
            vals.[ops.[1]] <-
                match getVal ops.[2] with
                | VSampledImg (tb, _) -> VImgRef(tb, false)
                | other -> other

        | op when op = OpImageSampleImplicitLod ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let uv, _ = getScalarId ops.[3]
            let r = fresh ()
            match getVal ops.[2] with
            | VSampledImg (tb, Some sb) -> emit (Instr.SampleTextureWithSampler(r, irTy, tb, sb, uv))
            | VSampledImg (tb, Option.None) -> emit (Instr.SampleTexture(r, irTy, tb, uv))
            | VImgRef (tb, _) -> emit (Instr.SampleTexture(r, irTy, tb, uv))
            | other -> fail (sprintf "invalid OpImageSampleImplicitLod target %A" other)
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpImageSampleExplicitLod ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let uv, _ = getScalarId ops.[3]
            let lod =
                if ops.Length >= 6 && (ops.[4] &&& ImgOperandLod) <> 0u then
                    fst (getScalarId ops.[5])
                else emitF32 0.0f
            let r = fresh ()
            match getVal ops.[2] with
            | VSampledImg (tb, Some sb) -> emit (Instr.SampleTextureLodWithSampler(r, irTy, tb, sb, uv, lod))
            | VSampledImg (tb, Option.None) -> emit (Instr.SampleTextureLod(r, irTy, tb, uv, lod))
            | VImgRef (tb, _) -> emit (Instr.SampleTextureLod(r, irTy, tb, uv, lod))
            | other -> fail (sprintf "invalid OpImageSampleExplicitLod target %A" other)
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpImageFetch ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let coord, _ = getScalarId ops.[3]
            let lod =
                if ops.Length >= 6 && (ops.[4] &&& ImgOperandLod) <> 0u then
                    fst (getScalarId ops.[5])
                else emitI32 0
            let tb =
                match getVal ops.[2] with
                | VImgRef (b, _) | VSampledImg (b, _) -> b
                | other -> fail (sprintf "invalid OpImageFetch target %A" other)
            let r = fresh ()
            emit (Instr.TexelFetch(r, irTy, tb, coord, lod))
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpImageQuerySizeLod ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let lod, _ = getScalarId ops.[3]
            let tb =
                match getVal ops.[2] with
                | VImgRef (b, _) | VSampledImg (b, _) -> b
                | other -> fail (sprintf "invalid OpImageQuerySizeLod target %A" other)
            let r = fresh ()
            emit (Instr.TextureSize(r, irTy, tb, lod))
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpImageRead ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let coord, _ = getScalarId ops.[3]
            let tb = match getVal ops.[2] with VImgRef(b, _) | VSampledImg(b, _) -> b | _ -> fail "invalid OpImageRead"
            let r = fresh ()
            emit (Instr.LoadImage(r, irTy, tb, coord))
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpImageWrite ->
            let tb = match getVal ops.[0] with VImgRef(b, _) | VSampledImg(b, _) -> b | _ -> fail "invalid OpImageWrite"
            let coord, _ = getScalarId ops.[1]
            let value, _ = getScalarId ops.[2]
            emit (Instr.StoreImage(tb, coord, value))

        | op when op = OpExtInst ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let extSet = ops.[2]
            let extOp = ops.[3]
            let args = if ops.Length > 4 then Array.sub ops 4 (ops.Length - 4) else [||]
            if pm.GlslExtId = Some extSet then
                emitGlslExt resTy resId extOp args
            else
                fail (sprintf "unsupported OpExtInst set %%%u op %u" extSet extOp)

        // Conversions
        | op when op = OpConvertFToS || op = OpConvertFToU || op = OpConvertSToF || op = OpConvertUToF ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let x, _ = getScalarId ops.[2]
            let u =
                match op with
                | o when o = OpConvertFToS -> UnOp.FToI
                | o when o = OpConvertFToU -> UnOp.FToU
                | o when o = OpConvertSToF -> UnOp.IToF
                | _ -> UnOp.UToF
            let r = fresh ()
            emit (Instr.Un(r, irTy, u, x))
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpUConvert || op = OpSConvert || op = OpFConvert ->
            vals.[ops.[1]] <- getVal ops.[2]

        | op when op = OpBitcast ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let x, xTy = getScalarId ops.[2]
            let r =
                if xTy = irTy then x
                else
                    match irTyScalar xTy, irTyScalar irTy with
                    | F32, I32 -> let v = fresh () in emit (Instr.Un(v, irTy, UnOp.BitcastFToI, x)); v
                    | I32, F32 -> let v = fresh () in emit (Instr.Un(v, irTy, UnOp.BitcastIToF, x)); v
                    | F32, U32 -> let v = fresh () in emit (Instr.Un(v, irTy, UnOp.BitcastFToU, x)); v
                    | U32, F32 -> let v = fresh () in emit (Instr.Un(v, irTy, UnOp.BitcastUToF, x)); v
                    | I32, U32 | U32, I32 -> coerceScalarTy x xTy irTy
                    | _ -> x
            vals.[resId] <- VScalar(r, irTy)

        // Unary ops
        | op when op = OpSNegate || op = OpFNegate || op = OpLogicalNot || op = OpNot ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let x, _ = getScalarIdTyped ops.[2] resTy
            let u =
                match op with
                | o when o = OpSNegate || o = OpFNegate -> UnOp.Neg
                | o when o = OpLogicalNot -> UnOp.Not
                | _ -> UnOp.BitNot
            let r = fresh ()
            emit (Instr.Un(r, irTy, u, x))
            vals.[resId] <- VScalar(r, irTy)

        // Binary ops
        | op when op = OpIAdd || op = OpFAdd || op = OpISub || op = OpFSub
               || op = OpIMul || op = OpFMul || op = OpUDiv || op = OpSDiv || op = OpFDiv
               || op = OpUMod || op = OpSRem || op = OpSMod || op = OpFRem || op = OpFMod
               || op = OpVectorTimesScalar || op = OpDot
               || op = OpLogicalEqual || op = OpLogicalNotEqual || op = OpLogicalOr || op = OpLogicalAnd
               || op = OpIEqual || op = OpINotEqual
               || op = OpUGreaterThan || op = OpSGreaterThan || op = OpUGreaterThanEqual || op = OpSGreaterThanEqual
               || op = OpULessThan || op = OpSLessThan || op = OpULessThanEqual || op = OpSLessThanEqual
               || op = OpFOrdEqual || op = OpFUnordEqual || op = OpFOrdNotEqual || op = OpFUnordNotEqual
               || op = OpFOrdLessThan || op = OpFUnordLessThan || op = OpFOrdGreaterThan || op = OpFUnordGreaterThan
               || op = OpFOrdLessThanEqual || op = OpFUnordLessThanEqual || op = OpFOrdGreaterThanEqual || op = OpFUnordGreaterThanEqual
               || op = OpShiftRightLogical || op = OpShiftRightArithmetic || op = OpShiftLeftLogical
               || op = OpBitwiseOr || op = OpBitwiseXor || op = OpBitwiseAnd ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let a, _ = getScalarId ops.[2]
            let b, _ = getScalarId ops.[3]
            let bop =
                match op with
                | o when o = OpIAdd || o = OpFAdd -> BinOp.Add
                | o when o = OpISub || o = OpFSub -> BinOp.Sub
                | o when o = OpIMul || o = OpFMul || o = OpVectorTimesScalar -> BinOp.Mul
                | o when o = OpUDiv || o = OpSDiv || o = OpFDiv -> BinOp.Div
                | o when o = OpUMod || o = OpSRem || o = OpSMod || o = OpFRem || o = OpFMod -> BinOp.Rem
                | o when o = OpDot -> BinOp.Dot
                | o when o = OpLogicalAnd || o = OpBitwiseAnd -> BinOp.And
                | o when o = OpLogicalOr || o = OpBitwiseOr -> BinOp.Or
                | o when o = OpBitwiseXor -> BinOp.Xor
                | o when o = OpShiftLeftLogical -> BinOp.Shl
                | o when o = OpShiftRightLogical -> BinOp.LShr
                | o when o = OpShiftRightArithmetic -> BinOp.AShr
                | o when o = OpLogicalEqual || o = OpIEqual || o = OpFOrdEqual || o = OpFUnordEqual -> BinOp.Eq
                | o when o = OpLogicalNotEqual || o = OpINotEqual || o = OpFOrdNotEqual || o = OpFUnordNotEqual -> BinOp.Ne
                | o when o = OpULessThan || o = OpSLessThan || o = OpFOrdLessThan || o = OpFUnordLessThan -> BinOp.Lt
                | o when o = OpULessThanEqual || o = OpSLessThanEqual || o = OpFOrdLessThanEqual || o = OpFUnordLessThanEqual -> BinOp.Le
                | o when o = OpUGreaterThan || o = OpSGreaterThan || o = OpFOrdGreaterThan || o = OpFUnordGreaterThan -> BinOp.Gt
                | o when o = OpUGreaterThanEqual || o = OpSGreaterThanEqual || o = OpFOrdGreaterThanEqual || o = OpFUnordGreaterThanEqual -> BinOp.Ge
                | _ -> fail "unreachable binop"
            let r = fresh ()
            emit (Instr.Bin(r, irTy, bop, a, b))
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpMatrixTimesScalar ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let s, _ = getScalarId ops.[3]
            match getVal ops.[2] with
            | VMat (cols, nC, nR) ->
                let colTy = Vec(F32, nR)
                let scaled = cols |> Array.map (fun c ->
                    let r = fresh ()
                    emit (Instr.Bin(r, colTy, BinOp.Mul, c, s))
                    r)
                vals.[resId] <- VMat(scaled, nC, nR)
            | other -> fail (sprintf "expected matrix for OpMatrixTimesScalar, got %A" other)

        | op when op = OpMatrixTimesVector ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let r = emitMatVecMul ops.[2] ops.[3] resTy
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpVectorTimesMatrix ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let v, _ = getScalarId ops.[2]
            match getVal ops.[3] with
            | VMat (cols, nC, _) ->
                let parts = [ for c in 0 .. nC - 1 ->
                                let d = fresh ()
                                emit (Instr.Bin(d, Scalar F32, BinOp.Dot, v, cols.[c]))
                                d ]
                let r = fresh ()
                emit (Instr.Compose(r, tyToIr resTy, parts))
                vals.[resId] <- VScalar(r, tyToIr resTy)
            | other -> fail (sprintf "expected matrix for OpVectorTimesMatrix, got %A" other)

        | op when op = OpMatrixTimesMatrix ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            match getVal ops.[2], getVal ops.[3] with
            | VMat (aCols, _, aRows), VMat (bCols, bNC, _) ->
                let colTy = Vec(F32, aRows)
                let outCols = Array.init bNC (fun c ->
                    let mutable acc = 0
                    for k in 0 .. aCols.Length - 1 do
                        let sc = fresh ()
                        emit (Instr.Extract(sc, Scalar F32, bCols.[c], k))
                        let scaled = fresh ()
                        emit (Instr.Bin(scaled, colTy, BinOp.Mul, aCols.[k], sc))
                        if k = 0 then acc <- scaled
                        else
                            let s = fresh ()
                            emit (Instr.Bin(s, colTy, BinOp.Add, acc, scaled))
                            acc <- s
                    acc)
                vals.[resId] <- VMat(outCols, bNC, aRows)
            | _ -> fail "invalid OpMatrixTimesMatrix operands"

        | op when op = OpOuterProduct ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let u, uTy = getScalarId ops.[2]
            let v, vTy = getScalarId ops.[3]
            let nC = irTyWidth vTy
            let nR = irTyWidth uTy
            let outCols = Array.init nC (fun c ->
                let vc = fresh ()
                emit (Instr.Extract(vc, Scalar F32, v, c))
                let r = fresh ()
                emit (Instr.Bin(r, uTy, BinOp.Mul, u, vc))
                r)
            vals.[resId] <- VMat(outCols, nC, nR)

        | op when op = OpSelect ->
            let resTy = pm.Types.[ops.[0]]
            let resId = ops.[1]
            let irTy = tyToIr resTy
            let c, cTy = getScalarId ops.[2]
            let a, _ = getScalarIdTyped ops.[3] resTy
            let b, _ = getScalarIdTyped ops.[4] resTy
            let cScalar =
                match cTy with
                | Scalar Bool -> c
                | Vec (Bool, _) ->
                    let r = fresh () in emit (Instr.Extract(r, Scalar Bool, c, 0)); r
                | _ -> c
            let r = fresh ()
            emit (Instr.Select(r, irTy, cScalar, a, b))
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpDPdx || op = OpDPdxFine || op = OpDPdxCoarse ->
            let irTy = tyToIr pm.Types.[ops.[0]]
            let x, _ = getScalarId ops.[2]
            let r = fresh ()
            emit (Instr.Dfdx(r, irTy, x))
            vals.[ops.[1]] <- VScalar(r, irTy)

        | op when op = OpDPdy || op = OpDPdyFine || op = OpDPdyCoarse ->
            let irTy = tyToIr pm.Types.[ops.[0]]
            let x, _ = getScalarId ops.[2]
            let r = fresh ()
            emit (Instr.Dfdy(r, irTy, x))
            vals.[ops.[1]] <- VScalar(r, irTy)

        | op when op = OpControlBarrier ->
            emit Instr.Barrier

        | op when op = OpAtomicExchange || op = OpAtomicIAdd
               || op = OpAtomicSMin || op = OpAtomicUMin
               || op = OpAtomicSMax || op = OpAtomicUMax
               || op = OpAtomicAnd || op = OpAtomicOr || op = OpAtomicXor ->
            let irTy = tyToIr pm.Types.[ops.[0]]
            let resId = ops.[1]
            let ptrVal = getVal ops.[2]
            let xVal, _ = getScalarId ops.[5]
            let aop =
                match op with
                | o when o = OpAtomicIAdd -> AAdd
                | o when o = OpAtomicSMin || o = OpAtomicUMin -> AMin
                | o when o = OpAtomicSMax || o = OpAtomicUMax -> AMax
                | o when o = OpAtomicAnd -> AAnd
                | o when o = OpAtomicOr -> AOr
                | o when o = OpAtomicXor -> AXor
                | _ -> AXchg
            let r = fresh ()
            match ptrVal with
            | VPtr (PBuffer (binding, _, offId, _, _)) ->
                emit (Instr.AtomicBuffer(r, irTy, aop, binding, offId, xVal))
            | VPtr (PShared (_, offId, _, _)) ->
                emit (Instr.AtomicShared(r, irTy, aop, offId, xVal))
            | other -> fail (sprintf "atomic on unsupported pointer %A" other)
            vals.[resId] <- VScalar(r, irTy)

        | op when op = OpFunctionCall ->
            fail "SPIR-V helper function calls (OpFunctionCall) are not yet supported; inline helpers before compiling"

        | other ->
            fail (sprintf "unsupported SPIR-V opcode %u" other)

    // Structured control flow lowerer
    let rec lowerFrom (lbl: uint32) (stopSet: Set<uint32>) (loopCtx: (uint32 * uint32) option) : unit =
        if stopSet.Contains lbl then () else
        let blk =
            match fn.Blocks.TryGetValue lbl with
            | true, b -> b
            | _ -> fail (sprintf "missing basic block label %%%u" lbl)

        // Check if this block is a loop header
        match blk.MergeOp with
        | Some m when m.Op = OpLoopMerge ->
            let lMerge = m.Ops.[0]
            let lCont = m.Ops.[1]
            let innerStop = stopSet.Add lMerge |> Set.add lCont |> Set.add lbl
            let bodyBlk = withBlock (fun () ->
                emitPhiLoads lbl
                for ins in blk.Instrs do emitInstr ins
                match blk.Term with
                | Some t when t.Op = OpBranch ->
                    let tgt = t.Ops.[0]
                    emitPhiStores lbl tgt
                    if tgt = lMerge then emit Instr.Break
                    elif tgt <> lbl then lowerFrom tgt innerStop (Some (lMerge, lCont))
                | Some t when t.Op = OpBranchConditional ->
                    let condId = fst (getScalarId t.Ops.[0])
                    let tLbl = t.Ops.[1]
                    let fLbl = t.Ops.[2]
                    if fLbl = lMerge then
                        let thn = withBlock (fun () -> emitPhiStores lbl tLbl; if tLbl <> lbl && tLbl <> lCont then lowerFrom tLbl innerStop (Some (lMerge, lCont)))
                        let els = withBlock (fun () -> emitPhiStores lbl fLbl; emit Instr.Break)
                        emit (Instr.If(condId, thn, els))
                    elif tLbl = lMerge then
                        let thn = withBlock (fun () -> emitPhiStores lbl tLbl; emit Instr.Break)
                        let els = withBlock (fun () -> emitPhiStores lbl fLbl; if fLbl <> lbl && fLbl <> lCont then lowerFrom fLbl innerStop (Some (lMerge, lCont)))
                        emit (Instr.If(condId, thn, els))
                    else
                        let thn = withBlock (fun () -> emitPhiStores lbl tLbl; lowerFrom tLbl innerStop (Some (lMerge, lCont)))
                        let els = withBlock (fun () -> emitPhiStores lbl fLbl; lowerFrom fLbl innerStop (Some (lMerge, lCont)))
                        emit (Instr.If(condId, thn, els))
                | _ -> ()
                // Lower continue block if distinct from header and merge
                if lCont <> lbl && lCont <> lMerge then
                    let cBlk = fn.Blocks.[lCont]
                    emitPhiLoads lCont
                    for ins in cBlk.Instrs do emitInstr ins
                    match cBlk.Term with
                    | Some t when t.Op = OpBranch -> emitPhiStores lCont t.Ops.[0]
                    | _ -> ()
            )
            emit (Instr.Loop bodyBlk)
            lowerFrom lMerge stopSet loopCtx

        | _ ->
            emitPhiLoads lbl
            for ins in blk.Instrs do emitInstr ins

            match blk.MergeOp with
            | Some m when m.Op = OpSelectionMerge ->
                let sMerge = m.Ops.[0]
                let brStop = stopSet.Add sMerge
                match blk.Term with
                | Some t when t.Op = OpBranchConditional ->
                    let condId = fst (getScalarId t.Ops.[0])
                    let tLbl = t.Ops.[1]
                    let fLbl = t.Ops.[2]
                    let branchTo tgt =
                        emitPhiStores lbl tgt
                        match loopCtx with
                        | Some (lm, _) when tgt = lm -> emit Instr.Break
                        | Some (_, lc) when tgt = lc -> emit Instr.Continue
                        | _ when tgt = sMerge -> ()
                        | _ -> lowerFrom tgt brStop loopCtx
                    let thn = withBlock (fun () -> branchTo tLbl)
                    let els = withBlock (fun () -> branchTo fLbl)
                    emit (Instr.If(condId, thn, els))
                    lowerFrom sMerge stopSet loopCtx
                | Some t when t.Op = OpSwitch ->
                    let sel, selTy = getScalarId t.Ops.[0]
                    let defLbl = t.Ops.[1]
                    let cases = [ for i in 2 .. 2 .. t.Ops.Length - 2 -> t.Ops.[i], t.Ops.[i + 1] ]
                    let branchTo tgt =
                        emitPhiStores lbl tgt
                        match loopCtx with
                        | Some (lm, _) when tgt = lm -> emit Instr.Break
                        | Some (_, lc) when tgt = lc -> emit Instr.Continue
                        | _ when tgt = sMerge -> ()
                        | _ -> lowerFrom tgt brStop loopCtx
                    let rec buildChain cs =
                        match cs with
                        | [] -> branchTo defLbl
                        | (lit, tgt) :: rest ->
                            let litV =
                                match selTy with
                                | Scalar I32 -> emitI32 (int32 lit)
                                | _ -> emitU32 lit
                            let cmp = fresh ()
                            emit (Instr.Bin(cmp, Scalar Bool, BinOp.Eq, sel, litV))
                            let thn = withBlock (fun () -> branchTo tgt)
                            let els = withBlock (fun () -> buildChain rest)
                            emit (Instr.If(cmp, thn, els))
                    buildChain cases
                    lowerFrom sMerge stopSet loopCtx
                | Some t when t.Op = OpBranch ->
                    emitPhiStores lbl t.Ops.[0]
                    lowerFrom t.Ops.[0] stopSet loopCtx
                | _ -> ()

            | _ ->
                match blk.Term with
                | Option.None -> ()
                | Some t when t.Op = OpReturn -> emit Instr.Return
                | Some t when t.Op = OpKill || t.Op = OpTerminateInvocation -> emit Instr.Discard
                | Some t when t.Op = OpUnreachable -> ()
                | Some t when t.Op = OpBranch ->
                    let tgt = t.Ops.[0]
                    emitPhiStores lbl tgt
                    match loopCtx with
                    | Some (lm, _) when tgt = lm -> emit Instr.Break
                    | Some (_, lc) when tgt = lc -> emit Instr.Continue
                    | _ when stopSet.Contains tgt -> ()
                    | _ -> lowerFrom tgt stopSet loopCtx
                | Some t when t.Op = OpBranchConditional ->
                    let condId = fst (getScalarId t.Ops.[0])
                    let tLbl = t.Ops.[1]
                    let fLbl = t.Ops.[2]
                    let branchTo tgt =
                        emitPhiStores lbl tgt
                        match loopCtx with
                        | Some (lm, _) when tgt = lm -> emit Instr.Break
                        | Some (_, lc) when tgt = lc -> emit Instr.Continue
                        | _ when stopSet.Contains tgt -> ()
                        | _ -> lowerFrom tgt stopSet loopCtx
                    let thn = withBlock (fun () -> branchTo tLbl)
                    let els = withBlock (fun () -> branchTo fLbl)
                    emit (Instr.If(condId, thn, els))
                | _ -> ()

    let bodyInstrs = withBlock (fun () -> lowerFrom fn.EntryLabel Set.empty Option.None)
    let fullBody = { Instrs = List.ofSeq topDecls @ bodyInstrs.Instrs }

    let k : Kernel = {
        Name = ep.Name
        Stage = stage
        Inputs = List.ofSeq inputDecls |> List.sortBy (fun d -> d.Index)
        Outputs = List.ofSeq outputDecls |> List.sortBy (fun d -> d.Index)
        Uniforms = List.ofSeq uniformDecls |> List.sortBy (fun u -> u.Set, u.Binding)
        Buffers = List.ofSeq bufferDecls |> List.sortBy (fun b -> b.Binding)
        Textures = List.ofSeq textureDecls |> List.sortBy (fun t -> t.Binding)
        Body = fullBody
        NextId = nextId
        SharedBytes = sharedBytes
    }
    match Validate.kernel k with
    | Ok () -> k
    | Error e -> fail (sprintf "decoded IR validation failed for '%s': %s" ep.Name e)

// --- Public API -------------------------------------------------------------

/// Decode all entry points in a SPIR-V 1.0–1.5 binary word stream into Gpu.Ir.Kernels.
let decodeModule (words: uint32[]) : Result<Kernel list, string> =
    try
        let pm = parseModule words
        if pm.EntryPoints.IsEmpty then
            Error "SPIR-V module contains no OpEntryPoint"
        else
            let kernels = pm.EntryPoints |> List.map (decodeEntryPoint pm)
            Ok kernels
    with
    | DecodeError msg -> Error (sprintf "SpirVReader: %s" msg)
    | ex -> Error (sprintf "SpirVReader: %s" ex.Message)

/// Decode a named entry point from a SPIR-V 1.0–1.5 binary word stream.
let decodeEntry (entryName: string) (words: uint32[]) : Result<Kernel, string> =
    try
        let pm = parseModule words
        match pm.EntryPoints |> List.tryFind (fun ep -> ep.Name = entryName) with
        | Some ep -> Ok (decodeEntryPoint pm ep)
        | Option.None -> Error (sprintf "SpirVReader: entry point '%s' not found" entryName)
    with
    | DecodeError msg -> Error (sprintf "SpirVReader: %s" msg)
    | ex -> Error (sprintf "SpirVReader: %s" ex.Message)

/// Decode the first entry point in a SPIR-V 1.0–1.5 binary word stream into a Gpu.Ir.Kernel.
let decode (words: uint32[]) : Result<Kernel, string> =
    try
        let pm = parseModule words
        match pm.EntryPoints with
        | ep :: _ -> Ok (decodeEntryPoint pm ep)
        | [] -> Error "SPIR-V module contains no OpEntryPoint"
    with
    | DecodeError msg -> Error (sprintf "SpirVReader: %s" msg)
    | ex -> Error (sprintf "SpirVReader: %s" ex.Message)

/// Decode a little-endian SPIR-V byte array into a Gpu.Ir.Kernel.
let decodeBytes (bytes: byte[]) : Result<Kernel, string> =
    if bytes.Length % 4 <> 0 then
        Error (sprintf "SpirVReader: byte length %d is not a multiple of 4" bytes.Length)
    else
        let words = Array.init (bytes.Length / 4) (fun i -> BitConverter.ToUInt32(bytes, i * 4))
        decode words
