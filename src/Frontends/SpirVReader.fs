module Gpu.SpirVReader

// Pure-F# SPIR-V 1.0–1.5 binary word decoder lowering to Gpu.Ir.Kernel.
//
// The input is untrusted. Decoding has three phases, each bounded by the limits below:
//   1. parseModule reads the words once. Types and constants may only refer to earlier
//      ones, so neither can be cyclic, and every ID has a single definition.
//   2. analyzeFunction validates each control flow graph, reachable or not, and computes
//      dominators before anything is lowered.
//   3. decodeEntryPoint lowers one entry point. Calls are inlined, each with its own frame
//      of SSA values, phi slots and variables. A block is lowered at most once per frame,
//      so control flow that is not structured is rejected instead of being duplicated.
//
// Supported: 32-bit scalars, vectors, matrices, arrays and structs; column-major uniform and
// storage buffers with explicit layout; Workgroup, Private and Function variables; located
// and built-in stage inputs and outputs; 2D images; GLSL.std.450 math; structured selections,
// switches and loops. Anything else that an entry point can reach is an error.
//
// Pure F#, zero native P/Invokes.

open System
open System.Collections.Generic
#if !RBT
open Rbt.Compiler.Core
#endif
open Gpu.Ir

// --- Limits -----------------------------------------------------------------

let private MaxWords = 262144
let private MaxIdBound = 4194304u
let private MaxDefinitions = 131072
let private MaxEntryPoints = 64
let private MaxFunctions = 1024
let private MaxBlocks = 16384
/// Nesting of types, and of composite constants.
let private MaxTypeDepth = 64
/// Nodes of one aggregate that is expanded to IR values or locals.
let private MaxAggregateNodes = 4096L
/// Nested calls below the entry point.
let private MaxCallDepth = 16
/// Nested IR blocks and calls together.
let private MaxNesting = 64
/// Instructions, aggregate nodes and dominator steps, over all entry points of one request.
let private MaxWork = 4194304
/// IR instructions, over all entry points of one request.
let private MaxIrInstructions = 262144

// --- SPIR-V constants -------------------------------------------------------

let private SpvMagic = 0x07230203u

// Opcodes
[<Literal>]
let private OpNop                      = 0u
[<Literal>]
let private OpUndef                    = 1u
[<Literal>]
let private OpSourceContinued          = 2u
[<Literal>]
let private OpSource                   = 3u
[<Literal>]
let private OpSourceExtension          = 4u
[<Literal>]
let private OpName                     = 5u
[<Literal>]
let private OpMemberName               = 6u
[<Literal>]
let private OpString                   = 7u
[<Literal>]
let private OpLine                     = 8u
[<Literal>]
let private OpExtension                = 10u
[<Literal>]
let private OpExtInstImport            = 11u
[<Literal>]
let private OpExtInst                  = 12u
[<Literal>]
let private OpMemoryModel              = 14u
[<Literal>]
let private OpEntryPoint               = 15u
[<Literal>]
let private OpExecutionMode            = 16u
[<Literal>]
let private OpCapability               = 17u
[<Literal>]
let private OpTypeVoid                 = 19u
[<Literal>]
let private OpTypeBool                 = 20u
[<Literal>]
let private OpTypeInt                  = 21u
[<Literal>]
let private OpTypeFloat                = 22u
[<Literal>]
let private OpTypeVector               = 23u
[<Literal>]
let private OpTypeMatrix               = 24u
[<Literal>]
let private OpTypeImage                = 25u
[<Literal>]
let private OpTypeSampler              = 26u
[<Literal>]
let private OpTypeSampledImage         = 27u
[<Literal>]
let private OpTypeArray                = 28u
[<Literal>]
let private OpTypeRuntimeArray         = 29u
[<Literal>]
let private OpTypeStruct               = 30u
[<Literal>]
let private OpTypePointer              = 32u
[<Literal>]
let private OpTypeFunction             = 33u
[<Literal>]
let private OpConstantTrue             = 41u
[<Literal>]
let private OpConstantFalse            = 42u
[<Literal>]
let private OpConstant                 = 43u
[<Literal>]
let private OpConstantComposite        = 44u
[<Literal>]
let private OpConstantNull             = 46u
[<Literal>]
let private OpSpecConstantTrue         = 48u
[<Literal>]
let private OpSpecConstantFalse        = 49u
[<Literal>]
let private OpSpecConstant             = 50u
[<Literal>]
let private OpSpecConstantComposite    = 51u
[<Literal>]
let private OpFunction                 = 54u
[<Literal>]
let private OpFunctionParameter        = 55u
[<Literal>]
let private OpFunctionEnd              = 56u
[<Literal>]
let private OpFunctionCall             = 57u
[<Literal>]
let private OpVariable                 = 59u
[<Literal>]
let private OpLoad                     = 61u
[<Literal>]
let private OpStore                    = 62u
[<Literal>]
let private OpCopyMemory               = 63u
[<Literal>]
let private OpCopyMemorySized          = 64u
[<Literal>]
let private OpAccessChain              = 65u
[<Literal>]
let private OpInBoundsAccessChain      = 66u
[<Literal>]
let private OpDecorate                 = 71u
[<Literal>]
let private OpMemberDecorate           = 72u
[<Literal>]
let private OpVectorExtractDynamic     = 77u
[<Literal>]
let private OpVectorInsertDynamic      = 78u
[<Literal>]
let private OpVectorShuffle            = 79u
[<Literal>]
let private OpCompositeConstruct       = 80u
[<Literal>]
let private OpCompositeExtract         = 81u
[<Literal>]
let private OpCompositeInsert          = 82u
[<Literal>]
let private OpCopyObject               = 83u
[<Literal>]
let private OpTranspose                = 84u
[<Literal>]
let private OpSampledImage             = 86u
[<Literal>]
let private OpImageSampleImplicitLod   = 87u
[<Literal>]
let private OpImageSampleExplicitLod   = 88u
[<Literal>]
let private OpImageFetch               = 95u
[<Literal>]
let private OpImageRead                = 98u
[<Literal>]
let private OpImageWrite               = 99u
[<Literal>]
let private OpImage                    = 100u
[<Literal>]
let private OpImageQuerySizeLod        = 103u
[<Literal>]
let private OpConvertFToU              = 109u
[<Literal>]
let private OpConvertFToS              = 110u
[<Literal>]
let private OpConvertSToF              = 111u
[<Literal>]
let private OpConvertUToF              = 112u
[<Literal>]
let private OpUConvert                 = 113u
[<Literal>]
let private OpSConvert                 = 114u
[<Literal>]
let private OpFConvert                 = 115u
[<Literal>]
let private OpBitcast                  = 124u
[<Literal>]
let private OpSNegate                  = 126u
[<Literal>]
let private OpFNegate                  = 127u
[<Literal>]
let private OpIAdd                     = 128u
[<Literal>]
let private OpFAdd                     = 129u
[<Literal>]
let private OpISub                     = 130u
[<Literal>]
let private OpFSub                     = 131u
[<Literal>]
let private OpIMul                     = 132u
[<Literal>]
let private OpFMul                     = 133u
[<Literal>]
let private OpUDiv                     = 134u
[<Literal>]
let private OpSDiv                     = 135u
[<Literal>]
let private OpFDiv                     = 136u
[<Literal>]
let private OpUMod                     = 137u
[<Literal>]
let private OpSRem                     = 138u
[<Literal>]
let private OpSMod                     = 139u
[<Literal>]
let private OpFRem                     = 140u
[<Literal>]
let private OpFMod                     = 141u
[<Literal>]
let private OpVectorTimesScalar        = 142u
[<Literal>]
let private OpMatrixTimesScalar        = 143u
[<Literal>]
let private OpVectorTimesMatrix        = 144u
[<Literal>]
let private OpMatrixTimesVector        = 145u
[<Literal>]
let private OpMatrixTimesMatrix        = 146u
[<Literal>]
let private OpOuterProduct             = 147u
[<Literal>]
let private OpDot                      = 148u
[<Literal>]
let private OpLogicalEqual             = 164u
[<Literal>]
let private OpLogicalNotEqual          = 165u
[<Literal>]
let private OpLogicalOr                = 166u
[<Literal>]
let private OpLogicalAnd               = 167u
[<Literal>]
let private OpLogicalNot               = 168u
[<Literal>]
let private OpSelect                   = 169u
[<Literal>]
let private OpIEqual                   = 170u
[<Literal>]
let private OpINotEqual                = 171u
[<Literal>]
let private OpUGreaterThan             = 172u
[<Literal>]
let private OpSGreaterThan             = 173u
[<Literal>]
let private OpUGreaterThanEqual        = 174u
[<Literal>]
let private OpSGreaterThanEqual        = 175u
[<Literal>]
let private OpULessThan                = 176u
[<Literal>]
let private OpSLessThan                = 177u
[<Literal>]
let private OpULessThanEqual           = 178u
[<Literal>]
let private OpSLessThanEqual           = 179u
[<Literal>]
let private OpFOrdEqual                = 180u
[<Literal>]
let private OpFUnordEqual              = 181u
[<Literal>]
let private OpFOrdNotEqual             = 182u
[<Literal>]
let private OpFUnordNotEqual           = 183u
[<Literal>]
let private OpFOrdLessThan             = 184u
[<Literal>]
let private OpFUnordLessThan           = 185u
[<Literal>]
let private OpFOrdGreaterThan          = 186u
[<Literal>]
let private OpFUnordGreaterThan        = 187u
[<Literal>]
let private OpFOrdLessThanEqual        = 188u
[<Literal>]
let private OpFUnordLessThanEqual      = 189u
[<Literal>]
let private OpFOrdGreaterThanEqual     = 190u
[<Literal>]
let private OpFUnordGreaterThanEqual   = 191u
[<Literal>]
let private OpShiftRightLogical        = 194u
[<Literal>]
let private OpShiftRightArithmetic     = 195u
[<Literal>]
let private OpShiftLeftLogical         = 196u
[<Literal>]
let private OpBitwiseOr                = 197u
[<Literal>]
let private OpBitwiseXor               = 198u
[<Literal>]
let private OpBitwiseAnd               = 199u
[<Literal>]
let private OpNot                      = 200u
[<Literal>]
let private OpDPdx                     = 207u
[<Literal>]
let private OpDPdy                     = 208u
[<Literal>]
let private OpDPdxFine                 = 210u
[<Literal>]
let private OpDPdyFine                 = 211u
[<Literal>]
let private OpDPdxCoarse               = 213u
[<Literal>]
let private OpDPdyCoarse               = 214u
[<Literal>]
let private OpEmitVertex               = 218u
[<Literal>]
let private OpEndStreamPrimitive       = 221u
[<Literal>]
let private OpControlBarrier           = 224u
[<Literal>]
let private OpMemoryBarrier            = 225u
[<Literal>]
let private OpAtomicStore              = 228u
[<Literal>]
let private OpAtomicExchange           = 229u
[<Literal>]
let private OpAtomicIAdd               = 234u
[<Literal>]
let private OpAtomicSMin               = 236u
[<Literal>]
let private OpAtomicUMin               = 237u
[<Literal>]
let private OpAtomicSMax               = 238u
[<Literal>]
let private OpAtomicUMax               = 239u
[<Literal>]
let private OpAtomicAnd                = 240u
[<Literal>]
let private OpAtomicOr                 = 241u
[<Literal>]
let private OpAtomicXor                = 242u
[<Literal>]
let private OpPhi                      = 245u
[<Literal>]
let private OpLoopMerge                = 246u
[<Literal>]
let private OpSelectionMerge           = 247u
[<Literal>]
let private OpLabel                    = 248u
[<Literal>]
let private OpBranch                   = 249u
[<Literal>]
let private OpBranchConditional        = 250u
[<Literal>]
let private OpSwitch                   = 251u
[<Literal>]
let private OpKill                     = 252u
[<Literal>]
let private OpReturn                   = 253u
[<Literal>]
let private OpReturnValue              = 254u
[<Literal>]
let private OpUnreachable              = 255u
[<Literal>]
let private OpLifetimeStart            = 256u
[<Literal>]
let private OpLifetimeStop             = 257u
[<Literal>]
let private OpNoLine                   = 317u
[<Literal>]
let private OpModuleProcessed          = 330u
[<Literal>]
let private OpTerminateInvocation      = 4416u
[<Literal>]
let private OpDecorateString           = 5632u
[<Literal>]
let private OpMemberDecorateString     = 5633u

// Execution models
[<Literal>]
let private ExecVertex    = 0u
[<Literal>]
let private ExecFragment  = 4u
[<Literal>]
let private ExecGLCompute = 5u

// Execution modes. Entry points with any other are rejected, as the IR cannot carry it.
[<Literal>]
let private ExecModeOriginUpperLeft    = 7u
[<Literal>]
let private ExecModeDepthReplacing     = 12u
[<Literal>]
let private ExecModeLocalSize          = 17u

// Storage classes
[<Literal>]
let private SCUniformConstant = 0u
[<Literal>]
let private SCInput           = 1u
[<Literal>]
let private SCUniform         = 2u
[<Literal>]
let private SCOutput          = 3u
[<Literal>]
let private SCWorkgroup       = 4u
[<Literal>]
let private SCPrivate         = 6u
[<Literal>]
let private SCFunction        = 7u
[<Literal>]
let private SCStorageBuffer   = 12u

// Decorations. The floating-point ones are rejected, as the IR cannot carry them. Those not
// listed do not change how a module is lowered.
[<Literal>]
let private DecBlock         = 2u
[<Literal>]
let private DecBufferBlock   = 3u
[<Literal>]
let private DecRowMajor      = 4u
[<Literal>]
let private DecArrayStride   = 6u
[<Literal>]
let private DecMatrixStride  = 7u
[<Literal>]
let private DecBuiltIn       = 11u
[<Literal>]
let private DecLocation      = 30u
[<Literal>]
let private DecComponent     = 31u
[<Literal>]
let private DecBinding       = 33u
[<Literal>]
let private DecDescriptorSet = 34u
[<Literal>]
let private DecOffset        = 35u
[<Literal>]
let private DecFPRoundingMode   = 39u
[<Literal>]
let private DecFPFastMathMode   = 40u
[<Literal>]
let private DecNoContraction    = 42u

// BuiltIns
[<Literal>]
let private BuiltInPosition           = 0u
[<Literal>]
let private BuiltInFragCoord          = 15u
[<Literal>]
let private BuiltInFrontFacing        = 17u
[<Literal>]
let private BuiltInFragDepth          = 22u
[<Literal>]
let private BuiltInNumWorkgroups      = 24u
[<Literal>]
let private BuiltInWorkgroupSize      = 25u
[<Literal>]
let private BuiltInWorkgroupId        = 26u
[<Literal>]
let private BuiltInLocalInvocationId  = 27u
[<Literal>]
let private BuiltInGlobalInvocationId = 28u
[<Literal>]
let private BuiltInVertexIndex        = 42u
[<Literal>]
let private BuiltInInstanceIndex      = 43u

let private Dim2D = 1u
let private ScopeWorkgroup = 2u
let private ImgOperandLod = 0x2u

// GLSL.std.450 op IDs
[<Literal>]
let private GLSL_Round       = 1u
[<Literal>]
let private GLSL_RoundEven   = 2u
[<Literal>]
let private GLSL_Trunc       = 3u
[<Literal>]
let private GLSL_FAbs        = 4u
[<Literal>]
let private GLSL_SAbs        = 5u
[<Literal>]
let private GLSL_FSign       = 6u
[<Literal>]
let private GLSL_SSign       = 7u
[<Literal>]
let private GLSL_Floor       = 8u
[<Literal>]
let private GLSL_Ceil        = 9u
[<Literal>]
let private GLSL_Fract       = 10u
[<Literal>]
let private GLSL_Radians     = 11u
[<Literal>]
let private GLSL_Degrees     = 12u
[<Literal>]
let private GLSL_Sin         = 13u
[<Literal>]
let private GLSL_Cos         = 14u
[<Literal>]
let private GLSL_Tan         = 15u
[<Literal>]
let private GLSL_Asin        = 16u
[<Literal>]
let private GLSL_Acos        = 17u
[<Literal>]
let private GLSL_Atan        = 18u
[<Literal>]
let private GLSL_Atan2       = 25u
[<Literal>]
let private GLSL_Pow         = 26u
[<Literal>]
let private GLSL_Exp         = 27u
[<Literal>]
let private GLSL_Log         = 28u
[<Literal>]
let private GLSL_Exp2        = 29u
[<Literal>]
let private GLSL_Log2        = 30u
[<Literal>]
let private GLSL_Sqrt        = 31u
[<Literal>]
let private GLSL_InverseSqrt = 32u
[<Literal>]
let private GLSL_FMin        = 37u
[<Literal>]
let private GLSL_UMin        = 38u
[<Literal>]
let private GLSL_SMin        = 39u
[<Literal>]
let private GLSL_FMax        = 40u
[<Literal>]
let private GLSL_UMax        = 41u
[<Literal>]
let private GLSL_SMax        = 42u
[<Literal>]
let private GLSL_FClamp      = 43u
[<Literal>]
let private GLSL_UClamp      = 44u
[<Literal>]
let private GLSL_SClamp      = 45u
[<Literal>]
let private GLSL_FMix        = 46u
[<Literal>]
let private GLSL_Step        = 48u
[<Literal>]
let private GLSL_SmoothStep  = 49u
[<Literal>]
let private GLSL_Fma         = 50u
[<Literal>]
let private GLSL_Length      = 66u
[<Literal>]
let private GLSL_Distance    = 67u
[<Literal>]
let private GLSL_Cross       = 68u
[<Literal>]
let private GLSL_Normalize   = 69u
[<Literal>]
let private GLSL_Reflect     = 71u
[<Literal>]
let private GLSL_NMin        = 79u
[<Literal>]
let private GLSL_NMax        = 80u
[<Literal>]
let private GLSL_NClamp      = 81u

// --- Errors and budget ------------------------------------------------------

exception private DecodeError of string
let private fail msg = raise (DecodeError msg)

/// Shared by everything one API call decodes, so repeated calls, large aggregates and many
/// entry points add up.
type private Budget() =
    let mutable work = 0
    let mutable instructions = 0
    member _.Work(n: int) : unit =
        if n > MaxWork - work then fail (sprintf "decoding needs more than %d steps" MaxWork)
        work <- work + n
    member _.Instruction() : unit =
        instructions <- instructions + 1
        if instructions > MaxIrInstructions then fail (sprintf "more than %d IR instructions" MaxIrInstructions)

// --- Module representation --------------------------------------------------

type private RawInstr = { Op: uint32; Ops: uint32[] }

/// Types refer to others by ID: distinct IDs of aggregates are distinct types, each with its
/// own decorations, and shared members are not expanded.
type private SpvTy =
    | SVoid
    | SBool
    | SInt of signed: bool
    | SFloat
    | SVec of elem: uint32 * count: int
    | SMat of column: uint32 * columns: int
    | SImage
    | SSampler
    | SSampledImage of image: uint32
    | SArray of elem: uint32 * length: int
    | SRuntimeArray of elem: uint32
    /// Offsets are decorated, or else packed.
    | SStruct of members: uint32[] * offsets: int64[]
    | SPtr of storage: uint32 * pointee: uint32
    | SFunc of result: uint32 * parameters: uint32[]

type private TypeInfo = {
    Shape: SpvTy
    Depth: int
    /// Size of the fully expanded type, saturating.
    Nodes: int64
    /// Extent in memory. Zero for types that have none.
    Bytes: int64
}

type private ConstVal =
    | CBoolean of bool
    | CWord of uint32
    | CComp of uint32[]
    /// Also OpUndef, for which zero is a valid choice.
    | CZero

type private SpvConst = { ConstType: uint32; Value: ConstVal; ConstDepth: int }

type private GlobalVar = { PtrType: uint32; Pointee: uint32; Storage: uint32; Init: uint32 option }

type private EntryPointInfo = {
    ExecModel: uint32
    EntryFn: uint32
    EntryName: string
    InterfaceIds: uint32[]
}

type private BasicBlock = {
    Label: uint32
    Code: RawInstr[]
    Merge: RawInstr option   // OpSelectionMerge or OpLoopMerge
    Term: RawInstr
}

type private PhiEdge = { PhiId: uint32; PhiType: uint32; Incoming: uint32 }

type private FuncInfo = {
    ResultType: uint32
    ParamTypes: uint32[]
    ParamIds: uint32[]
    Blocks: BasicBlock[]     // The first is the entry block
    BlockIndex: Dictionary<uint32, int>
    Preds: int[][]
#if RBT
    DomStart: int[]
    DomSize: int[]
#else
    /// Dominator tree computed by Rbt.Compiler.Core.Dominators.computeChk.
    Dom: DomInfo
#endif
    /// Phi assignments of each (predecessor, block) edge.
    PhiEdges: Dictionary<struct (uint32 * uint32), List<PhiEdge>>
}

/// (target, member or NoMember, decoration) -> operand, or zero if it has none.
type private Decorations = Dictionary<struct (uint32 * uint32 * uint32), uint32>

let private NoMember = 0xFFFFFFFFu

type private ParsedModule = {
    mutable GlslExtId: uint32 option
    mutable WorkgroupSize: (int * int * int) option
    EntryPoints: List<EntryPointInfo>
    LocalSizes: Dictionary<uint32, int * int * int>
    /// Entry points with a supported mode that only fragment stages can have.
    FragmentModes: HashSet<uint32>
    /// Entry points with an execution mode that the IR cannot carry.
    UnsupportedModes: HashSet<uint32>
    Names: Dictionary<uint32, string>
    Decorations: Decorations
    Types: Dictionary<uint32, TypeInfo>
    Consts: Dictionary<uint32, SpvConst>
    Globals: Dictionary<uint32, GlobalVar>
    Funcs: Dictionary<uint32, FuncInfo>
}

// --- Helpers ----------------------------------------------------------------

/// The string at an operand, and the index of the operand after it.
let private decodeString (ops: uint32[]) (start: int) : string * int =
    let bytes = List<byte>()
    let mutable i = start
    let mutable terminated = false
    while not terminated do
        if i >= ops.Length then fail "unterminated string literal"
        let mutable lane = 0
        while lane < 4 && not terminated do
            let b = byte ((ops.[i] >>> (8 * lane)) &&& 0xFFu)
            if b = 0uy then terminated <- true
            else bytes.Add b
            lane <- lane + 1
        i <- i + 1
    Gpu.RbtCompat.utf8String (bytes.ToArray()), i

let private toInt (what: string) (u: uint32) : int =
    if u > 0x7FFFFFFFu then fail (sprintf "%s %u is negative or out of range" what u)
    int u

let private saturated = 1L <<< 40
let private satAdd (a: int64) (b: int64) = min saturated (a + b)
let private satMul (a: int64) (b: int64) =
    if a = 0L || b = 0L then 0L
    elif a > saturated / b then saturated
    else min saturated (a * b)

let private decoration (m: ParsedModule) (target: uint32) (field: uint32) (dec: uint32) : uint32 option =
    match m.Decorations.TryGetValue(struct (target, field, dec)) with
    | true, operand -> Some operand
    | _ -> Option.None

let private typeInfo (m: ParsedModule) (id: uint32) : TypeInfo =
    match m.Types.TryGetValue id with
    | true, t -> t
    | _ -> fail (sprintf "type %%%u is undefined, or refers forward or to itself" id)

let private shapeOf (m: ParsedModule) (id: uint32) : SpvTy = (typeInfo m id).Shape

/// Whether two IDs are the same type. Aggregates are only ever the same as themselves.
let rec private sameType (m: ParsedModule) (a: uint32) (b: uint32) : bool =
    a = b
    || (match shapeOf m a, shapeOf m b with
        | SVoid, SVoid | SBool, SBool | SFloat, SFloat -> true
        | SInt x, SInt y -> x = y
        | SVec (x, n), SVec (y, k) | SMat (x, n), SMat (y, k) -> n = k && sameType m x y
        | SPtr (s, x), SPtr (t, y) -> s = t && sameType m x y
        | _ -> false)

let private irTypeOpt (m: ParsedModule) (id: uint32) : Ty option =
    let scalarKind = function
        | SBool -> Some Bool
        | SInt true -> Some I32
        | SInt false -> Some U32
        | SFloat -> Some F32
        | _ -> Option.None
    match shapeOf m id with
    | SVec (e, n) -> scalarKind (shapeOf m e) |> Option.map (fun k -> Vec (k, n))
    | shape -> scalarKind shape |> Option.map Scalar

let private irType (m: ParsedModule) (id: uint32) : Ty =
    match irTypeOpt m id with
    | Some t -> t
    | Option.None -> fail (sprintf "type %%%u is not a scalar or vector" id)

let private irTyScalar = function
    | Scalar s | Vec (s, _) -> s
    | Ptr _ -> fail "unexpected flat pointer"

let private irTyWidth = function
    | Vec (_, n) -> n
    | _ -> 1

/// A scalar or vector type of a given width.
let private shaped (kind: ScalarTy) (width: int) : Ty =
    if width = 1 then Scalar kind else Vec (kind, width)

let private zeroOf = function
    | F32 -> CF32 0.0f
    | I32 -> CI32 0
    | U32 -> CU32 0u
    | Bool -> CBool false

/// The same constant in every lane.
let private filled (ty: Ty) (c: Const) : Const =
    match ty with
    | Vec (_, n) -> CVec (List.init n (fun _ -> c))
    | _ -> c

// --- Types and constants ----------------------------------------------------

let private declareType (m: ParsedModule) (ins: RawInstr) : unit =
    let ops = ins.Ops
    let id = ops.[0]
    let arity ok = if not ok then fail (sprintf "malformed type %%%u (opcode %u)" id ins.Op)
    let add shape depth nodes bytes =
        if depth > MaxTypeDepth then fail (sprintf "type %%%u is nested more than %d deep" id MaxTypeDepth)
        if bytes > int64 Int32.MaxValue then fail (sprintf "type %%%u is too large" id)
        m.Types.[id] <- { Shape = shape; Depth = depth; Nodes = nodes; Bytes = bytes }
    let requireData (t: uint32) =
        match shapeOf m t with
        | SVoid | SFunc _ | SRuntimeArray _ -> fail (sprintf "type %%%u cannot contain %%%u" id t)
        | _ -> ()
    let stride (elem: TypeInfo) =
        match decoration m id NoMember DecArrayStride with
        | Some s ->
            if s = 0u || s % 4u <> 0u || int64 s < elem.Bytes then fail (sprintf "invalid ArrayStride %u on %%%u" s id)
            int64 s
        | Option.None -> elem.Bytes
    match ins.Op with
    | OpTypeVoid ->
        arity (ops.Length = 1)
        add SVoid 1 1L 0L
    | OpTypeBool ->
        arity (ops.Length = 1)
        add SBool 1 1L 4L
    | OpTypeInt ->
        arity (ops.Length = 3 && ops.[2] <= 1u)
        if ops.[1] <> 32u then fail (sprintf "unsupported %u-bit integer type" ops.[1])
        add (SInt (ops.[2] = 1u)) 1 1L 4L
    | OpTypeFloat ->
        arity (ops.Length = 2)
        if ops.[1] <> 32u then fail (sprintf "unsupported %u-bit float type" ops.[1])
        add SFloat 1 1L 4L
    | OpTypeVector ->
        arity (ops.Length = 3)
        match shapeOf m ops.[1] with
        | SBool | SInt _ | SFloat -> ()
        | _ -> fail (sprintf "vector %%%u does not have scalar components" id)
        if ops.[2] < 2u || ops.[2] > 4u then fail (sprintf "vector %%%u has %u components" id ops.[2])
        add (SVec (ops.[1], int ops.[2])) 2 1L (4L * int64 ops.[2])
    | OpTypeMatrix ->
        arity (ops.Length = 3)
        let column = typeInfo m ops.[1]
        match column.Shape with
        | SVec (e, _) when shapeOf m e = SFloat -> ()
        | _ -> fail (sprintf "matrix %%%u does not have float vector columns" id)
        if ops.[2] < 2u || ops.[2] > 4u then fail (sprintf "matrix %%%u has %u columns" id ops.[2])
        add (SMat (ops.[1], int ops.[2])) 3 (int64 ops.[2]) (int64 ops.[2] * column.Bytes)
    | OpTypeImage ->
        arity (ops.Length = 8 || ops.Length = 9)
        if shapeOf m ops.[1] <> SFloat then fail (sprintf "image %%%u is not a float image" id)
        if ops.[2] <> Dim2D || ops.[4] <> 0u || ops.[5] <> 0u then
            fail (sprintf "image %%%u is not a single-sampled, non-arrayed 2D image" id)
        add SImage 2 1L 0L
    | OpTypeSampler ->
        arity (ops.Length = 1)
        add SSampler 1 1L 0L
    | OpTypeSampledImage ->
        arity (ops.Length = 2)
        if shapeOf m ops.[1] <> SImage then fail (sprintf "sampled image %%%u has no image type" id)
        add (SSampledImage ops.[1]) 3 1L 0L
    | OpTypeArray ->
        arity (ops.Length = 3)
        requireData ops.[1]
        let elem = typeInfo m ops.[1]
        let length =
            match m.Consts.TryGetValue ops.[2] with
            | true, { ConstType = t; Value = CWord w } ->
                match shapeOf m t with
                | SInt _ when w > 0u -> toInt "array length" w
                | _ -> fail (sprintf "length of array %%%u is not a positive integer" id)
            | true, _ -> fail (sprintf "length of array %%%u is not a positive integer" id)
            | _ -> fail (sprintf "length %%%u of array %%%u is undefined, or refers forward or to itself" ops.[2] id)
        add (SArray (ops.[1], length)) (elem.Depth + 1)
            (satAdd 1L (satMul (int64 length) elem.Nodes)) (satMul (int64 length) (stride elem))
    | OpTypeRuntimeArray ->
        arity (ops.Length = 2)
        requireData ops.[1]
        let elem = typeInfo m ops.[1]
        stride elem |> ignore
        add (SRuntimeArray ops.[1]) (elem.Depth + 1) saturated 0L
    | OpTypeStruct ->
        let members = Array.sub ops 1 (ops.Length - 1)
        let offsets = Array.zeroCreate<int64> members.Length
        let mutable depth, nodes, extent = 0, 1L, 0L
        for i in 0 .. members.Length - 1 do
            match shapeOf m members.[i] with
            | SRuntimeArray _ when i = members.Length - 1 -> ()
            | _ -> requireData members.[i]
            let info = typeInfo m members.[i]
            let offset =
                match decoration m id (uint32 i) DecOffset with
                | Some o ->
                    if o % 4u <> 0u then fail (sprintf "misaligned Offset %u in %%%u" o id)
                    int64 o
                | Option.None -> extent
            offsets.[i] <- offset
            depth <- max depth info.Depth
            nodes <- satAdd nodes info.Nodes
            extent <- max extent (satAdd offset info.Bytes)
        // A trailing runtime array has no extent of its own, but its offset must still fit.
        add (SStruct (members, offsets)) (depth + 1) nodes extent
    | OpTypePointer ->
        arity (ops.Length = 3)
        add (SPtr (ops.[1], ops.[2])) ((typeInfo m ops.[2]).Depth + 1) 1L 0L
    | OpTypeFunction ->
        arity (ops.Length >= 2)
        let depth = Seq.max [ for i in 1 .. ops.Length - 1 -> (typeInfo m ops.[i]).Depth ]
        add (SFunc (ops.[1], Array.sub ops 2 (ops.Length - 2))) (depth + 1) 1L 0L
    | op -> fail (sprintf "unsupported type opcode %u" op)

let private constInfo (m: ParsedModule) (id: uint32) : SpvConst =
    match m.Consts.TryGetValue id with
    | true, c -> c
    | _ -> fail (sprintf "constant %%%u is undefined, or refers forward or to itself" id)

let private declareConst (m: ParsedModule) (ins: RawInstr) : unit =
    let ops = ins.Ops
    let tid, id = ops.[0], ops.[1]
    let exact n = if ops.Length <> n then fail (sprintf "malformed constant %%%u" id)
    let shape = shapeOf m tid
    let mutable depth = 1
    let value =
        match ins.Op, shape with
        | (OpConstantTrue | OpSpecConstantTrue), SBool ->
            exact 2
            CBoolean true
        | (OpConstantFalse | OpSpecConstantFalse), SBool ->
            exact 2
            CBoolean false
        | (OpConstant | OpSpecConstant), (SInt _ | SFloat) ->
            exact 3
            CWord ops.[2]
        | (OpConstantNull | OpUndef), (SBool | SInt _ | SFloat | SVec _ | SMat _ | SArray _ | SStruct _) ->
            exact 2
            CZero
        | (OpConstantComposite | OpSpecConstantComposite), (SVec _ | SMat _ | SArray _ | SStruct _) ->
            let parts = Array.sub ops 2 (ops.Length - 2)
            let count, partType =
                match shape with
                | SVec (e, n) | SMat (e, n) | SArray (e, n) -> n, (fun _ -> e)
                | SStruct (members, _) -> members.Length, (fun i -> members.[i])
                | _ -> fail "unexpected composite type"
            if parts.Length <> count then
                fail (sprintf "constant %%%u has %d constituents, expected %d" id parts.Length count)
            for i in 0 .. count - 1 do
                let part = constInfo m parts.[i]
                if not (sameType m part.ConstType (partType i)) then
                    fail (sprintf "constituent %d of constant %%%u has the wrong type" i id)
                depth <- max depth (part.ConstDepth + 1)
            if depth > MaxTypeDepth then fail (sprintf "constant %%%u is nested more than %d deep" id MaxTypeDepth)
            CComp parts
        | _ -> fail (sprintf "constant %%%u does not match its type" id)
    m.Consts.[id] <- { ConstType = tid; Value = value; ConstDepth = depth }
    if decoration m id NoMember DecBuiltIn = Some BuiltInWorkgroupSize then
        let word part =
            match constInfo m part with
            | { Value = CWord w } -> toInt "workgroup size" w
            | _ -> fail "WorkgroupSize is not an integer vector"
        match value with
        | CComp [| x; y; z |] -> m.WorkgroupSize <- Some (word x, word y, word z)
        | _ -> fail "WorkgroupSize is not a three-component vector"

// --- Control flow graphs ----------------------------------------------------

let private isTerminator (op: uint32) =
    match op with
    | OpBranch | OpBranchConditional | OpSwitch | OpReturn | OpReturnValue
    | OpKill | OpUnreachable | OpTerminateInvocation -> true
    | _ -> false

/// The labels a terminator can branch to.
let private branchTargets (term: RawInstr) : uint32[] =
    let ops = term.Ops
    let arity ok = if not ok then fail (sprintf "malformed terminator (opcode %u)" term.Op)
    match term.Op with
    | OpBranch ->
        arity (ops.Length = 1)
        [| ops.[0] |]
    | OpBranchConditional ->
        arity (ops.Length = 3 || ops.Length = 5)
        [| ops.[1]; ops.[2] |]
    | OpSwitch ->
        // Selectors are always 32-bit here, so each literal is one word.
        arity (ops.Length >= 2 && ops.Length % 2 = 0)
        [| for i in 1 .. 2 .. ops.Length - 1 -> ops.[i] |]
    | OpReturnValue ->
        arity (ops.Length = 1)
        [||]
    | _ ->
        arity (ops.Length = 0)
        [||]

let private isLoopHeader (block: BasicBlock) =
    match block.Merge with
    | Some m -> m.Op = OpLoopMerge
    | Option.None -> false

#if RBT
let private isReachableBlock (fn: FuncInfo) (b: int) : bool =
    fn.DomSize.[b] > 0

let private dominates (fn: FuncInfo) (a: int) (b: int) : bool =
    fn.DomStart.[a] <= fn.DomStart.[b] && fn.DomStart.[b] < fn.DomStart.[a] + fn.DomSize.[a]
#else
let private isReachableBlock (fn: FuncInfo) (b: int) : bool =
    DenseMap.contains fn.Dom.DomStart (BlockId.ofIndex b)

let private dominates (fn: FuncInfo) (a: int) (b: int) : bool =
    Dominators.dominates fn.Dom (BlockId.ofIndex a) (BlockId.ofIndex b)
#endif

/// Validate a function's blocks and compute its dominators.
let private analyzeFunction
    (budget: Budget) (name: uint32) (resultType: uint32) (paramTypes: uint32[]) (paramIds: uint32[])
    (blocks: BasicBlock[]) : FuncInfo =
    let n = blocks.Length
    let bad msg = fail (sprintf "function %%%u: %s" name msg)
    let index = Dictionary<uint32, int>(n)
    for i in 0 .. n - 1 do index.Add(blocks.[i].Label, i)
    let find (label: uint32) : int =
        match index.TryGetValue label with
        | true, i -> i
        | _ -> bad (sprintf "%%%u is not a block of this function" label)

    let succs = blocks |> Array.map (fun b -> branchTargets b.Term |> Array.map find |> Array.distinct)
    let predLists = Array.init n (fun _ -> List<int>())
    for i in 0 .. n - 1 do
        for s in succs.[i] do
            if s = 0 then bad "branch to the entry block"
            predLists.[s].Add i
    let preds = predLists |> Array.map (fun l -> l.ToArray())

    // Merge instructions
    let merges = HashSet<int>()
    for i in 0 .. n - 1 do
        let block = blocks.[i]
        match block.Merge with
        | Some m ->
            let isLoop = (m.Op = OpLoopMerge)
            if (if isLoop then m.Ops.Length < 3 else m.Ops.Length <> 2) then bad "malformed merge instruction"
            let merge = find m.Ops.[0]
            if merge = i || merge = 0 then bad "a block cannot merge at itself or at the entry block"
            if not (merges.Add merge) then bad (sprintf "%%%u is the merge block of two constructs" m.Ops.[0])
            match block.Term.Op with
            | OpBranchConditional -> ()
            | OpBranch when isLoop -> ()
            | OpSwitch when not isLoop -> ()
            | _ -> bad (sprintf "merge instruction of %%%u does not match its terminator" block.Label)
            if isLoop then
                let cont = find m.Ops.[1]
                if cont = merge || cont = 0 then bad "invalid continue target"
        | Option.None -> if block.Term.Op = OpSwitch then bad "OpSwitch without OpSelectionMerge"

#if RBT
    // Freestanding Cooper-Harvey-Kennedy dominator tree (zero external Compiler.Core dependency under rbtc).
    let state = Array.zeroCreate<byte> n
    let cursor = Array.zeroCreate<int> n
    let postorder = List<int>(n)
    let stack = Stack<int>()
    let visit root =
        state.[root] <- 1uy
        stack.Push root
        while stack.Count > 0 do
            let u = stack.Peek()
            if cursor.[u] < succs.[u].Length then
                let v = succs.[u].[cursor.[u]]
                cursor.[u] <- cursor.[u] + 1
                if state.[v] = 0uy then
                    state.[v] <- 1uy
                    stack.Push v
                elif state.[v] = 1uy && not (isLoopHeader blocks.[v]) then
                    bad (sprintf "cycle through %%%u, which is not a loop header" blocks.[v].Label)
            else
                state.[u] <- 2uy
                postorder.Add u
                stack.Pop() |> ignore
    if n > 0 then visit 0
    let order = postorder.ToArray() |> Array.rev
    for i in 0 .. n - 1 do
        if state.[i] = 0uy then visit i

    let rank = Array.create n (-1)
    for i in 0 .. order.Length - 1 do rank.[order.[i]] <- i
    let idom = Array.create n (-1)
    if n > 0 then idom.[0] <- 0
    let intersect a b =
        let mutable x = a
        let mutable y = b
        while x <> y do
            budget.Work 1
            if rank.[x] > rank.[y] then x <- idom.[x] else y <- idom.[y]
        x
    let mutable changed = true
    while changed do
        changed <- false
        for i in 1 .. order.Length - 1 do
            let b = order.[i]
            let mutable best = -1
            for p in preds.[b] do
                budget.Work 1
                if idom.[p] >= 0 then best <- (if best < 0 then p else intersect best p)
            if best <> idom.[b] then
                idom.[b] <- best
                changed <- true
    let domSize = Array.zeroCreate<int> n
    for i in order.Length - 1 .. -1 .. 0 do
        let b = order.[i]
        domSize.[b] <- domSize.[b] + 1
        if i > 0 then domSize.[idom.[b]] <- domSize.[idom.[b]] + domSize.[b]
    let domStart = Array.create n (-1)
    let free = Array.zeroCreate<int> n
    for i in 0 .. order.Length - 1 do
        let b = order.[i]
        if i = 0 then domStart.[b] <- 0
        else
            let parent = idom.[b]
            domStart.[b] <- free.[parent]
            free.[parent] <- free.[parent] + domSize.[b]
        free.[b] <- domStart.[b] + 1

    let phiEdges = Dictionary<struct (uint32 * uint32), List<PhiEdge>>()
    let fn =
        { ResultType = resultType; ParamTypes = paramTypes; ParamIds = paramIds
          Blocks = blocks; BlockIndex = index; Preds = preds
          DomStart = domStart; DomSize = domSize; PhiEdges = phiEdges }

    // Loops and selections
    let backEdges = Array.zeroCreate<int> n
    for u in order do
        for v in succs.[u] do
            if rank.[u] >= rank.[v] then
                if not (isLoopHeader blocks.[v]) || not (dominates fn v u) then bad "irreducible control flow"
                let cont = find blocks.[v].Merge.Value.Ops.[1]
                if not (isReachableBlock fn cont) || not (dominates fn cont u) then
                    bad (sprintf "back edge to %%%u is outside its continue construct" blocks.[v].Label)
                backEdges.[v] <- backEdges.[v] + 1
                if backEdges.[v] > 1 then bad (sprintf "loop %%%u has more than one back edge" blocks.[v].Label)
        match blocks.[u].Merge with
        | Some m ->
            let owned label =
                let b = find label
                not (isReachableBlock fn b) || dominates fn u b
            if not (owned m.Ops.[0]) || (m.Op = OpLoopMerge && not (owned m.Ops.[1])) then
                bad (sprintf "%%%u does not dominate its merge or continue block" blocks.[u].Label)
        | Option.None -> ()
#else
    // Build CFG view and compute RPO + Cooper-Harvey-Kennedy dominators via Rbt.Compiler.Core.
    let succMap = DenseMap.createForBlocks n
    let mutable edgeCount = 0
    for i in 0 .. n - 1 do
        let ss = succs.[i]
        edgeCount <- edgeCount + ss.Length
        let out = Array.zeroCreate<BlockId> ss.Length
        for j in 0 .. ss.Length - 1 do out.[j] <- BlockId.ofIndex ss.[j]
        DenseMap.set succMap (BlockId.ofIndex i) out
    let cfg : CfgView =
        { Entry = if n > 0 then BlockId.ofIndex 0 else BlockId.invalid
          BlockCount = n
          Succs = succMap }
    budget.Work (n + edgeCount)
    let dom = Dominators.computeChk cfg
    budget.Work dom.RpoOrder.Length

    // Unreachable blocks are not visited by computeChk; reject any cycle not through a loop header.
    if dom.RpoOrder.Length < n then
        let nonLoopSuccs = DenseMap.createForBlocks (n + 1)
        let unreachable = Array.zeroCreate<BlockId> (n - dom.RpoOrder.Length)
        let mutable ui = 0
        for i in 0 .. n - 1 do
            if not (DenseMap.contains dom.DomStart (BlockId.ofIndex i)) then
                unreachable.[ui] <- BlockId.ofIndex i
                ui <- ui + 1
            let ss = succs.[i]
            let mutable cnt = 0
            for j in 0 .. ss.Length - 1 do
                if not (isLoopHeader blocks.[ss.[j]]) then cnt <- cnt + 1
            let out = Array.zeroCreate<BlockId> cnt
            let mutable k = 0
            for j in 0 .. ss.Length - 1 do
                if not (isLoopHeader blocks.[ss.[j]]) then
                    out.[k] <- BlockId.ofIndex ss.[j]
                    k <- k + 1
            DenseMap.set nonLoopSuccs (BlockId.ofIndex i) out
        DenseMap.set nonLoopSuccs (BlockId.ofIndex n) unreachable
        if not (Cfg.isDag { Entry = BlockId.ofIndex n; BlockCount = n + 1; Succs = nonLoopSuccs }) then
            bad "cycle through a block that is not a loop header"

    let phiEdges = Dictionary<struct (uint32 * uint32), List<PhiEdge>>()
    let fn =
        { ResultType = resultType; ParamTypes = paramTypes; ParamIds = paramIds
          Blocks = blocks; BlockIndex = index; Preds = preds
          Dom = dom; PhiEdges = phiEdges }

    // Loops and selections
    let backEdges = Array.zeroCreate<int> n
    for oi in 0 .. dom.RpoOrder.Length - 1 do
        let ub = dom.RpoOrder.[oi]
        let u = BlockId.index ub
        let uRank = DenseMap.getOr dom.RpoRank ub -1
        for v in succs.[u] do
            let vb = BlockId.ofIndex v
            let vRank = DenseMap.getOr dom.RpoRank vb -1
            if uRank >= vRank then
                if not (isLoopHeader blocks.[v]) || not (dominates fn v u) then bad "irreducible control flow"
                let cont = find blocks.[v].Merge.Value.Ops.[1]
                if not (isReachableBlock fn cont) || not (dominates fn cont u) then
                    bad (sprintf "back edge to %%%u is outside its continue construct" blocks.[v].Label)
                backEdges.[v] <- backEdges.[v] + 1
                if backEdges.[v] > 1 then bad (sprintf "loop %%%u has more than one back edge" blocks.[v].Label)
        match blocks.[u].Merge with
        | Some m ->
            let owned label =
                let b = find label
                not (isReachableBlock fn b) || dominates fn u b
            if not (owned m.Ops.[0]) || (m.Op = OpLoopMerge && not (owned m.Ops.[1])) then
                bad (sprintf "%%%u does not dominate its merge or continue block" blocks.[u].Label)
        | Option.None -> ()
#endif

    // Phis and variables
    for i in 0 .. n - 1 do
        let block = blocks.[i]
        let mutable leading = true
        let mutable expectedOpt : HashSet<int> option = Option.None
        let getExpected () =
            match expectedOpt with
            | Some s -> s
            | Option.None ->
                let s = HashSet<int>()
                for p in preds.[i] do s.Add p |> ignore
                expectedOpt <- Some s
                s
        for ins in block.Code do
            if ins.Op <> OpPhi then leading <- false
            if ins.Op = OpVariable && i <> 0 then bad "OpVariable outside the entry block"
            if ins.Op = OpPhi then
                let ops = ins.Ops
                if not leading || i = 0 then bad (sprintf "misplaced OpPhi in %%%u" block.Label)
                if ops.Length % 2 <> 0 || (ops.Length - 2) / 2 <> preds.[i].Length then
                    bad (sprintf "OpPhi %%%u does not match the predecessors of its block" ops.[1])
                let seen = HashSet<int>()
                let expected = getExpected ()
                for j in 2 .. 2 .. ops.Length - 2 do
                    let p = find ops.[j + 1]
                    if not (expected.Contains p) || not (seen.Add p) then
                        bad (sprintf "OpPhi %%%u does not match the predecessors of its block" ops.[1])
                    let key = struct (ops.[j + 1], block.Label)
                    let edges =
                        match phiEdges.TryGetValue key with
                        | true, l -> l
                        | _ ->
                            let l = List<PhiEdge>()
                            phiEdges.Add(key, l)
                            l
                    edges.Add { PhiId = ops.[1]; PhiType = ops.[0]; Incoming = ops.[j] }
    fn

// --- Module parser ----------------------------------------------------------

/// The function being read.
type private FnBuilder = {
    Header: uint32[]
    ParamList: List<struct (uint32 * uint32)>
    Finished: List<BasicBlock>
    Body: List<RawInstr>
    /// Zero between blocks.
    mutable Current: uint32
    mutable Pending: RawInstr option
}

let private finishFunction (budget: Budget) (m: ParsedModule) (b: FnBuilder) : unit =
    let result, id, fnType = b.Header.[0], b.Header.[1], b.Header.[3]
    let paramTypes = [| for struct (t, _) in b.ParamList -> t |]
    let paramIds = [| for struct (_, p) in b.ParamList -> p |]
    match shapeOf m fnType with
    | SFunc (declared, parameters) ->
        if not (sameType m declared result)
           || parameters.Length <> paramTypes.Length
           || not (Gpu.RbtCompat.arrayForall2 (sameType m) parameters paramTypes) then
            fail (sprintf "function %%%u does not match its type" id)
    | _ -> fail (sprintf "function %%%u does not have a function type" id)
    m.Funcs.Add(id, analyzeFunction budget id result paramTypes paramIds (b.Finished.ToArray()))

let private parseModule (budget: Budget) (words: uint32[]) : ParsedModule =
    if words.Length < 5 then
        fail (sprintf "SPIR-V binary too short (%d words)" words.Length)
    if words.Length > MaxWords then
        fail (sprintf "SPIR-V binary too long (%d words, limit %d)" words.Length MaxWords)
    if words.[0] <> SpvMagic then
        fail (sprintf "invalid SPIR-V magic 0x%08x (expected 0x%08x)" words.[0] SpvMagic)
    if (words.[1] &&& 0xFF0000FFu) <> 0u then
        fail (sprintf "reserved bytes of SPIR-V version word 0x%08x are not zero" words.[1])
    if words.[4] <> 0u then fail (sprintf "unsupported SPIR-V instruction schema %u" words.[4])
    let major = (words.[1] >>> 16) &&& 0xFFu
    let minor = (words.[1] >>> 8) &&& 0xFFu
    if major <> 1u || minor > 5u then
        fail (sprintf "unsupported SPIR-V version %u.%u (supported: 1.0–1.5)" major minor)
    let bound = words.[3]
    if bound > MaxIdBound then fail (sprintf "ID bound %u exceeds %u" bound MaxIdBound)

    let m =
        { GlslExtId = Option.None; WorkgroupSize = Option.None
          EntryPoints = List(); LocalSizes = Dictionary()
          FragmentModes = HashSet(); UnsupportedModes = HashSet()
          Names = Dictionary(); Decorations = Dictionary(); Types = Dictionary()
          Consts = Dictionary(); Globals = Dictionary(); Funcs = Dictionary() }

    let defined = HashSet<uint32>()
    let define (id: uint32) =
        if id = 0u || id >= bound then fail (sprintf "ID %%%u is outside the bound %u" id bound)
        if not (defined.Add id) then fail (sprintf "ID %%%u is defined twice" id)
        if defined.Count > MaxDefinitions then fail (sprintf "more than %d definitions" MaxDefinitions)

    let decorate (target: uint32) (field: uint32) (dec: uint32) (extra: int) (operand: uint32) =
        let add expected =
            if extra <> expected then fail (sprintf "malformed decoration %u on %%%u" dec target)
            if not (Gpu.RbtCompat.dictTryAdd m.Decorations (struct (target, field, dec)) operand) then
                fail (sprintf "decoration %u on %%%u is repeated" dec target)
        match dec with
        | DecBlock | DecBufferBlock | DecRowMajor -> add 0
        | DecArrayStride | DecMatrixStride | DecBuiltIn | DecLocation | DecComponent
        | DecBinding | DecDescriptorSet | DecOffset -> add 1
        | DecNoContraction -> fail (sprintf "NoContraction decoration on %%%u is not supported" target)
        | DecFPRoundingMode -> fail (sprintf "FPRoundingMode decoration on %%%u is not supported" target)
        | DecFPFastMathMode -> fail (sprintf "FPFastMathMode decoration on %%%u is not supported" target)
        | _ -> ()

    let moduleInstr (ins: RawInstr) : unit =
        let ops = ins.Ops
        let need count = if ops.Length < count then fail (sprintf "malformed instruction (opcode %u)" ins.Op)
        let exactly count = if ops.Length <> count then fail (sprintf "malformed instruction (opcode %u)" ins.Op)
        /// The string that ends an instruction, with nothing after it.
        let lastString start =
            let s, next = decodeString ops start
            exactly next
            s
        match ins.Op with
        | OpCapability -> exactly 1
        | OpExtension | OpSourceContinued | OpSourceExtension | OpModuleProcessed -> lastString 0 |> ignore
        | OpSource ->
            need 2
            if ops.Length > 3 then lastString 3 |> ignore
        | OpDecorateString -> lastString 2 |> ignore
        | OpMemberDecorateString -> lastString 3 |> ignore
        | OpString ->
            need 2
            lastString 1 |> ignore
            define ops.[0]
        | OpMemoryModel ->
            exactly 2
            if ops.[0] <> 0u then fail "only the Logical addressing model is supported"
        | OpExtInstImport ->
            need 2
            define ops.[0]
            if lastString 1 = "GLSL.std.450" then m.GlslExtId <- Some ops.[0]
        | OpEntryPoint ->
            need 3
            if m.EntryPoints.Count = MaxEntryPoints then fail (sprintf "more than %d entry points" MaxEntryPoints)
            let name, next = decodeString ops 2
            let interfaceIds = Array.sub ops next (ops.Length - next)
            m.EntryPoints.Add { ExecModel = ops.[0]; EntryFn = ops.[1]; EntryName = name; InterfaceIds = interfaceIds }
        | OpExecutionMode ->
            need 2
            match ops.[1] with
            | ExecModeLocalSize ->
                if ops.Length <> 5 then fail "malformed LocalSize"
                let size (u: uint32) =
                    if u = 0u then fail "workgroup size is zero"
                    toInt "workgroup size" u
                m.LocalSizes.[ops.[0]] <- (size ops.[2], size ops.[3], size ops.[4])
            | ExecModeOriginUpperLeft | ExecModeDepthReplacing ->
                exactly 2
                m.FragmentModes.Add ops.[0] |> ignore
            | _ -> m.UnsupportedModes.Add ops.[0] |> ignore
        | OpName ->
            need 2
            m.Names.[ops.[0]] <- lastString 1
        | OpMemberName -> lastString 2 |> ignore
        | OpDecorate ->
            need 2
            decorate ops.[0] NoMember ops.[1] (ops.Length - 2) (if ops.Length > 2 then ops.[2] else 0u)
        | OpMemberDecorate ->
            need 3
            decorate ops.[0] ops.[1] ops.[2] (ops.Length - 3) (if ops.Length > 3 then ops.[3] else 0u)
        | OpTypeVoid | OpTypeBool | OpTypeInt | OpTypeFloat | OpTypeVector | OpTypeMatrix | OpTypeImage
        | OpTypeSampler | OpTypeSampledImage | OpTypeArray | OpTypeRuntimeArray | OpTypeStruct
        | OpTypePointer | OpTypeFunction ->
            need 1
            define ops.[0]
            declareType m ins
        | OpConstantTrue | OpConstantFalse | OpConstant | OpConstantComposite | OpConstantNull
        | OpSpecConstantTrue | OpSpecConstantFalse | OpSpecConstant | OpSpecConstantComposite | OpUndef ->
            need 2
            define ops.[1]
            declareConst m ins
        | OpVariable ->
            need 3
            define ops.[1]
            match shapeOf m ops.[0] with
            | SPtr (storage, pointee) when storage = ops.[2] && storage <> SCFunction ->
                let init = if ops.Length > 3 then Some ops.[3] else Option.None
                match init with
                | Some c when not (sameType m (constInfo m c).ConstType pointee) ->
                    fail (sprintf "initializer of %%%u has the wrong type" ops.[1])
                | _ -> ()
                m.Globals.Add(ops.[1], { PtrType = ops.[0]; Pointee = pointee; Storage = storage; Init = init })
            | _ -> fail (sprintf "variable %%%u does not match its pointer type" ops.[1])
        | op -> fail (sprintf "unsupported module-level opcode %u" op)

    let mutable current : FnBuilder option = Option.None
    let mutable blockCount = 0
    let mutable off = 5
    while off < words.Length do
        let wordCount = int (words.[off] >>> 16)
        let op = words.[off] &&& 0xFFFFu
        if wordCount < 1 then
            fail (sprintf "invalid wordCount 0 at word %d" off)
        if wordCount > words.Length - off then
            fail (sprintf "instruction opcode %u at word %d overruns buffer (wc=%d, len=%d)" op off wordCount words.Length)
        let ins = { Op = op; Ops = Array.sub words (off + 1) (wordCount - 1) }
        let ops = ins.Ops
        off <- off + wordCount
        match op, current with
        | (OpNop | OpLine | OpNoLine), _ ->
            if ops.Length <> (if op = OpLine then 3 else 0) then
                fail (sprintf "malformed instruction (opcode %u)" op)
        | OpFunction, Option.None ->
            if ops.Length <> 4 then fail "malformed OpFunction"
            define ops.[1]
            if m.Funcs.Count = MaxFunctions then fail (sprintf "more than %d functions" MaxFunctions)
            current <-
                Some { Header = ops; ParamList = List(); Finished = List(); Body = List()
                       Current = 0u; Pending = Option.None }
        | _, Option.None -> moduleInstr ins
        | OpFunctionParameter, Some fn ->
            if ops.Length <> 2 || fn.Current <> 0u || fn.Finished.Count > 0 then fail "misplaced OpFunctionParameter"
            define ops.[1]
            fn.ParamList.Add(struct (ops.[0], ops.[1]))
        | OpLabel, Some fn ->
            if ops.Length <> 1 then fail "malformed OpLabel"
            if fn.Current <> 0u then fail (sprintf "block %%%u has no terminator" fn.Current)
            define ops.[0]
            blockCount <- blockCount + 1
            if blockCount > MaxBlocks then fail (sprintf "more than %d blocks" MaxBlocks)
            fn.Current <- ops.[0]
        | OpFunctionEnd, Some fn ->
            if fn.Current <> 0u then fail (sprintf "block %%%u has no terminator" fn.Current)
            finishFunction budget m fn
            current <- Option.None
        | _, Some fn ->
            if fn.Current = 0u then fail (sprintf "opcode %u outside a block" op)
            match op with
            | OpFunction -> fail "nested OpFunction"
            | OpSelectionMerge | OpLoopMerge ->
                if fn.Pending.IsSome then fail (sprintf "block %%%u has two merge instructions" fn.Current)
                fn.Pending <- Some ins
            | _ when isTerminator op ->
                fn.Finished.Add { Label = fn.Current; Code = fn.Body.ToArray(); Merge = fn.Pending; Term = ins }
                fn.Body.Clear()
                fn.Pending <- Option.None
                fn.Current <- 0u
            | _ ->
                if fn.Pending.IsSome then
                    fail (sprintf "merge instruction of %%%u is not followed by its terminator" fn.Current)
                match op with
                | OpStore | OpCopyMemory | OpCopyMemorySized | OpImageWrite | OpControlBarrier
                | OpMemoryBarrier | OpAtomicStore | OpLifetimeStart | OpLifetimeStop -> ()
                | _ when op >= OpEmitVertex && op <= OpEndStreamPrimitive -> ()
                | _ ->
                    if ops.Length < 2 then fail (sprintf "malformed instruction (opcode %u)" op)
                    define ops.[1]
                fn.Body.Add ins
    if current.IsSome then fail "missing OpFunctionEnd"
    m

// --- Lowering representation ------------------------------------------------

type private Index =
    | Fixed of int
    /// An unsigned IR value.
    | Dynamic of ValueId

/// Function-scope storage of any expandable type.
type private LocalTarget =
    | LScalar of slot: ValueId * ty: Ty
    | LMat of columnSlots: ValueId[] * columnTy: Ty
    | LAgg of LocalTarget[]

type private IoSink =
    | Location of int
    | SystemValue of uint32

/// One scalar or vector stage input or output. Outputs are write-only in the IR, so each has
/// a local that always holds what was last stored.
type private IoSlot = { Sink: IoSink; SlotTy: Ty; Shadow: LocalTarget option }

type private MemSpace =
    | MUniform of set: int * binding: int
    | MBuffer of binding: int * elem: Ty
    | MShared

/// A byte address, as a constant plus an optional unsigned value.
type private MemLoc = {
    Base: int
    Offset: ValueId option
    /// MatrixStride of the enclosing member, or zero.
    MatStride: int
}

type private LowerVal =
    | VScalar of ValueId * Ty // Or a vector
    | VMat of columns: ValueId[] * columnTy: Ty
    | VAgg of LowerVal[]
    | VImage of binding: int
    | VSampler of binding: int
    | VSampled of binding: int * sampler: int option
    | VPtr of Pointer * pointee: uint32

and private Pointer =
    | PLocal of LocalTarget * path: Index list
    | PIo of IoSlot * path: Index list
    /// A whole interface block. Its members are resolved when they are accessed.
    | PIoBlock of variable: uint32
    | PMemory of MemSpace * MemLoc
    | PResource of LowerVal

[<Struct>]
type private Definition = { ValueType: uint32; Lowered: LowerVal; DefinedIn: int }

/// The state of one inlined call. Repeated calls share nothing.
type private Frame = {
    Fn: FuncInfo
    IsEntry: bool
    Values: Dictionary<uint32, Definition>
    PhiSlots: Dictionary<uint32, LocalTarget>
    Visited: HashSet<uint32>
    ReturnSlot: LocalTarget option
    /// Index of the block being lowered.
    mutable At: int
}

/// How control leaves a region that has been lowered.
type private Flow =
    /// At the end of the IR block, to the region's own stop label.
    | Falls
    /// Never at the end of the IR block.
    | Leaves
    /// At the end of the IR block, to the merge block of an enclosing construct, or out of an
    /// inlined function if the label is zero. Nothing else may run before that.
    | Escapes of uint32

type private LoopMode =
    /// The continue target does nothing, so continuing is an IR Continue.
    | Direct
    /// There is one edge to the continue target, which is lowered in place.
    | Inline
    /// The body is an inner IR loop that breaks to the continue construct after it.
    | Split

type private LoopContext = {
    LoopHeader: uint32
    LoopMerge: uint32
    LoopContinue: uint32
    Mode: LoopMode
    /// False in the continue construct.
    InBody: bool
    MergeReached: bool ref
    ContinueReached: bool ref
    /// Set before breaking out of a Split body to the merge block.
    ExitFlag: ValueId option ref
}

type private SwitchContext = {
    SwitchMerge: uint32
    Targets: HashSet<uint32>
    Started: HashSet<uint32>
    /// Flags of the targets that an earlier case falls through to.
    FallFlags: Dictionary<uint32, ValueId>
}

type private Context = {
    /// Label at which the region ends, or zero.
    Stop: uint32
    /// Enclosing merge blocks, up to the innermost loop.
    Outer: uint32 list
    Loop: LoopContext option
    Switch: SwitchContext option
}

type private Step =
    | Enter of uint32 * Context
    | Done of Flow

let private combine (a: Flow) (b: Flow) : Flow =
    match a, b with
    | Leaves, other | other, Leaves -> other
    | _ when a = b -> a
    | _ -> fail "unsupported control flow: a return or break is not the last thing its construct does"

/// The value an IR instruction defines.
let private resultOf (i: Instr) : struct (ValueId * Ty) voption =
    match i with
    | Instr.Const (v, t, _) | Instr.Bin (v, t, _, _, _) | Instr.Un (v, t, _, _) | Instr.Extract (v, t, _, _)
    | Instr.Insert (v, t, _, _, _) | Instr.Compose (v, t, _) | Instr.Select (v, t, _, _, _)
    | Instr.AllocLocal (v, t) | Instr.LoadLocal (v, t, _) | Instr.LoadInput (v, t, _) | Instr.LoadBuiltin (v, t, _)
    | Instr.LoadUniform (v, t, _, _) | Instr.LoadUniformOffset (v, t, _, _, _) | Instr.LoadBuffer (v, t, _, _)
    | Instr.SampleTexture (v, t, _, _) | Instr.SampleTextureLod (v, t, _, _, _)
    | Instr.SampleTextureWithSampler (v, t, _, _, _) | Instr.SampleTextureLodWithSampler (v, t, _, _, _, _)
    | Instr.TexelFetch (v, t, _, _, _) | Instr.TextureSize (v, t, _, _) | Instr.Dfdx (v, t, _) | Instr.Dfdy (v, t, _)
    | Instr.LoadShared (v, t, _) | Instr.AtomicBuffer (v, t, _, _, _, _) | Instr.AtomicShared (v, t, _, _, _)
    | Instr.LoadImage (v, t, _, _) | Instr.MatrixTimesVector (v, t, _, _) -> ValueSome (struct (v, t))
    | _ -> ValueNone

/// SPIR-V values are usable wherever their block dominates, such as after the loop that
/// defines them, but IR values only within their own IR block. Pass the others through locals.
let private repairScopes (budget: Budget) (nextId: int) (body: Block) : Block * int =
    let mutable next = nextId
    let fresh () =
        let v = next
        next <- next + 1
        v
    let visible = HashSet<ValueId>()
    let types = Dictionary<ValueId, Ty>()
    let slots = Dictionary<ValueId, ValueId>()
    let hide (scope: List<ValueId>) = for v in scope do visible.Remove v |> ignore

    let note v =
        if not (visible.Contains v) && not (slots.ContainsKey v) then slots.Add(v, fresh ())
        v
    let rec scan (block: Block) =
        let scope = List<ValueId>()
        for i in block.Instrs do
            match i with
            | Instr.If (c, t, e) ->
                note c |> ignore
                scan t
                scan e
            | Instr.Loop b -> scan b
            | _ -> Optimize.mapInstr note i |> ignore
            match resultOf i with
            | ValueSome (struct (v, t)) ->
                visible.Add v |> ignore
                types.[v] <- t
                scope.Add v
            | ValueNone -> ()
        hide scope
    scan body

    if slots.Count = 0 then (body, next)
    else
        let rec rewrite (block: Block) : Block =
            let scope = List<ValueId>()
            let out = List<Instr>()
            let add i =
                budget.Instruction()
                out.Add i
            let read v =
                if visible.Contains v then v
                else
                    let r = fresh ()
                    add (Instr.LoadLocal (r, types.[v], slots.[v]))
                    r
            for i in block.Instrs do
                match i with
                | Instr.If (c, t, e) ->
                    let cond = read c
                    out.Add(Instr.If (cond, rewrite t, rewrite e))
                | Instr.Loop b -> out.Add(Instr.Loop (rewrite b))
                | _ ->
                    let renamed = Optimize.mapInstr read i
                    out.Add renamed
                match resultOf i with
                | ValueSome (struct (v, _)) ->
                    visible.Add v |> ignore
                    scope.Add v
                    match slots.TryGetValue v with
                    | true, slot -> add (Instr.StoreLocal (slot, v))
                    | _ -> ()
                | ValueNone -> ()
            hide scope
            { Instrs = List.ofSeq out }
        let rewritten = rewrite body
        let allocs = [ for KeyValue (v, slot) in slots -> Instr.AllocLocal (slot, types.[v]) ]
        { Instrs = allocs @ rewritten.Instrs }, next

// --- Entry point lowering ---------------------------------------------------

let private stageOf (m: ParsedModule) (ep: EntryPointInfo) : Stage =
    match ep.ExecModel with
    | ExecVertex -> Stage.Vertex
    | ExecFragment -> Stage.Fragment
    | ExecGLCompute ->
        match m.WorkgroupSize, m.LocalSizes.TryGetValue(ep.EntryFn) with
        | Some size, _ -> Stage.Compute size
        | _, (true, size) -> Stage.Compute size
        | _ -> Stage.Compute (1, 1, 1)
    | other -> fail (sprintf "unsupported execution model %u" other)

let private decodeEntryPoint (budget: Budget) (m: ParsedModule) (ep: EntryPointInfo) : Kernel =
    let stage = stageOf m ep
    let shape id = shapeOf m id
    let irOf id = irType m id

    let functionOf (id: uint32) : FuncInfo =
        match m.Funcs.TryGetValue id with
        | true, f when f.Blocks.Length > 0 -> f
        | true, _ -> fail (sprintf "function %%%u has no body" id)
        | _ -> fail (sprintf "function %%%u not found" id)
    let entryFn = functionOf ep.EntryFn
    if shape entryFn.ResultType <> SVoid || entryFn.ParamIds.Length > 0 then
        fail (sprintf "entry point '%s' has parameters or a result" ep.EntryName)
    if m.UnsupportedModes.Contains ep.EntryFn then
        fail (sprintf "entry point '%s' has an unsupported execution mode" ep.EntryName)
    if (ep.ExecModel <> ExecFragment && m.FragmentModes.Contains ep.EntryFn)
       || (ep.ExecModel <> ExecGLCompute && m.LocalSizes.ContainsKey ep.EntryFn) then
        fail (sprintf "entry point '%s' has an execution mode of another stage" ep.EntryName)

    // --- IR emission ---

    let mutable nextId = 0
    let fresh () : ValueId =
        let v = nextId
        nextId <- nextId + 1
        v
    /// Runs once before the body: locals, their initial values, and constants.
    let prologue = List<Instr>()
    let mutable out = prologue
    let mutable nesting = 0
    let emit (i: Instr) =
        budget.Instruction()
        out.Add i
    let value (make: ValueId -> Instr) : ValueId =
        let v = fresh ()
        emit (make v)
        v
    let inPrologue (f: unit -> 'T) : 'T =
        let saved = out
        out <- prologue
        let result = f ()
        out <- saved
        result
    let nested (f: unit -> 'T) : 'T =
        nesting <- nesting + 1
        if nesting > MaxNesting then fail (sprintf "control flow and calls are nested more than %d deep" MaxNesting)
        let result = f ()
        nesting <- nesting - 1
        result
    let capture (f: unit -> unit) : Block =
        nested (fun () ->
            let saved = out
            let mine = List<Instr>()
            out <- mine
            f ()
            out <- saved
            { Instrs = List.ofSeq mine })
    let emptyBlock : Block = { Instrs = [] }

    let constant ty c = value (fun v -> Instr.Const (v, ty, c))
    let u32 (n: int) = constant (Scalar U32) (CU32 (uint32 n))
    let bin ty op a b = value (fun v -> Instr.Bin (v, ty, op, a, b))
    let un ty op a = value (fun v -> Instr.Un (v, ty, op, a))
    let select ty c a b = value (fun v -> Instr.Select (v, ty, c, a, b))
    let extract (x: ValueId) (ty: Ty) (lane: int) = value (fun v -> Instr.Extract (v, Scalar (irTyScalar ty), x, lane))
    let loadSlot ty slot = value (fun v -> Instr.LoadLocal (v, ty, slot))
    let newSlot (ty: Ty) : ValueId = inPrologue (fun () -> value (fun v -> Instr.AllocLocal (v, ty)))
    /// A local boolean that is initially false.
    let newFlag () : ValueId =
        let slot = newSlot (Scalar Bool)
        inPrologue (fun () -> emit (Instr.StoreLocal (slot, constant (Scalar Bool) (CBool false))))
        slot
    let setFlag slot b = emit (Instr.StoreLocal (slot, constant (Scalar Bool) (CBool b)))

    /// Vectors composed of one repeated scalar.
    let splats = Dictionary<ValueId, ValueId>()
    let compose (ty: Ty) (lanes: ValueId list) : ValueId =
        let v = value (fun v -> Instr.Compose (v, ty, lanes))
        if List.length (List.distinct lanes) = 1 then splats.[v] <- List.head lanes
        v

    /// Reinterpret the bits of each lane.
    let castKind (x: ValueId) (ty: Ty) (kind: ScalarTy) : ValueId =
        let from = irTyScalar ty
        let width = irTyWidth ty
        if from = kind then x
        else
            let asFloat =
                match from with
                | F32 -> x
                | I32 -> un (shaped F32 width) UnOp.BitcastIToF x
                | U32 -> un (shaped F32 width) UnOp.BitcastUToF x
                | Bool -> fail "cannot reinterpret a boolean"
            match kind with
            | F32 -> asFloat
            | I32 -> un (shaped I32 width) UnOp.BitcastFToI asFloat
            | U32 -> un (shaped U32 width) UnOp.BitcastFToU asFloat
            | Bool -> fail "cannot reinterpret as a boolean"

    // --- Aggregates and locals ---

    let requireExpandable (tid: uint32) =
        let nodes = (typeInfo m tid).Nodes
        if nodes > MaxAggregateNodes then
            fail (sprintf "type %%%u is too large to expand (limit %d values)" tid MaxAggregateNodes)
        budget.Work(int nodes)

    let rec allocate (tid: uint32) : LocalTarget =
        match shape tid with
        | SBool | SInt _ | SFloat | SVec _ ->
            let ty = irOf tid
            LScalar (newSlot ty, ty)
        | SMat (column, n) ->
            let ty = irOf column
            LMat (Array.init n (fun _ -> newSlot ty), ty)
        | SArray (elem, n) -> LAgg (Array.init n (fun _ -> allocate elem))
        | SStruct (members, _) -> LAgg (Array.map allocate members)
        | _ -> fail (sprintf "type %%%u cannot be held in a local variable or value" tid)
    let newLocal (tid: uint32) : LocalTarget =
        requireExpandable tid
        allocate tid

    let zeroVector ty = constant ty (filled ty (zeroOf (irTyScalar ty)))
    let rec zeroValue (tid: uint32) : LowerVal =
        match shape tid with
        | SBool | SInt _ | SFloat | SVec _ ->
            let ty = irOf tid
            VScalar (zeroVector ty, ty)
        | SMat (column, n) ->
            let ty = irOf column
            VMat (Array.init n (fun _ -> zeroVector ty), ty)
        | SArray (elem, n) -> VAgg (Array.init n (fun _ -> zeroValue elem))
        | SStruct (members, _) -> VAgg (Array.map zeroValue members)
        | _ -> fail (sprintf "type %%%u has no zero value" tid)

    let rec selectValue (cond: ValueId) (a: LowerVal) (b: LowerVal) : LowerVal =
        budget.Work 1
        match a, b with
        | VScalar (x, ty), VScalar (y, other) when ty = other -> VScalar (select ty cond x y, ty)
        | VMat (xs, ty), VMat (ys, other) when ty = other && xs.Length = ys.Length ->
            VMat (Gpu.RbtCompat.arrayMap2 (select ty cond) xs ys, ty)
        | VAgg xs, VAgg ys when xs.Length = ys.Length -> VAgg (Gpu.RbtCompat.arrayMap2 (selectValue cond) xs ys)
        | _ -> fail "cannot select between these values"

    let isAt (index: ValueId) (i: int) = bin (Scalar Bool) BinOp.Eq index (u32 i)
    let checkBounds i n = if i < 0 || i >= n then fail (sprintf "index %d is out of bounds (length %d)" i n)

    /// One of n values. A dynamic index that is out of bounds gives the first.
    let pick (n: int) (index: Index) (get: int -> LowerVal) : LowerVal =
        match index with
        | Fixed i ->
            checkBounds i n
            get i
        | Dynamic d ->
            let mutable result = get 0
            for i in 1 .. n - 1 do
                let candidate = get i
                result <- selectValue (isAt d i) candidate result
            result

    let rec project (v: LowerVal) (path: Index list) : LowerVal =
        match path, v with
        | [], _ -> v
        | index :: rest, VScalar (x, (Vec (k, n) as ty)) ->
            project (pick n index (fun i -> VScalar (extract x ty i, Scalar k))) rest
        | index :: rest, VMat (columns, ty) -> project (pick columns.Length index (fun i -> VScalar (columns.[i], ty))) rest
        | index :: rest, VAgg parts -> project (pick parts.Length index (fun i -> parts.[i])) rest
        | _ -> fail "index into a value that has no components"

    let insertLane (vector: ValueId) (ty: Ty) (index: Index) (x: ValueId) : ValueId =
        let insert into i = value (fun v -> Instr.Insert (v, ty, into, i, x))
        match index with
        | Fixed i ->
            checkBounds i (irTyWidth ty)
            insert vector i
        | Dynamic d ->
            let mutable result = vector
            for i in 0 .. irTyWidth ty - 1 do
                let inserted = insert result i
                result <- select ty (isAt d i) inserted result
            result

    let rec loadLocal (target: LocalTarget) (path: Index list) : LowerVal =
        budget.Work 1
        match target, path with
        | LScalar (slot, ty), _ -> project (VScalar (loadSlot ty slot, ty)) path
        | LMat (columns, ty), [] -> VMat (Array.map (loadSlot ty) columns, ty)
        | LMat (columns, ty), index :: rest ->
            pick columns.Length index (fun i -> loadLocal (LScalar (columns.[i], ty)) rest)
        | LAgg parts, [] -> VAgg (parts |> Array.map (fun part -> loadLocal part []))
        | LAgg parts, index :: rest -> pick parts.Length index (fun i -> loadLocal parts.[i] rest)

    /// Store where the guard, if any, is true. A dynamic index that is out of bounds stores nothing.
    let rec storeLocal (target: LocalTarget) (path: Index list) (guard: ValueId option) (v: LowerVal) : unit =
        budget.Work 1
        let write slot ty x =
            let stored =
                match guard with
                | Some g -> select ty g x (loadSlot ty slot)
                | Option.None -> x
            emit (Instr.StoreLocal (slot, stored))
        let each n index (store: int -> ValueId option -> unit) =
            match index with
            | Fixed i ->
                checkBounds i n
                store i guard
            | Dynamic d ->
                for i in 0 .. n - 1 do
                    let hit = isAt d i
                    let both =
                        match guard with
                        | Some g -> bin (Scalar Bool) BinOp.And g hit
                        | Option.None -> hit
                    store i (Some both)
        match target, path, v with
        | LScalar (slot, ty), [], VScalar (x, other) when ty = other -> write slot ty x
        | LScalar (slot, (Vec (k, _) as ty)), [ index ], VScalar (x, Scalar other) when k = other ->
            write slot ty (insertLane (loadSlot ty slot) ty index x)
        | LMat (columns, ty), [], VMat (xs, other) when ty = other && columns.Length = xs.Length ->
            for i in 0 .. xs.Length - 1 do write columns.[i] ty xs.[i]
        | LMat (columns, ty), index :: rest, _ ->
            each columns.Length index (fun i g -> storeLocal (LScalar (columns.[i], ty)) rest g v)
        | LAgg parts, [], VAgg xs when parts.Length = xs.Length ->
            for i in 0 .. xs.Length - 1 do storeLocal parts.[i] [] guard xs.[i]
        | LAgg parts, index :: rest, _ -> each parts.Length index (fun i g -> storeLocal parts.[i] rest g v)
        | _ -> fail "stored value does not match its variable"

    // --- Constants ---

    let constants = Dictionary<uint32, LowerVal>()
    let scalarConst (id: uint32) : Const =
        let c = constInfo m id
        match c.Value, irOf c.ConstType with
        | CZero, ty -> zeroOf (irTyScalar ty)
        | CBoolean b, _ -> CBool b
        | CWord w, Scalar F32 -> CF32 (Gpu.RbtCompat.uint32BitsToSingle w)
        | CWord w, Scalar I32 -> CI32 (int32 w)
        | CWord w, Scalar U32 -> CU32 w
        | _ -> fail (sprintf "constant %%%u is not a scalar" id)
    let rec buildConst (id: uint32) : LowerVal =
        let c = constInfo m id
        match c.Value, shape c.ConstType with
        | CZero, _ -> zeroValue c.ConstType
        | CComp parts, SVec _ ->
            let ty = irOf c.ConstType
            VScalar (constant ty (CVec [ for p in parts -> scalarConst p ]), ty)
        | CComp parts, SMat (column, _) ->
            let columnOf p =
                match buildConst p with
                | VScalar (v, _) -> v
                | _ -> fail (sprintf "matrix constant %%%u has an invalid column" id)
            VMat (Array.map columnOf parts, irOf column)
        | CComp parts, _ -> VAgg (Array.map buildConst parts)
        | _ ->
            let ty = irOf c.ConstType
            VScalar (constant ty (scalarConst id), ty)
    let constValue (id: uint32) : LowerVal =
        match constants.TryGetValue id with
        | true, v -> v
        | _ ->
            requireExpandable (constInfo m id).ConstType
            let v = inPrologue (fun () -> buildConst id)
            constants.Add(id, v)
            v

    // --- Stage inputs and outputs ---

    let interfaceIds = HashSet<uint32>()
    for id in ep.InterfaceIds do interfaceIds.Add id |> ignore
    let nameOf id fallback =
        match m.Names.TryGetValue id with
        | true, s when s <> "" -> s
        | _ -> fallback
    let ioMembers (g: GlobalVar) : uint32[] option =
        match shape g.Pointee with
        | SStruct (members, _) -> Some members
        | _ -> Option.None
    let ioBuiltIn variable (g: GlobalVar) field =
        if field = NoMember then decoration m variable NoMember DecBuiltIn
        else decoration m g.Pointee field DecBuiltIn
    let ioType (g: GlobalVar) field =
        match ioMembers g with
        | Some members when field <> NoMember -> members.[int field]
        | _ -> g.Pointee
    let ioLocation variable (g: GlobalVar) field : int =
        // NoMember if the variable is not a block, as is right for its own decorations.
        let owner = if field = NoMember then variable else g.Pointee
        if defaultArg (decoration m owner field DecComponent) 0u <> 0u then
            fail (sprintf "Component decoration on %%%u is not supported" variable)
        let first () = toInt "location" (defaultArg (decoration m variable NoMember DecLocation) 0u)
        if field = NoMember then first ()
        else
            match decoration m g.Pointee field DecLocation with
            | Some l -> toInt "location" l
            | Option.None -> toInt "location" (uint32 (first ()) + field)

    let ioSlots = Dictionary<struct (uint32 * uint32), IoSlot>()
    let ioSlot (variable: uint32) (field: uint32) : IoSlot =
        match ioSlots.TryGetValue(struct (variable, field)) with
        | true, slot -> slot
        | _ ->
            let g = m.Globals.[variable]
            let tid = ioType g field
            let ty = irOf tid
            let sink =
                match ioBuiltIn variable g field with
                | Some b -> SystemValue b
                | Option.None -> Location (ioLocation variable g field)
            let shadow =
                if g.Storage = SCInput then Option.None
                else
                    match sink, ty with
                    | Location _, _
                    | SystemValue BuiltInPosition, Vec (F32, 4)
                    | SystemValue BuiltInFragDepth, Scalar F32 -> ()
                    | SystemValue b, _ -> fail (sprintf "unsupported output BuiltIn %u, or its type" b)
                    let local = newLocal tid
                    // Lanes that were never stored are undefined, but should not vary between runs.
                    inPrologue (fun () -> storeLocal local [] Option.None (zeroValue tid))
                    Some local
            let slot = { Sink = sink; SlotTy = ty; Shadow = shadow }
            ioSlots.Add(struct (variable, field), slot)
            slot

    let loadSystemValue (builtin: uint32) (ty: Ty) (path: Index list) : LowerVal =
        let load t b = value (fun v -> Instr.LoadBuiltin (v, t, b))
        let require expected = if ty <> expected then fail (sprintf "BuiltIn %u has the wrong type" builtin)
        let triple x y z =
            require (Vec (U32, 3))
            match path with
            | [ Fixed i ] when i >= 0 && i < 3 -> VScalar (load (Scalar U32) (List.item i [ x; y; z ]), Scalar U32)
            | _ ->
                let lanes = [ for b in [ x; y; z ] -> load (Scalar U32) b ]
                project (VScalar (compose ty lanes, ty)) path
        let integer b =
            if ty <> Scalar I32 && ty <> Scalar U32 then fail (sprintf "BuiltIn %u has the wrong type" builtin)
            project (VScalar (load ty b, ty)) path
        match builtin with
        | BuiltInLocalInvocationId -> triple Builtin.WorkitemIdX Builtin.WorkitemIdY Builtin.WorkitemIdZ
        | BuiltInWorkgroupId -> triple Builtin.WorkgroupIdX Builtin.WorkgroupIdY Builtin.WorkgroupIdZ
        | BuiltInGlobalInvocationId ->
            triple Builtin.GlobalInvocationIdX Builtin.GlobalInvocationIdY Builtin.GlobalInvocationIdZ
        | BuiltInNumWorkgroups -> triple Builtin.NumWorkgroupsX Builtin.NumWorkgroupsY Builtin.NumWorkgroupsZ
        | BuiltInVertexIndex -> integer Builtin.VertexIndex
        | BuiltInInstanceIndex -> integer Builtin.InstanceIndex
        | BuiltInFragCoord ->
            require (Vec (F32, 4))
            project (VScalar (load ty Builtin.FragCoord, ty)) path
        | BuiltInFrontFacing ->
            require (Scalar Bool)
            project (VScalar (load ty Builtin.FrontFacing, ty)) path
        | other -> fail (sprintf "unsupported input BuiltIn %u" other)

    let loadIo (slot: IoSlot) (path: Index list) : LowerVal =
        match slot.Shadow, slot.Sink with
        | Some local, _ -> loadLocal local path
        | Option.None, Location l ->
            project (VScalar (value (fun v -> Instr.LoadInput (v, slot.SlotTy, l)), slot.SlotTy)) path
        | Option.None, SystemValue b -> loadSystemValue b slot.SlotTy path

    let storeIo (slot: IoSlot) (path: Index list) (v: LowerVal) : unit =
        match slot.Shadow with
        | Option.None -> fail "store to a stage input"
        | Some local ->
            storeLocal local path Option.None v
            // The IR stores whole outputs, so a store to some lanes repeats the others.
            let whole = if path.IsEmpty then v else loadLocal local []
            match whole, slot.Sink with
            | VScalar (x, _), Location l -> emit (Instr.StoreOutput (l, x))
            | VScalar (x, _), SystemValue BuiltInPosition -> emit (Instr.StoreBuiltin (Builtin.Position, x))
            | VScalar (x, _), SystemValue _ -> emit (Instr.StoreBuiltin (Builtin.FragDepth, x))
            | _ -> fail "stage output is not a scalar or vector"

    let inputDecls = List<InputDecl>()
    let outputDecls = List<OutputDecl>()
    let locations = HashSet<struct (uint32 * int)>()
    for id in interfaceIds do
        match m.Globals.TryGetValue id with
        | true, g when g.Storage = SCInput || g.Storage = SCOutput ->
            let isInput = (g.Storage = SCInput)
            let fields =
                match ioMembers g with
                | Some members -> [| for i in 0 .. members.Length - 1 -> uint32 i |]
                | Option.None -> [| NoMember |]
            for field in fields do
                if (ioBuiltIn id g field).IsNone then
                    let l = ioLocation id g field
                    let ty = irOf (ioType g field)
                    if not (locations.Add(struct (g.Storage, l))) then fail (sprintf "location %d is used twice" l)
                    let name =
                        let whole = nameOf id (sprintf "%s_%d" (if isInput then "in" else "out") l)
                        if field = NoMember then whole else sprintf "%s_%u" whole field
                    if isInput then inputDecls.Add { Index = l; Ty = ty; Name = name }
                    else outputDecls.Add { Index = l; Ty = ty; Name = name }
        | true, _ -> ()
        | _ -> fail (sprintf "interface variable %%%u not found" id)

    // --- Buffers and shared memory ---

    let uniformDecls = List<UniformDecl>()
    let bufferDecls = List<BufferDecl>()
    let textureDecls = List<TextureDecl>()
    let mutable sharedBytes = 0

    let addBytes (loc: MemLoc) (bytes: int64) : MemLoc =
        let total = int64 loc.Base + bytes
        if total < 0L || total > int64 Int32.MaxValue then fail "memory offset is out of range"
        { loc with Base = int total }
    let addScaled (loc: MemLoc) (index: Index) (stride: int64) : MemLoc =
        match index with
        | Fixed i -> addBytes loc (int64 i * stride)
        | Dynamic d ->
            if stride > int64 Int32.MaxValue then fail "stride is out of range"
            let scaled = if stride = 1L then d else bin (Scalar U32) BinOp.Mul d (u32 (int stride))
            let offset =
                match loc.Offset with
                | Some o -> bin (Scalar U32) BinOp.Add o scaled
                | Option.None -> scaled
            { loc with Offset = Some offset }
    let byteOffset (loc: MemLoc) : ValueId =
        match loc.Offset with
        | Option.None -> u32 loc.Base
        | Some o when loc.Base = 0 -> o
        | Some o -> bin (Scalar U32) BinOp.Add o (u32 loc.Base)

    let arrayStride (space: MemSpace) (tid: uint32) (elem: uint32) : int64 =
        match decoration m tid NoMember DecArrayStride, space with
        | Some s, _ -> int64 s
        | Option.None, MShared -> (typeInfo m elem).Bytes
        | _ -> fail (sprintf "array %%%u in a buffer has no ArrayStride" tid)
    let columnStride (space: MemSpace) (loc: MemLoc) (column: uint32) : int64 =
        let size = (typeInfo m column).Bytes
        match loc.MatStride, space with
        | 0, MShared -> size
        | 0, _ -> fail "matrix in a buffer has no MatrixStride"
        | s, _ ->
            if s % 4 <> 0 || int64 s < size then fail (sprintf "invalid MatrixStride %d" s)
            int64 s
    let memberLoc (space: MemSpace) (tid: uint32) (loc: MemLoc) (i: int) : MemLoc =
        let field = uint32 i
        match shape tid with
        | SStruct (_, offsets) ->
            if space <> MShared && (decoration m tid field DecOffset).IsNone then
                fail (sprintf "member %d of %%%u in a buffer has no Offset" i tid)
            if (decoration m tid field DecRowMajor).IsSome then fail "row-major matrices are not supported"
            let stride = toInt "MatrixStride" (defaultArg (decoration m tid field DecMatrixStride) 0u)
            let moved = addBytes loc offsets.[i]
            { moved with MatStride = stride }
        | _ -> fail (sprintf "type %%%u is not a structure" tid)

    let stepMemory (space: MemSpace) (tid: uint32) (loc: MemLoc) (index: Index) : MemLoc =
        match shape tid, index with
        | SStruct _, Fixed i -> memberLoc space tid loc i
        | (SArray (elem, _) | SRuntimeArray elem), _ -> addScaled loc index (arrayStride space tid elem)
        | SMat (column, _), _ -> addScaled loc index (columnStride space loc column)
        | SVec _, _ -> addScaled loc index 4L
        | _ -> fail (sprintf "invalid index into type %%%u" tid)

    let requireHostType space ty =
        if space <> MShared && irTyScalar ty = Bool then fail "booleans cannot be in a buffer"
    let loadLeaf (space: MemSpace) (ty: Ty) (loc: MemLoc) : ValueId =
        requireHostType space ty
        let offset = byteOffset loc
        match space with
        | MUniform (set, binding) -> value (fun v -> Instr.LoadUniformOffset (v, ty, set, binding, offset))
        | MShared -> value (fun v -> Instr.LoadShared (v, ty, offset))
        | MBuffer (binding, elem) ->
            // Backends index the buffer by its declared element, so only its kind is changed.
            let stored = if irTyWidth ty = irTyWidth elem then elem else ty
            let x = value (fun v -> Instr.LoadBuffer (v, stored, binding, offset))
            castKind x stored (irTyScalar ty)
    let storeLeaf (space: MemSpace) (ty: Ty) (loc: MemLoc) (x: ValueId) : unit =
        requireHostType space ty
        let offset = byteOffset loc
        match space with
        | MUniform _ -> fail "store to a uniform buffer"
        | MShared -> emit (Instr.StoreShared (offset, x))
        | MBuffer (binding, elem) ->
            let stored = if irTyWidth ty = irTyWidth elem then castKind x ty (irTyScalar elem) else x
            emit (Instr.StoreBuffer (binding, offset, stored))

    let rec loadMemory (space: MemSpace) (tid: uint32) (loc: MemLoc) : LowerVal =
        match shape tid with
        | SMat (column, n) ->
            let ty = irOf column
            VMat (Array.init n (fun i -> loadLeaf space ty (stepMemory space tid loc (Fixed i))), ty)
        | SArray (elem, n) -> VAgg (Array.init n (fun i -> loadMemory space elem (stepMemory space tid loc (Fixed i))))
        | SStruct (members, _) ->
            VAgg (members |> Array.mapi (fun i t -> loadMemory space t (stepMemory space tid loc (Fixed i))))
        | _ ->
            let ty = irOf tid
            VScalar (loadLeaf space ty loc, ty)
    let rec storeMemory (space: MemSpace) (tid: uint32) (loc: MemLoc) (v: LowerVal) : unit =
        let at i = stepMemory space tid loc (Fixed i)
        match shape tid, v with
        | SMat (column, n), VMat (columns, _) when columns.Length = n ->
            columns |> Array.iteri (fun i x -> storeLeaf space (irOf column) (at i) x)
        | SArray (elem, n), VAgg parts when parts.Length = n ->
            parts |> Array.iteri (fun i part -> storeMemory space elem (at i) part)
        | SStruct (members, _), VAgg parts when parts.Length = members.Length ->
            parts |> Array.iteri (fun i part -> storeMemory space members.[i] (at i) part)
        | (SBool | SInt _ | SFloat | SVec _), VScalar (x, ty) when ty = irOf tid -> storeLeaf space ty loc x
        | _ -> fail "stored value does not match its type"

    // --- Global variables ---

    let descriptor (variable: uint32) : int * int =
        toInt "descriptor set" (defaultArg (decoration m variable NoMember DecDescriptorSet) 0u),
        toInt "binding" (defaultArg (decoration m variable NoMember DecBinding) 0u)
    /// Only uniform buffers have a descriptor set in the IR.
    let bindingInSetZero variable =
        let set, binding = descriptor variable
        if set <> 0 then fail (sprintf "resource %%%u is in descriptor set %d; only uniform buffers can be" variable set)
        binding
    let declareTexture variable binding =
        if not (textureDecls |> Seq.exists (fun d -> d.Binding = binding)) then
            textureDecls.Add { Binding = binding; Name = nameOf variable (sprintf "tex_%d" binding) }

    let bufferPointer (variable: uint32) (g: GlobalVar) : Pointer =
        let members =
            match shape g.Pointee with
            | SStruct (members, _) when members.Length > 0 -> members
            | _ -> fail (sprintf "buffer %%%u is not a structure" variable)
        let isUnsized t = match shape t with SRuntimeArray _ -> true | _ -> false
        let isStorage =
            g.Storage = SCStorageBuffer
            || (decoration m g.Pointee NoMember DecBufferBlock).IsSome
            || isUnsized members.[members.Length - 1]
        let start = { Base = 0; Offset = Option.None; MatStride = 0 }
        if isStorage then
            let binding = bindingInSetZero variable
            // Aliases of one buffer are accessed through its first declaration.
            match bufferDecls |> Seq.tryFind (fun d -> d.Binding = binding) with
            | Some declared -> PMemory (MBuffer (binding, declared.ElementTy), start)
            | Option.None ->
                let first =
                    match shape members.[0] with
                    | SRuntimeArray e | SArray (e, _) -> e
                    | _ -> members.[0]
                let elem = defaultArg (irTypeOpt m first) (Scalar U32)
                let name = nameOf variable (sprintf "buf_%d" binding)
                bufferDecls.Add { Binding = binding; ElementTy = elem; Name = name }
                PMemory (MBuffer (binding, elem), start)
        else
            let set, binding = descriptor variable
            if not (uniformDecls |> Seq.exists (fun d -> d.Set = set && d.Binding = binding)) then
                let name = nameOf variable (sprintf "ubo_%d_%d" set binding)
                uniformDecls.Add { Set = set; Binding = binding; Ty = Vec (U32, 4); Name = name }
            PMemory (MUniform (set, binding), start)

    let resolveGlobal (variable: uint32) (g: GlobalVar) : Pointer =
        match g.Storage with
        | SCInput | SCOutput ->
            if not (interfaceIds.Contains variable) then
                fail (sprintf "%%%u is not in the interface of '%s'" variable ep.EntryName)
            if (ioMembers g).IsSome then PIoBlock variable else PIo (ioSlot variable NoMember, [])
        | SCPrivate ->
            let local = newLocal g.Pointee
            match g.Init with
            | Some c ->
                let initial = constValue c
                inPrologue (fun () -> storeLocal local [] Option.None initial)
            | Option.None -> ()
            PLocal (local, [])
        | _ when g.Init.IsSome -> fail (sprintf "initializer of %%%u is not supported" variable)
        | SCUniform | SCStorageBuffer -> bufferPointer variable g
        | SCUniformConstant ->
            let binding = bindingInSetZero variable
            match shape g.Pointee with
            | SSampledImage _ ->
                declareTexture variable binding
                PResource (VSampled (binding, Option.None))
            | SImage ->
                declareTexture variable binding
                PResource (VImage binding)
            | SSampler -> PResource (VSampler binding)
            | _ -> fail (sprintf "unsupported resource type of %%%u" variable)
        | SCWorkgroup ->
            let start = sharedBytes
            let size = max 4L (typeInfo m g.Pointee).Bytes
            if int64 start + size > int64 Int32.MaxValue then fail "too much workgroup memory"
            sharedBytes <- start + int size
            PMemory (MShared, { Base = start; Offset = Option.None; MatStride = 0 })
        | other -> fail (sprintf "unsupported storage class %u" other)

    let globals = Dictionary<uint32, LowerVal>()
    /// Resources are declared when they are first used, so entry points do not get each other's.
    let globalValue (variable: uint32) (g: GlobalVar) : LowerVal =
        match globals.TryGetValue variable with
        | true, v -> v
        | _ ->
            let v = VPtr (resolveGlobal variable g, g.Pointee)
            globals.Add(variable, v)
            v

    // --- Pointers ---

    let loadPointer (p: Pointer) (tid: uint32) : LowerVal =
        match p with
        | PResource v -> v
        | PIo (slot, path) -> loadIo slot path
        | PIoBlock variable ->
            let members = defaultArg (ioMembers m.Globals.[variable]) [||]
            VAgg (members |> Array.mapi (fun i _ -> loadIo (ioSlot variable (uint32 i)) []))
        | PLocal (local, path) ->
            requireExpandable tid
            loadLocal local path
        | PMemory (space, loc) ->
            requireExpandable tid
            loadMemory space tid loc

    let storePointer (p: Pointer) (tid: uint32) (v: LowerVal) : unit =
        match p, v with
        | PIo (slot, path), _ -> storeIo slot path v
        | PIoBlock variable, VAgg parts ->
            // Check every member first, so an unsupported one is not partly stored.
            let slots = parts |> Array.mapi (fun i _ -> ioSlot variable (uint32 i))
            Gpu.RbtCompat.arrayIter2 (fun slot part -> storeIo slot [] part) slots parts
        | PLocal (local, path), _ -> storeLocal local path Option.None v
        | PMemory (space, loc), _ -> storeMemory space tid loc v
        | _ -> fail "store through an unsupported pointer"

    let childType (tid: uint32) (index: Index) : uint32 =
        let within n =
            match index with
            | Fixed i -> checkBounds i n
            | Dynamic _ -> ()
        match shape tid, index with
        | SStruct (members, _), Fixed i ->
            checkBounds i members.Length
            members.[i]
        | SStruct _, Dynamic _ -> fail "structure index is not a constant"
        | (SArray (e, n) | SMat (e, n) | SVec (e, n)), _ ->
            within n
            e
        | SRuntimeArray e, _ -> e
        | _ -> fail (sprintf "index into type %%%u, which has no components" tid)

    let stepPointer (p: Pointer) (tid: uint32) (index: Index) : Pointer =
        match p, index with
        | PLocal (local, path), _ -> PLocal (local, path @ [ index ])
        | PIo (slot, path), _ -> PIo (slot, path @ [ index ])
        | PIoBlock variable, Fixed i -> PIo (ioSlot variable (uint32 i), [])
        | PMemory (space, loc), _ -> PMemory (space, stepMemory space tid loc index)
        | _ -> fail "index into an unsupported pointer"

    // --- Values ---

    let newFrame isEntry (fn: FuncInfo) (returnSlot: LocalTarget option) : Frame =
        { Fn = fn; IsEntry = isEntry; Values = Dictionary(); PhiSlots = Dictionary(); Visited = HashSet()
          ReturnSlot = returnSlot; At = 0 }
    let mutable frame = newFrame true entryFn Option.None

    /// The type and value of an ID as seen by a block.
    let lookupAt (at: int) (id: uint32) : uint32 * LowerVal =
        match frame.Values.TryGetValue id with
        | true, d ->
            if not (dominates frame.Fn d.DefinedIn at) then fail (sprintf "%%%u is used where it is not defined" id)
            d.ValueType, d.Lowered
        | _ ->
            match m.Consts.TryGetValue(id), m.Globals.TryGetValue(id) with
            | (true, c), _ -> c.ConstType, constValue id
            | _, (true, g) -> g.PtrType, globalValue id g
            | _ -> fail (sprintf "undefined SPIR-V value %%%u" id)
    let lookup id = lookupAt frame.At id
    let operand id = snd (lookup id)

    /// Define a result, checking that it has the type the module says it has.
    let define (tid: uint32) (id: uint32) (v: LowerVal) : unit =
        let matches =
            match v, shape tid with
            | VScalar (_, ty), _ -> irTypeOpt m tid = Some ty
            | VMat (columns, ty), SMat (column, n) -> columns.Length = n && irOf column = ty
            | VAgg parts, SArray (_, n) -> parts.Length = n
            | VAgg parts, SStruct (members, _) -> parts.Length = members.Length
            | VImage _, SImage | VSampler _, SSampler | VSampled _, SSampledImage _ -> true
            | VPtr (_, pointee), SPtr (_, declared) -> sameType m pointee declared
            | _ -> false
        if not matches then fail (sprintf "%%%u does not have its declared type" id)
        frame.Values.[id] <- { ValueType = tid; Lowered = v; DefinedIn = frame.At }

    let typedOperand (tid: uint32) (id: uint32) : LowerVal =
        let actual, v = lookup id
        if not (sameType m actual tid) then fail (sprintf "operand %%%u has the wrong type" id)
        v
    let vector (id: uint32) : ValueId * Ty =
        match operand id with
        | VScalar (v, ty) -> v, ty
        | _ -> fail (sprintf "operand %%%u is not a scalar or vector" id)
    let matrix (id: uint32) : ValueId[] * Ty =
        match operand id with
        | VMat (columns, ty) -> columns, ty
        | _ -> fail (sprintf "operand %%%u is not a matrix" id)
    /// An operand of a given width and kind. SPIR-V lets integers of either signedness be
    /// used where the opcode decides how they are interpreted.
    let operandAs (kind: ScalarTy) (width: int) (id: uint32) : ValueId =
        let v, ty = vector id
        let compatible =
            irTyWidth ty = width
            && (match irTyScalar ty, kind with
                | a, b when a = b -> true
                | (I32 | U32), (I32 | U32) -> true
                | _ -> false)
        if not compatible then fail (sprintf "operand %%%u has the wrong type" id)
        castKind v ty kind

    let indexOperand (id: uint32) : Index =
        match m.Consts.TryGetValue id with
        | true, c ->
            match c.Value, shape c.ConstType with
            | CWord w, SInt _ -> Fixed (toInt "index" w)
            | CZero, SInt _ -> Fixed 0
            | _ -> fail (sprintf "index %%%u is not an integer" id)
        | _ -> Dynamic (operandAs U32 1 id)

    /// Select each lane by its own condition.
    let selectLanes (cond: ValueId) (condTy: Ty) (ty: Ty) (a: ValueId) (b: ValueId) : ValueId =
        match condTy, splats.TryGetValue(cond) with
        | Scalar Bool, _ -> select ty cond a b
        | Vec (Bool, n), (true, c) when n = irTyWidth ty -> select ty c a b
        | Vec (Bool, n), _ when n = irTyWidth ty ->
            let lane i =
                let c = extract cond condTy i
                let x = extract a ty i
                let y = extract b ty i
                select (Scalar (irTyScalar ty)) c x y
            compose ty [ for i in 0 .. n - 1 -> lane i ]
        | _ -> fail "invalid selection condition"

    /// The matrix-vector product: columns weighted by the lanes of a vector. SPIR-V leaves the
    /// summation order open, so it stays one instruction for the backend to order.
    let matrixTimesVector (columns: ValueId[]) (columnTy: Ty) (weights: ValueId) (weightsTy: Ty) : ValueId =
        let inRange n = n >= 2 && n <= 4
        match columnTy with
        | Vec (F32, rows) when inRange rows && inRange columns.Length -> ()
        | _ -> fail "matrix does not have two to four float vector columns"
        if weightsTy <> Vec (F32, columns.Length) then fail "matrix and vector sizes do not match"
        value (fun v -> Instr.MatrixTimesVector (v, columnTy, List.ofArray columns, weights))

    // --- Instructions ---

    let emitGlslExt (tid: uint32) (extOp: uint32) (args: uint32[]) : LowerVal =
        let ty = irOf tid
        let kind, width = irTyScalar ty, irTyWidth ty
        let count n = if args.Length <> n then fail (sprintf "GLSL.std.450 instruction %u has %d operands" extOp args.Length)
        let arg k i = operandAs k width args.[i]
        /// Computed as one kind, and then reinterpreted if the result is the other integer kind.
        let result k v =
            if (k = F32) <> (kind = F32) || kind = Bool then
                fail (sprintf "GLSL.std.450 instruction %u has the wrong result type" extOp)
            VScalar (castKind v (shaped k width) kind, ty)
        let unary k op =
            count 1
            result k (un (shaped k width) op (arg k 0))
        let binary k op =
            count 2
            let a = arg k 0
            let b = arg k 1
            result k (bin (shaped k width) op a b)
        let clamp k =
            count 3
            let x = arg k 0
            let lo = arg k 1
            let hi = arg k 2
            result k (bin (shaped k width) BinOp.Min (bin (shaped k width) BinOp.Max x lo) hi)
        let f op a b = bin ty op a b
        let number x = constant ty (filled ty (CF32 x))
        let scaled k =
            count 1
            result F32 (f BinOp.Mul (arg F32 0) (number k))
        let three () =
            count 3
            if kind <> F32 then fail (sprintf "GLSL.std.450 instruction %u has the wrong result type" extOp)
            arg F32 0, arg F32 1, arg F32 2
        match extOp with
        | GLSL_Round -> unary F32 UnOp.Round
        // The direction in which the IR's Round takes ties depends on the backend.
        | GLSL_RoundEven -> fail "GLSL.std.450 RoundEven is not supported"
        | GLSL_Trunc -> unary F32 UnOp.Trunc
        | GLSL_FAbs -> unary F32 UnOp.Abs
        | GLSL_SAbs -> unary I32 UnOp.Abs
        | GLSL_FSign -> unary F32 UnOp.Sign
        | GLSL_SSign -> unary I32 UnOp.Sign
        | GLSL_Floor -> unary F32 UnOp.Floor
        | GLSL_Ceil -> unary F32 UnOp.Ceil
        | GLSL_Fract -> unary F32 UnOp.Fract
        | GLSL_Radians -> scaled (Gpu.RbtCompat.mathFPi / 180.0f)
        | GLSL_Degrees -> scaled (180.0f / Gpu.RbtCompat.mathFPi)
        | GLSL_Sin -> unary F32 UnOp.Sin
        | GLSL_Cos -> unary F32 UnOp.Cos
        | GLSL_Tan -> unary F32 UnOp.Tan
        | GLSL_Asin -> unary F32 UnOp.Asin
        | GLSL_Acos -> unary F32 UnOp.Acos
        | GLSL_Atan -> unary F32 UnOp.Atan
        | GLSL_Atan2 -> binary F32 BinOp.Atan2
        | GLSL_Pow -> binary F32 BinOp.Pow
        | GLSL_Exp ->
            count 1
            result F32 (un ty UnOp.Exp2 (f BinOp.Mul (arg F32 0) (number 1.4426950408889634f)))
        | GLSL_Exp2 -> unary F32 UnOp.Exp2
        | GLSL_Log ->
            count 1
            result F32 (f BinOp.Mul (un ty UnOp.Log2 (arg F32 0)) (number 0.6931471805599453f))
        | GLSL_Log2 -> unary F32 UnOp.Log2
        | GLSL_Sqrt -> unary F32 UnOp.Sqrt
        | GLSL_InverseSqrt -> unary F32 UnOp.Rsqrt
        | GLSL_FMin | GLSL_NMin -> binary F32 BinOp.Min
        | GLSL_UMin -> binary U32 BinOp.Min
        | GLSL_SMin -> binary I32 BinOp.Min
        | GLSL_FMax | GLSL_NMax -> binary F32 BinOp.Max
        | GLSL_UMax -> binary U32 BinOp.Max
        | GLSL_SMax -> binary I32 BinOp.Max
        | GLSL_FClamp | GLSL_NClamp -> clamp F32
        | GLSL_UClamp -> clamp U32
        | GLSL_SClamp -> clamp I32
        | GLSL_FMix ->
            let x, y, a = three ()
            let delta = f BinOp.Mul (f BinOp.Sub y x) a
            VScalar (f BinOp.Add x delta, ty)
        | GLSL_Step -> binary F32 BinOp.Step
        | GLSL_SmoothStep ->
            let e0, e1, x = three ()
            let ratio = f BinOp.Div (f BinOp.Sub x e0) (f BinOp.Sub e1 e0)
            let t = f BinOp.Min (f BinOp.Max ratio (number 0.0f)) (number 1.0f)
            let slope = f BinOp.Sub (number 3.0f) (f BinOp.Mul (number 2.0f) t)
            VScalar (f BinOp.Mul (f BinOp.Mul t t) slope, ty)
        // The IR has no fused operation, and a separate multiply and add may round twice.
        | GLSL_Fma -> fail "GLSL.std.450 Fma is not supported"
        | GLSL_Length | GLSL_Distance ->
            count (if extOp = GLSL_Length then 1 else 2)
            let a, aTy = vector args.[0]
            if ty <> Scalar F32 || irTyScalar aTy <> F32 then fail "invalid operands of Length or Distance"
            if extOp = GLSL_Length then VScalar (un ty UnOp.Length a, ty)
            else VScalar (bin ty BinOp.Distance a (operandAs F32 (irTyWidth aTy) args.[1]), ty)
        | GLSL_Cross ->
            if ty <> Vec (F32, 3) then fail "Cross needs three-component vectors"
            binary F32 BinOp.Cross
        | GLSL_Normalize -> unary F32 UnOp.Normalize
        | GLSL_Reflect -> binary F32 BinOp.Reflect
        | other -> fail (sprintf "unsupported GLSL.std.450 instruction %u" other)

    let emitArithmetic (op: uint32) (tid: uint32) (aId: uint32) (bId: uint32) : LowerVal =
        let ty = irOf tid
        let kind, width = irTyScalar ty, irTyWidth ty
        let wrongType () = fail (sprintf "opcode %u has the wrong result type" op)
        let operands k =
            let a = operandAs k width aId
            let b = operandAs k width bId
            a, b
        let isInteger = (kind = I32 || kind = U32)
        /// Integer arithmetic as one signedness, reinterpreted as the result's.
        let integer k bop =
            if not isInteger then wrongType ()
            let a, b = operands k
            VScalar (castKind (bin (shaped k width) bop a b) (shaped k width) kind, ty)
        let float bop =
            if kind <> F32 then wrongType ()
            let a, b = operands F32
            VScalar (bin ty bop a b, ty)
        let compare k bop =
            if kind <> Bool then wrongType ()
            let a, b = operands k
            VScalar (bin ty bop a b, ty)
        /// True for unordered operands, as the opposite ordered comparison is false.
        let unordered opposite =
            match compare F32 opposite with
            | VScalar (v, _) -> VScalar (un ty UnOp.Not v, ty)
            | other -> other
        /// Whether floats are ordered and different. Backends disagree on whether Ne is true for NaN.
        let lessOrGreater () =
            if kind <> Bool then wrongType ()
            let a, b = operands F32
            let less = bin ty BinOp.Lt a b
            let greater = bin ty BinOp.Gt a b
            bin ty BinOp.Or less greater
        /// Either signedness, but both operands the same.
        let compareIntegers bop =
            match irTyScalar (snd (vector aId)) with
            | (I32 | U32) as k -> compare k bop
            | _ -> fail (sprintf "opcode %u needs integers" op)
        match op with
        | OpIAdd -> integer kind BinOp.Add
        | OpISub -> integer kind BinOp.Sub
        | OpIMul -> integer kind BinOp.Mul
        | OpUDiv -> integer U32 BinOp.Div
        | OpSDiv -> integer I32 BinOp.Div
        | OpUMod -> integer U32 BinOp.Rem
        | OpSRem -> integer I32 BinOp.Rem
        | OpSMod ->
            // The remainder has the sign of the dividend, but the modulus that of the divisor.
            if not isInteger then wrongType ()
            let a, b = operands I32
            let ints, bools = shaped I32 width, shaped Bool width
            let rem = bin ints BinOp.Rem a b
            let zero = zeroVector ints
            let differs = bin bools BinOp.Lt (bin ints BinOp.Xor rem b) zero
            let adjust = bin bools BinOp.And (bin bools BinOp.Ne rem zero) differs
            let adjusted = bin ints BinOp.Add rem b
            VScalar (castKind (selectLanes adjust bools ints adjusted rem) ints kind, ty)
        | OpBitwiseAnd -> integer kind BinOp.And
        | OpBitwiseOr -> integer kind BinOp.Or
        | OpBitwiseXor -> integer kind BinOp.Xor
        | OpShiftLeftLogical -> integer kind BinOp.Shl
        | OpShiftRightLogical -> integer kind BinOp.LShr
        | OpShiftRightArithmetic -> integer kind BinOp.AShr
        | OpFAdd -> float BinOp.Add
        | OpFSub -> float BinOp.Sub
        | OpFMul -> float BinOp.Mul
        | OpFDiv -> float BinOp.Div
        | OpFRem -> float BinOp.Rem
        | OpFMod ->
            if kind <> F32 then wrongType ()
            let a, b = operands F32
            let quotient = un ty UnOp.Floor (bin ty BinOp.Div a b)
            VScalar (bin ty BinOp.Sub a (bin ty BinOp.Mul b quotient), ty)
        | OpLogicalAnd -> compare Bool BinOp.And
        | OpLogicalOr -> compare Bool BinOp.Or
        | OpLogicalEqual -> compare Bool BinOp.Eq
        | OpLogicalNotEqual -> compare Bool BinOp.Ne
        | OpIEqual -> compareIntegers BinOp.Eq
        | OpINotEqual -> compareIntegers BinOp.Ne
        | OpUGreaterThan -> compare U32 BinOp.Gt
        | OpSGreaterThan -> compare I32 BinOp.Gt
        | OpUGreaterThanEqual -> compare U32 BinOp.Ge
        | OpSGreaterThanEqual -> compare I32 BinOp.Ge
        | OpULessThan -> compare U32 BinOp.Lt
        | OpSLessThan -> compare I32 BinOp.Lt
        | OpULessThanEqual -> compare U32 BinOp.Le
        | OpSLessThanEqual -> compare I32 BinOp.Le
        | OpFOrdEqual -> compare F32 BinOp.Eq
        | OpFOrdNotEqual -> VScalar (lessOrGreater (), ty)
        | OpFOrdLessThan -> compare F32 BinOp.Lt
        | OpFOrdGreaterThan -> compare F32 BinOp.Gt
        | OpFOrdLessThanEqual -> compare F32 BinOp.Le
        | OpFOrdGreaterThanEqual -> compare F32 BinOp.Ge
        | OpFUnordNotEqual -> unordered BinOp.Eq
        | OpFUnordLessThan -> unordered BinOp.Ge
        | OpFUnordGreaterThan -> unordered BinOp.Le
        | OpFUnordLessThanEqual -> unordered BinOp.Gt
        | OpFUnordGreaterThanEqual -> unordered BinOp.Lt
        | OpFUnordEqual -> VScalar (un ty UnOp.Not (lessOrGreater ()), ty)
        | other -> fail (sprintf "unsupported SPIR-V opcode %u" other)

    let construct (tid: uint32) (parts: uint32[]) : LowerVal =
        let exactly n = if parts.Length <> n then fail (sprintf "composite has %d constituents, expected %d" parts.Length n)
        match shape tid with
        | SVec (_, n) ->
            let ty = irOf tid
            let lanes = List<ValueId>()
            for part in parts do
                let v, partTy = vector part
                if irTyScalar partTy <> irTyScalar ty then fail "vector constituent has the wrong type"
                match partTy with
                | Vec (_, w) -> for i in 0 .. w - 1 do lanes.Add(extract v partTy i)
                | _ -> lanes.Add v
                if lanes.Count > n then fail "too many vector constituents"
            if lanes.Count <> n then fail "too few vector constituents"
            VScalar (compose ty (List.ofSeq lanes), ty)
        | SMat (column, n) ->
            exactly n
            let ty = irOf column
            VMat (parts |> Array.map (operandAs F32 (irTyWidth ty)), ty)
        | SArray (elem, n) ->
            exactly n
            VAgg (parts |> Array.map (typedOperand elem))
        | SStruct (members, _) ->
            exactly members.Length
            VAgg (Gpu.RbtCompat.arrayMap2 typedOperand members parts)
        | _ -> fail (sprintf "type %%%u is not a composite" tid)

    let rec insertInto (composite: LowerVal) (path: int list) (part: LowerVal) : LowerVal =
        let replaced (xs: 'T[]) i x =
            checkBounds i xs.Length
            budget.Work xs.Length
            let copy = Array.copy xs
            copy.[i] <- x
            copy
        match composite, path, part with
        | _, [], _ -> part
        | VScalar (v, (Vec (k, _) as ty)), [ i ], VScalar (x, Scalar other) when k = other ->
            VScalar (insertLane v ty (Fixed i) x, ty)
        | VMat (columns, ty), i :: rest, _ ->
            checkBounds i columns.Length
            match insertInto (VScalar (columns.[i], ty)) rest part with
            | VScalar (x, other) when other = ty -> VMat (replaced columns i x, ty)
            | _ -> fail "inserted column has the wrong type"
        | VAgg parts, i :: rest, _ ->
            checkBounds i parts.Length
            VAgg (replaced parts i (insertInto parts.[i] rest part))
        | _ -> fail "inserted value does not match its composite"

    let sampledImage (id: uint32) =
        match operand id with
        | VSampled (binding, sampler) -> binding, sampler
        | _ -> fail (sprintf "%%%u is not a sampled image" id)
    let imageBinding (id: uint32) =
        match operand id with
        | VImage binding -> binding
        | _ -> fail (sprintf "%%%u is not an image" id)
    /// The first two lanes. SPIR-V ignores the rest for 2D images.
    let coordinate (isFloat: bool) (id: uint32) : ValueId =
        let v, ty = vector id
        if (irTyScalar ty = F32) <> isFloat || irTyScalar ty = Bool || irTyWidth ty < 2 then
            fail (sprintf "invalid image coordinate %%%u" id)
        if irTyWidth ty = 2 then v
        else
            let x = extract v ty 0
            let y = extract v ty 1
            compose (Vec (irTyScalar ty, 2)) [ x; y ]
    let requireTexel ty = if ty <> Vec (F32, 4) then fail "image operation does not give four floats"
    /// The Lod image operand, which is the only one supported.
    let lodOperand (ops: uint32[]) (at: int) : uint32 option =
        if ops.Length <= at then Option.None
        elif ops.[at] = 0u && ops.Length = at + 1 then Option.None
        elif ops.[at] = ImgOperandLod && ops.Length = at + 2 then Some ops.[at + 1]
        else fail (sprintf "unsupported image operands 0x%x" ops.[at])

    let emitAtomic (op: uint32) (ty: Ty) (pointer: LowerVal) (xId: uint32) : LowerVal =
        let kind, atomic =
            match op with
            | OpAtomicSMin -> I32, AMin
            | OpAtomicUMin -> U32, AMin
            | OpAtomicSMax -> I32, AMax
            | OpAtomicUMax -> U32, AMax
            | OpAtomicIAdd -> irTyScalar ty, AAdd
            | OpAtomicAnd -> irTyScalar ty, AAnd
            | OpAtomicOr -> irTyScalar ty, AOr
            | OpAtomicXor -> irTyScalar ty, AXor
            | _ -> irTyScalar ty, AXchg
        if ty <> Scalar I32 && ty <> Scalar U32 then fail "atomic operation is not on an integer"
        let x = operandAs kind 1 xId
        let old =
            match pointer with
            | VPtr (PMemory (space, loc), pointee) when irTypeOpt m pointee = Some ty ->
                let offset = byteOffset loc
                match space with
                | MBuffer (binding, _) ->
                    value (fun v -> Instr.AtomicBuffer (v, Scalar kind, atomic, binding, offset, x))
                | MShared -> value (fun v -> Instr.AtomicShared (v, Scalar kind, atomic, offset, x))
                | MUniform _ -> fail "atomic operation on a uniform buffer"
            | _ -> fail "atomic operation on an unsupported pointer"
        VScalar (castKind old (Scalar kind) (irTyScalar ty), ty)

    /// Lower one instruction other than OpPhi, OpFunctionCall and OpMemoryBarrier.
    let emitInstr (ins: RawInstr) : unit =
        let ops = ins.Ops
        let need n = if ops.Length < n then fail (sprintf "malformed instruction (opcode %u)" ins.Op)
        let exactly n = if ops.Length <> n then fail (sprintf "malformed instruction (opcode %u)" ins.Op)
        let result v = define ops.[0] ops.[1] v
        let resultScalar v = result (VScalar (v, irOf ops.[0]))
        let pointerOperand id =
            match operand id with
            | VPtr (p, pointee) -> p, pointee
            | _ -> fail (sprintf "%%%u is not a pointer" id)
        match ins.Op with
        | OpUndef ->
            exactly 2
            requireExpandable ops.[0]
            result (zeroValue ops.[0])

        | OpVariable ->
            need 3
            match shape ops.[0] with
            | SPtr (SCFunction, pointee) when ops.[2] = SCFunction ->
                let local = newLocal pointee
                if ops.Length > 3 then storeLocal local [] Option.None (typedOperand pointee ops.[3])
                result (VPtr (PLocal (local, []), pointee))
            | _ -> fail (sprintf "variable %%%u does not match its pointer type" ops.[1])

        | OpAccessChain | OpInBoundsAccessChain ->
            need 3
            let baseType = fst (lookup ops.[2])
            match shape baseType, shape ops.[0] with
            | SPtr (a, _), SPtr (b, _) when a = b -> ()
            | _ -> fail (sprintf "access chain %%%u changes storage class" ops.[1])
            let mutable pointer, tid = pointerOperand ops.[2]
            for i in 3 .. ops.Length - 1 do
                let index = indexOperand ops.[i]
                let child = childType tid index
                pointer <- stepPointer pointer tid index
                tid <- child
            result (VPtr (pointer, tid))

        | OpLoad ->
            need 3
            let pointer, tid = pointerOperand ops.[2]
            if not (sameType m tid ops.[0]) then fail (sprintf "load %%%u has the wrong type" ops.[1])
            result (loadPointer pointer tid)

        | OpStore ->
            need 2
            let pointer, tid = pointerOperand ops.[0]
            storePointer pointer tid (typedOperand tid ops.[1])

        | OpCopyMemory ->
            need 2
            let target, tid = pointerOperand ops.[0]
            let source, sourceType = pointerOperand ops.[1]
            if not (sameType m tid sourceType) then fail "OpCopyMemory between different types"
            storePointer target tid (loadPointer source sourceType)

        | OpCopyObject ->
            exactly 3
            result (typedOperand ops.[0] ops.[2])

        | OpCompositeConstruct ->
            need 3
            result (construct ops.[0] (Array.sub ops 2 (ops.Length - 2)))

        | OpCompositeExtract ->
            need 4
            result (project (operand ops.[2]) [ for i in 3 .. ops.Length - 1 -> Fixed (toInt "index" ops.[i]) ])

        | OpCompositeInsert ->
            need 5
            let path = [ for i in 4 .. ops.Length - 1 -> toInt "index" ops.[i] ]
            let part = operand ops.[2]
            result (insertInto (typedOperand ops.[0] ops.[3]) path part)

        | OpVectorShuffle ->
            need 6
            let a, aTy = vector ops.[2]
            let b, bTy = vector ops.[3]
            let ty = irOf ops.[0]
            if irTyWidth ty <> ops.Length - 4 || irTyScalar aTy <> irTyScalar ty || irTyScalar bTy <> irTyScalar ty then
                fail (sprintf "OpVectorShuffle %%%u has the wrong type" ops.[1])
            let lane (literal: uint32) =
                if literal = 0xFFFFFFFFu then zeroVector (Scalar (irTyScalar ty)) // Undefined
                else
                    let i = toInt "shuffle index" literal
                    if i < irTyWidth aTy then extract a aTy i
                    else
                        checkBounds (i - irTyWidth aTy) (irTyWidth bTy)
                        extract b bTy (i - irTyWidth aTy)
            resultScalar (compose ty [ for i in 4 .. ops.Length - 1 -> lane ops.[i] ])

        | OpVectorExtractDynamic ->
            exactly 4
            let v, ty = vector ops.[2]
            result (project (VScalar (v, ty)) [ indexOperand ops.[3] ])

        | OpVectorInsertDynamic ->
            exactly 5
            let v, ty = vector ops.[2]
            let part = operandAs (irTyScalar ty) 1 ops.[3]
            if irTyWidth ty < 2 then fail "OpVectorInsertDynamic into a scalar"
            result (VScalar (insertLane v ty (indexOperand ops.[4]) part, ty))

        | OpTranspose ->
            exactly 3
            let columns, ty = matrix ops.[2]
            let rowTy = Vec (F32, columns.Length)
            let row r = compose rowTy [ for c in columns -> extract c ty r ]
            result (VMat (Array.init (irTyWidth ty) row, rowTy))

        | OpSampledImage ->
            exactly 4
            match operand ops.[2], operand ops.[3] with
            | VImage image, VSampler sampler -> result (VSampled (image, Some sampler))
            | _ -> fail "invalid OpSampledImage operands"

        | OpImage ->
            exactly 3
            result (VImage (fst (sampledImage ops.[2])))

        | OpImageSampleImplicitLod ->
            need 4
            if stage <> Stage.Fragment then fail "implicit level of detail outside a fragment shader"
            if ops.Length > 4 && (ops.[4] <> 0u || ops.Length > 5) then
                fail (sprintf "unsupported image operands 0x%x" ops.[4])
            let ty = irOf ops.[0]
            requireTexel ty
            let texture, sampler = sampledImage ops.[2]
            let uv = coordinate true ops.[3]
            match sampler with
            | Some s -> resultScalar (value (fun v -> Instr.SampleTextureWithSampler (v, ty, texture, s, uv)))
            | Option.None -> resultScalar (value (fun v -> Instr.SampleTexture (v, ty, texture, uv)))

        | OpImageSampleExplicitLod ->
            need 4
            let ty = irOf ops.[0]
            requireTexel ty
            let texture, sampler = sampledImage ops.[2]
            let uv = coordinate true ops.[3]
            let lod =
                match lodOperand ops 4 with
                | Some id -> operandAs F32 1 id
                | Option.None -> fail "OpImageSampleExplicitLod without a level of detail"
            match sampler with
            | Some s -> resultScalar (value (fun v -> Instr.SampleTextureLodWithSampler (v, ty, texture, s, uv, lod)))
            | Option.None -> resultScalar (value (fun v -> Instr.SampleTextureLod (v, ty, texture, uv, lod)))

        | OpImageFetch ->
            need 4
            let ty = irOf ops.[0]
            requireTexel ty
            let texture = imageBinding ops.[2]
            let at = coordinate false ops.[3]
            let lod =
                match lodOperand ops 4 with
                | Some id -> operandAs I32 1 id
                | Option.None -> constant (Scalar I32) (CI32 0)
            resultScalar (value (fun v -> Instr.TexelFetch (v, ty, texture, at, lod)))

        | OpImageQuerySizeLod ->
            exactly 4
            let ty = irOf ops.[0]
            if ty <> Vec (I32, 2) && ty <> Vec (U32, 2) then fail "OpImageQuerySizeLod does not give two integers"
            let texture = imageBinding ops.[2]
            let lod = operandAs I32 1 ops.[3]
            resultScalar (value (fun v -> Instr.TextureSize (v, ty, texture, lod)))

        | OpImageRead ->
            exactly 4
            let ty = irOf ops.[0]
            requireTexel ty
            let image = imageBinding ops.[2]
            let at = coordinate false ops.[3]
            resultScalar (value (fun v -> Instr.LoadImage (v, ty, image, at)))

        | OpImageWrite ->
            exactly 3
            let image = imageBinding ops.[0]
            let at = coordinate false ops.[1]
            emit (Instr.StoreImage (image, at, operandAs F32 4 ops.[2]))

        | OpExtInst ->
            need 4
            if m.GlslExtId <> Some ops.[2] then
                fail (sprintf "unsupported OpExtInst set %%%u op %u" ops.[2] ops.[3])
            result (emitGlslExt ops.[0] ops.[3] (Array.sub ops 4 (ops.Length - 4)))

        | OpConvertFToS | OpConvertFToU | OpConvertSToF | OpConvertUToF ->
            exactly 3
            let ty = irOf ops.[0]
            let from, target, conversion =
                match ins.Op with
                | OpConvertFToS -> F32, I32, UnOp.FToI
                | OpConvertFToU -> F32, U32, UnOp.FToU
                | OpConvertSToF -> I32, F32, UnOp.IToF
                | _ -> U32, F32, UnOp.UToF
            let width = irTyWidth ty
            if (irTyScalar ty = F32) <> (target = F32) || irTyScalar ty = Bool then
                fail (sprintf "conversion %%%u has the wrong type" ops.[1])
            let converted = un (shaped target width) conversion (operandAs from width ops.[2])
            resultScalar (castKind converted (shaped target width) (irTyScalar ty))

        | OpUConvert | OpSConvert | OpFConvert ->
            // Every supported number has 32 bits, so there is nothing to convert.
            exactly 3
            let ty = irOf ops.[0]
            resultScalar (operandAs (irTyScalar ty) (irTyWidth ty) ops.[2])

        | OpBitcast ->
            exactly 3
            let ty = irOf ops.[0]
            let x, xTy = vector ops.[2]
            if irTyWidth ty <> irTyWidth xTy then fail (sprintf "OpBitcast %%%u changes the number of components" ops.[1])
            resultScalar (castKind x xTy (irTyScalar ty))

        | OpSNegate | OpFNegate | OpLogicalNot | OpNot ->
            exactly 3
            let ty = irOf ops.[0]
            let kind = irTyScalar ty
            let isInteger = (kind = I32 || kind = U32)
            let valid, unary =
                match ins.Op with
                | OpSNegate -> isInteger, UnOp.Neg
                | OpFNegate -> kind = F32, UnOp.Neg
                | OpLogicalNot -> kind = Bool, UnOp.Not
                | _ -> isInteger, UnOp.BitNot
            if not valid then fail (sprintf "%%%u has the wrong type" ops.[1])
            resultScalar (un ty unary (operandAs kind (irTyWidth ty) ops.[2]))

        | OpDot ->
            exactly 4
            let a, aTy = vector ops.[2]
            if irOf ops.[0] <> Scalar F32 || irTyScalar aTy <> F32 then fail "OpDot is not on float vectors"
            resultScalar (bin (Scalar F32) BinOp.Dot a (operandAs F32 (irTyWidth aTy) ops.[3]))

        | OpVectorTimesScalar ->
            exactly 4
            let ty = irOf ops.[0]
            match ty with
            | Vec (F32, _) -> ()
            | _ -> fail "OpVectorTimesScalar does not give a float vector"
            let v = operandAs F32 (irTyWidth ty) ops.[2]
            let s = operandAs F32 1 ops.[3]
            resultScalar (bin ty BinOp.Mul v s)

        | OpMatrixTimesScalar ->
            exactly 4
            let columns, ty = matrix ops.[2]
            let s = operandAs F32 1 ops.[3]
            result (VMat (columns |> Array.map (fun c -> bin ty BinOp.Mul c s), ty))

        | OpMatrixTimesVector ->
            exactly 4
            let columns, ty = matrix ops.[2]
            let v, vTy = vector ops.[3]
            result (VScalar (matrixTimesVector columns ty v vTy, ty))

        | OpVectorTimesMatrix ->
            exactly 4
            let columns, ty = matrix ops.[3]
            let v = operandAs F32 (irTyWidth ty) ops.[2]
            let rowTy = Vec (F32, columns.Length)
            result (VScalar (compose rowTy [ for c in columns -> bin (Scalar F32) BinOp.Dot v c ], rowTy))

        | OpMatrixTimesMatrix ->
            exactly 4
            let a, aTy = matrix ops.[2]
            let b, bTy = matrix ops.[3]
            result (VMat (b |> Array.map (fun column -> matrixTimesVector a aTy column bTy), aTy))

        | OpOuterProduct ->
            exactly 4
            let u, uTy = vector ops.[2]
            let v, vTy = vector ops.[3]
            match uTy, vTy with
            | Vec (F32, _), Vec (F32, _) -> ()
            | _ -> fail "OpOuterProduct is not on float vectors"
            let column i = bin uTy BinOp.Mul u (extract v vTy i)
            result (VMat (Array.init (irTyWidth vTy) column, uTy))

        | OpSelect ->
            exactly 5
            let cond, condTy = vector ops.[2]
            let a = typedOperand ops.[0] ops.[3]
            let b = typedOperand ops.[0] ops.[4]
            match a, b, condTy with
            | VScalar (x, ty), VScalar (y, _), _ -> result (VScalar (selectLanes cond condTy ty x y, ty))
            | _, _, Scalar Bool -> result (selectValue cond a b)
            | _ -> fail "invalid selection condition"

        | OpDPdxFine | OpDPdxCoarse | OpDPdyFine | OpDPdyCoarse ->
            // The IR's derivatives leave the choice between fine and coarse to the backend.
            fail (sprintf "explicit fine or coarse derivative (opcode %u) is not supported" ins.Op)

        | OpDPdx | OpDPdy ->
            exactly 3
            let ty = irOf ops.[0]
            if irTyScalar ty <> F32 then fail "derivative of a value that is not float"
            let x = operandAs F32 (irTyWidth ty) ops.[2]
            match ins.Op with
            | OpDPdx -> resultScalar (value (fun v -> Instr.Dfdx (v, ty, x)))
            | _ -> resultScalar (value (fun v -> Instr.Dfdy (v, ty, x)))

        | OpControlBarrier ->
            exactly 3
            match m.Consts.TryGetValue ops.[0] with
            | true, { Value = CWord scope } when scope = ScopeWorkgroup -> emit Instr.Barrier
            | _ -> fail "only workgroup control barriers are supported"

        | OpAtomicExchange | OpAtomicIAdd | OpAtomicSMin | OpAtomicUMin | OpAtomicSMax | OpAtomicUMax
        | OpAtomicAnd | OpAtomicOr | OpAtomicXor ->
            exactly 6
            result (emitAtomic ins.Op (irOf ops.[0]) (operand ops.[2]) ops.[5])

        | op ->
            // Every remaining supported instruction has two operands. The others are rejected.
            if ops.Length <> 4 then fail (sprintf "unsupported or malformed SPIR-V opcode %u" op)
            result (emitArithmetic op ops.[0] ops.[2] ops.[3])

    // --- Structured control flow ---

    let phiSlot (id: uint32) (tid: uint32) : LocalTarget =
        match frame.PhiSlots.TryGetValue id with
        | true, slot -> slot
        | _ ->
            let slot = newLocal tid
            frame.PhiSlots.Add(id, slot)
            slot

    /// Assign the phis of a block for one of its incoming edges.
    let emitPhiStores (from: uint32) (target: uint32) : unit =
        match frame.Fn.PhiEdges.TryGetValue(struct (from, target)) with
        | true, edges ->
            let at = frame.Fn.BlockIndex.[from]
            for edge in edges do
                budget.Work 1
                let tid, v = lookupAt at edge.Incoming
                if not (sameType m tid edge.PhiType) then fail (sprintf "OpPhi %%%u has an operand of the wrong type" edge.PhiId)
                // The operands are values, not slots, so phis can be exchanged.
                storeLocal (phiSlot edge.PhiId edge.PhiType) [] Option.None v
        | _ -> ()

    let enclosing (ctx: Context) : uint32 list = if ctx.Stop = 0u then ctx.Outer else ctx.Stop :: ctx.Outer
    let isReachable (label: uint32) = isReachableBlock frame.Fn frame.Fn.BlockIndex.[label]

    /// Continue at a label. The phi stores of the edge have already been emitted.
    let rec resolve (ctx: Context) (target: uint32) : Step =
        if target = ctx.Stop then Done Falls
        else
            match ctx.Loop with
            | Some l when target = l.LoopMerge ->
                l.MergeReached.Value <- true
                if l.InBody && l.Mode = Split then
                    let flag =
                        match l.ExitFlag.Value with
                        | Some flag -> flag
                        | Option.None ->
                            let flag = newFlag ()
                            l.ExitFlag.Value <- Some flag
                            flag
                    setFlag flag true
                emit Instr.Break
                Done Leaves
            | Some l when target = l.LoopContinue && l.InBody ->
                l.ContinueReached.Value <- true
                match l.Mode with
                | Direct ->
                    if l.LoopContinue <> l.LoopHeader then emitPhiStores l.LoopContinue l.LoopHeader
                    emit Instr.Continue
                    Done Leaves
                | Split ->
                    emit Instr.Break
                    Done Leaves
                | Inline -> Enter (target, continueContext l)
            | Some l when target = l.LoopHeader ->
                if l.InBody then fail "back edge from outside the continue construct"
                emit Instr.Continue
                Done Leaves
            | _ ->
                if List.contains target ctx.Outer then Done (Escapes target)
                else
                    match ctx.Switch with
                    | Some s when s.Targets.Contains target ->
                        // Falling through ends this case like a break, but also selects the other.
                        if s.Started.Contains target then fail "switch case falls through to an earlier one"
                        let flag =
                            match s.FallFlags.TryGetValue target with
                            | true, flag -> flag
                            | _ ->
                                let flag = newFlag ()
                                s.FallFlags.Add(target, flag)
                                flag
                        setFlag flag true
                        // Not resolved: the merge block may be the loop's continue target, and
                        // continuing there would skip the other case.
                        Done (if ctx.Stop = s.SwitchMerge then Falls else Escapes s.SwitchMerge)
                    | _ -> Enter (target, ctx)

    and continueContext (l: LoopContext) : Context =
        { Stop = 0u; Outer = []; Loop = Some { l with InBody = false }; Switch = Option.None }

    let branch (from: uint32) (target: uint32) (ctx: Context) : Step =
        emitPhiStores from target
        resolve ctx target

    /// Continue after a construct, given how its regions end.
    let afterConstruct (ctx: Context) (merge: uint32) (flow: Flow) : Step =
        match flow with
        | Falls -> if isReachable merge then resolve ctx merge else Done Leaves
        | Escapes label when label <> 0u && label = ctx.Stop -> Done Falls
        | other -> Done other

    /// Branching there leaves the IR block immediately, so the other branch need not be nested.
    let leavesLoop (ctx: Context) (target: uint32) : bool =
        match ctx.Loop with
        | Some l when target <> ctx.Stop ->
            target = l.LoopMerge
            || (target = l.LoopContinue && l.InBody && l.Mode <> Inline)
            || (target = l.LoopHeader && not l.InBody)
        | _ -> false

    let condition (id: uint32) : ValueId =
        match vector id with
        | v, Scalar Bool -> v
        | _ -> fail (sprintf "branch condition %%%u is not a boolean" id)

    let calls = HashSet<uint32>()
    calls.Add ep.EntryFn |> ignore

    /// Lower blocks until control leaves the region.
    let rec run (start: Step) : Flow =
        let mutable step = start
        let mutable flow = Leaves
        let mutable running = true
        while running do
            match step with
            | Enter (label, ctx) -> step <- lowerBlock label ctx
            | Done f ->
                flow <- f
                running <- false
        flow

    /// Lower a region into an IR block of its own.
    and region (start: unit -> Step) : Block * Flow =
        let mutable flow = Leaves
        let block = capture (fun () -> flow <- run (start ()))
        block, flow

    and lowerBlock (label: uint32) (ctx: Context) : Step =
        if not (frame.Visited.Add label) then
            fail (sprintf "unsupported control flow: block %%%u is reached from more than one construct" label)
        let index = frame.Fn.BlockIndex.[label]
        let block = frame.Fn.Blocks.[index]
        frame.At <- index
        if isLoopHeader block then lowerLoop block ctx
        else
            lowerCode block
            lowerTerminator block ctx

    and lowerCode (block: BasicBlock) : unit =
        let code = block.Code
        for i in 0 .. code.Length - 1 do
            let ins = code.[i]
            budget.Work(1 + ins.Ops.Length / 8)
            match ins.Op with
            | OpPhi -> define ins.Ops.[0] ins.Ops.[1] (loadLocal (phiSlot ins.Ops.[1] ins.Ops.[0]) [])
            | OpFunctionCall -> lowerCall ins.Ops
            | OpMemoryBarrier ->
                // The IR has no fence of its own, but its Barrier includes one.
                let next = if i + 1 < code.Length then code.[i + 1].Op else OpNop
                if next <> OpMemoryBarrier && next <> OpControlBarrier then
                    fail "OpMemoryBarrier is only supported directly before OpControlBarrier"
            | _ -> emitInstr ins

    and lowerTerminator (block: BasicBlock) (ctx: Context) : Step =
        let ops = block.Term.Ops
        let returned () =
            // An inlined return can only be the end of the code, not a jump out of a loop.
            if ctx.Loop.IsSome then fail "return from inside a loop of a called function is not supported"
            Done (Escapes 0u)
        match block.Term.Op with
        | OpBranch -> branch block.Label ops.[0] ctx
        | OpBranchConditional -> lowerConditional block ctx
        | OpSwitch -> lowerSwitch block ctx
        | OpReturn ->
            if shape frame.Fn.ResultType <> SVoid then fail "OpReturn from a function that has a result"
            if frame.IsEntry then
                emit Instr.Return
                Done Leaves
            else returned ()
        | OpReturnValue ->
            match frame.ReturnSlot with
            | Some slot ->
                storeLocal slot [] Option.None (typedOperand frame.Fn.ResultType ops.[0])
                returned ()
            | Option.None -> fail "OpReturnValue from a function that has no result"
        | OpKill | OpTerminateInvocation ->
            emit Instr.Discard
            Done Leaves
        | _ ->
            // Reaching OpUnreachable is undefined, so end the invocation.
            emit Instr.Return
            Done Leaves

    and lowerConditional (block: BasicBlock) (ctx: Context) : Step =
        let ops = block.Term.Ops
        let cond = condition ops.[0]
        let onTrue, onFalse = ops.[1], ops.[2]
        let arm target context = region (fun () -> branch block.Label target context)
        match block.Merge with
        | Some merge when merge.Op = OpSelectionMerge ->
            let mergeLabel = merge.Ops.[0]
            let inner = { ctx with Stop = mergeLabel; Outer = enclosing ctx }
            if onTrue = onFalse then
                // The edge must only be lowered once.
                afterConstruct ctx mergeLabel (nested (fun () -> run (branch block.Label onTrue inner)))
            else
                let thenBlock, thenFlow = arm onTrue inner
                let elseBlock, elseFlow = arm onFalse inner
                /// The rest of the region, from the merge block on, at the end of the arm that
                /// reaches it. The other arm has returned from the inlined function.
                let continued (arm: Block) : Block * Flow =
                    let rest, restFlow = region (fun () -> resolve ctx mergeLabel)
                    { Instrs = arm.Instrs @ rest.Instrs }, restFlow
                match thenFlow, elseFlow with
                | Escapes 0u, Falls ->
                    let guarded, restFlow = continued elseBlock
                    emit (Instr.If (cond, thenBlock, guarded))
                    Done (combine thenFlow restFlow)
                | Falls, Escapes 0u ->
                    let guarded, restFlow = continued thenBlock
                    emit (Instr.If (cond, guarded, elseBlock))
                    Done (combine restFlow elseFlow)
                | _ ->
                    emit (Instr.If (cond, thenBlock, elseBlock))
                    afterConstruct ctx mergeLabel (combine thenFlow elseFlow)
        | _ when onTrue = onFalse -> branch block.Label onTrue ctx
        | _ when leavesLoop ctx onFalse ->
            emit (Instr.If (cond, emptyBlock, fst (arm onFalse ctx)))
            branch block.Label onTrue ctx
        | _ ->
            let thenBlock, thenFlow = arm onTrue ctx
            if thenFlow = Leaves then
                emit (Instr.If (cond, thenBlock, emptyBlock))
                branch block.Label onFalse ctx
            else
                let elseBlock, elseFlow = arm onFalse ctx
                emit (Instr.If (cond, thenBlock, elseBlock))
                Done (combine thenFlow elseFlow)

    /// Lower a switch to a sequence of conditionals, one for each distinct target, so that the
    /// number of cases does not affect nesting. The default comes last.
    and lowerSwitch (block: BasicBlock) (ctx: Context) : Step =
        let ops = block.Term.Ops
        let merge = block.Merge.Value.Ops.[0]
        let selector, selectorTy = vector ops.[0]
        let literal (w: uint32) =
            match selectorTy with
            | Scalar I32 -> constant selectorTy (CI32 (int32 w))
            | Scalar U32 -> constant selectorTy (CU32 w)
            | _ -> fail "switch selector is not an integer"
        let defaultTarget = ops.[1]
        let either a b =
            match a with
            | Some x -> Some (bin (Scalar Bool) BinOp.Or x b)
            | Option.None -> Some b
        let targets = List<uint32>()
        let conditions = Dictionary<uint32, ValueId>()
        let literals = HashSet<uint32>()
        let mutable anyCase : ValueId option = Option.None
        for i in 2 .. 2 .. ops.Length - 2 do
            let target = ops.[i + 1]
            if not (literals.Add ops.[i]) then fail (sprintf "switch has two cases for %u" ops.[i])
            if target <> defaultTarget then
                let hit = bin (Scalar Bool) BinOp.Eq selector (literal ops.[i])
                anyCase <- either anyCase hit
                match conditions.TryGetValue target with
                | true, c -> conditions.[target] <- bin (Scalar Bool) BinOp.Or c hit
                | _ ->
                    conditions.Add(target, hit)
                    targets.Add target
        targets.Add defaultTarget
        let noCase =
            match anyCase with
            | Some any -> un (Scalar Bool) UnOp.Not any
            | Option.None -> constant (Scalar Bool) (CBool true)
        conditions.Add(defaultTarget, noCase)
        // Only the target reads these, so they are harmless if another is taken. They come
        // first so that falling through can replace them.
        for target in targets do emitPhiStores block.Label target

        let switchTargets = HashSet<uint32>()
        for t in targets do
            if t <> merge then switchTargets.Add t |> ignore
        let cases =
            { SwitchMerge = merge
              Targets = switchTargets
              Started = HashSet(); FallFlags = Dictionary() }
        let inner = { ctx with Stop = merge; Outer = enclosing ctx; Switch = Some cases }
        let mutable flow = Leaves
        for target in targets do
            if target = merge then flow <- combine flow Falls
            else
                cases.Started.Add target |> ignore
                let fallFlag =
                    match cases.FallFlags.TryGetValue target with
                    | true, flag -> Some flag
                    | _ -> Option.None
                let cond =
                    match fallFlag with
                    | Some flag -> bin (Scalar Bool) BinOp.Or conditions.[target] (loadSlot (Scalar Bool) flag)
                    | Option.None -> conditions.[target]
                let body, caseFlow =
                    region (fun () ->
                        fallFlag |> Option.iter (fun flag -> setFlag flag false)
                        // Without the switch, or this would count as falling through to itself.
                        match resolve { inner with Switch = Option.None } target with
                        | Enter (label, entered) when label = target && entered.Stop = merge -> Enter (label, inner)
                        | other -> other)
                emit (Instr.If (cond, body, emptyBlock))
                flow <- combine flow caseFlow
        afterConstruct ctx merge flow

    and lowerLoop (header: BasicBlock) (ctx: Context) : Step =
        let fn = frame.Fn
        let merge, cont = header.Merge.Value.Ops.[0], header.Merge.Value.Ops.[1]
        let mode =
            if cont = header.Label then Direct
            else
                let index = fn.BlockIndex.[cont]
                let block = fn.Blocks.[index]
                if block.Code.Length = 0 && block.Merge.IsNone
                   && block.Term.Op = OpBranch && block.Term.Ops.[0] = header.Label then Direct
                else
                    let entries =
                        fn.Preds.[index] |> Seq.filter (fun p -> isReachableBlock fn p && not (dominates fn index p)) |> Seq.length
                    if entries <= 1 then Inline else Split
        let l =
            { LoopHeader = header.Label; LoopMerge = merge; LoopContinue = cont; Mode = mode; InBody = true
              MergeReached = ref false; ContinueReached = ref false; ExitFlag = ref Option.None }
        let finish (start: Step) =
            if run start <> Leaves then fail "unsupported exit from a loop"
        let body =
            capture (fun () ->
                lowerCode header
                finish (lowerTerminator header { Stop = 0u; Outer = []; Loop = Some l; Switch = Option.None }))
        if mode = Split then
            let whole =
                capture (fun () ->
                    emit (Instr.Loop body)
                    match l.ExitFlag.Value with
                    | Some flag ->
                        let exits = loadSlot (Scalar Bool) flag
                        let leave =
                            capture (fun () ->
                                setFlag flag false
                                emit Instr.Break)
                        emit (Instr.If (exits, leave, emptyBlock))
                    | Option.None -> ()
                    if l.ContinueReached.Value then finish (Enter (cont, continueContext l)))
            emit (Instr.Loop whole)
        else emit (Instr.Loop body)
        if l.MergeReached.Value then resolve ctx merge else Done Leaves

    and lowerCall (ops: uint32[]) : unit =
        if ops.Length < 3 then fail "malformed OpFunctionCall"
        let fnId = ops.[2]
        let callee = functionOf fnId
        if not (sameType m callee.ResultType ops.[0]) then fail (sprintf "call %%%u has the wrong result type" ops.[1])
        if ops.Length - 3 <> callee.ParamIds.Length then fail (sprintf "call %%%u has the wrong number of arguments" ops.[1])
        if not (calls.Add fnId) then fail (sprintf "recursive call of %%%u" fnId)
        if calls.Count > MaxCallDepth + 1 then fail (sprintf "calls are nested more than %d deep" MaxCallDepth)
        // Pointers are passed as they are, so the callee accesses the caller's variables.
        let args = Array.init callee.ParamIds.Length (fun i -> typedOperand callee.ParamTypes.[i] ops.[i + 3])
        let isVoid = (shape callee.ResultType = SVoid)
        let caller = frame
        let slot = if isVoid then Option.None else Some (newLocal callee.ResultType)
        frame <- newFrame false callee slot
        args |> Array.iteri (fun i arg -> define callee.ParamTypes.[i] callee.ParamIds.[i] arg)
        let start = Enter (callee.Blocks.[0].Label, { Stop = 0u; Outer = []; Loop = Option.None; Switch = Option.None })
        nested (fun () -> run start) |> ignore
        frame <- caller
        calls.Remove fnId |> ignore
        match slot with
        | Some s -> define ops.[0] ops.[1] (loadLocal s [])
        | Option.None -> ()

    // --- Kernel ---

    let body = List<Instr>()
    out <- body
    // Initialized outputs are written even if nothing else accesses them.
    for id in interfaceIds do
        match m.Globals.TryGetValue id with
        | true, g when g.Storage = SCOutput ->
            match g.Init with
            | Some c ->
                let pointer = if (ioMembers g).IsSome then PIoBlock id else PIo (ioSlot id NoMember, [])
                storePointer pointer g.Pointee (constValue c)
            | Option.None -> ()
        | true, g when g.Storage = SCInput && g.Init.IsSome -> fail (sprintf "stage input %%%u has an initializer" id)
        | _ -> ()
    run (Enter (entryFn.Blocks.[0].Label, { Stop = 0u; Outer = []; Loop = Option.None; Switch = Option.None })) |> ignore

    prologue.AddRange body
    let repaired, finalId = repairScopes budget nextId { Instrs = List.ofSeq prologue }
    let k : Kernel = {
        Name = ep.EntryName
        Stage = stage
        Inputs = List.ofSeq inputDecls |> List.sortBy (fun d -> d.Index)
        Outputs = List.ofSeq outputDecls |> List.sortBy (fun d -> d.Index)
        Uniforms = List.ofSeq uniformDecls |> List.sortBy (fun u -> u.Set, u.Binding)
        Buffers = List.ofSeq bufferDecls |> List.sortBy (fun b -> b.Binding)
        Textures = List.ofSeq textureDecls |> List.sortBy (fun t -> t.Binding)
        Body = repaired
        NextId = finalId
        SharedBytes = sharedBytes
    }
    match Validate.kernel k with
    | Ok () -> k
    | Error e -> fail (sprintf "decoded IR validation failed for '%s': %s" ep.EntryName e)

// --- Public API -------------------------------------------------------------

let private decodeWith (words: uint32[]) (f: Budget -> ParsedModule -> 'T) : Result<'T, string> =
    try
        let budget = Budget()
        let m = parseModule budget words
        if m.EntryPoints.Count = 0 then fail "SPIR-V module contains no OpEntryPoint"
        Ok (f budget m)
    with
    | DecodeError msg -> Error (sprintf "SpirVReader: %s" msg)
    | ex -> Error (sprintf "SpirVReader: %s" ex.Message)

let private decodeOnly (what: string) (matches: EntryPointInfo -> bool) (words: uint32[]) : Result<Kernel, string> =
    decodeWith words (fun budget m ->
        match m.EntryPoints |> Seq.filter matches |> List.ofSeq with
        | [ ep ] -> decodeEntryPoint budget m ep
        | [] -> fail (sprintf "%s not found" what)
        | several -> fail (sprintf "%s is ambiguous (%d entry points)" what several.Length))

/// Decode all entry points in a SPIR-V 1.0–1.5 binary word stream into Gpu.Ir.Kernels.
let decodeModule (words: uint32[]) : Result<Kernel list, string> =
    decodeWith words (fun budget m -> [ for ep in m.EntryPoints -> decodeEntryPoint budget m ep ])

/// Decode a named entry point from a SPIR-V 1.0–1.5 binary word stream. The name must be
/// unique; use decodeStageEntry if several stages share it.
let decodeEntry (entryName: string) (words: uint32[]) : Result<Kernel, string> =
    decodeOnly (sprintf "entry point '%s'" entryName) (fun ep -> ep.EntryName = entryName) words

/// Decode the entry point with a given stage and name. The local size of a compute stage is
/// not compared: the kernel has the module's.
let decodeStageEntry (stage: Stage) (entryName: string) (words: uint32[]) : Result<Kernel, string> =
    let model, stageName =
        match stage with
        | Stage.Vertex -> ExecVertex, "vertex"
        | Stage.Fragment -> ExecFragment, "fragment"
        | Stage.Compute _ -> ExecGLCompute, "compute"
    decodeOnly
        (sprintf "%s entry point '%s'" stageName entryName)
        (fun ep -> ep.ExecModel = model && ep.EntryName = entryName)
        words

/// Decode the first entry point in a SPIR-V 1.0–1.5 binary word stream into a Gpu.Ir.Kernel.
let decode (words: uint32[]) : Result<Kernel, string> =
    decodeWith words (fun budget m -> decodeEntryPoint budget m m.EntryPoints.[0])

/// Decode a little-endian SPIR-V byte array into a Gpu.Ir.Kernel.
let decodeBytes (bytes: byte[]) : Result<Kernel, string> =
    if bytes.Length % 4 <> 0 then
        Error (sprintf "SpirVReader: byte length %d is not a multiple of 4" bytes.Length)
    elif bytes.Length / 4 > MaxWords then
        Error (sprintf "SpirVReader: SPIR-V binary too long (%d words, limit %d)" (bytes.Length / 4) MaxWords)
    else
        let words = Array.init (bytes.Length / 4) (fun i -> Gpu.RbtCompat.readU32LE bytes (i * 4))
        decode words
