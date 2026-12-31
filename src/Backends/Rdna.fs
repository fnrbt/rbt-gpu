module Gpu.Rdna

open System
open System.Collections.Generic
#if !RBT
open System.Runtime.InteropServices
#endif
open System.Text
open Gpu.Ir
open Gpu.RbtCompat

/// LLVM processors, not PCI IDs. Select the actual processor reported by the driver.
type Processor =
    | Gfx802 | Gfx803 | Gfx900 | Gfx902 | Gfx906 | Gfx90c
    | Gfx1010 | Gfx1011 | Gfx1012 | Gfx1013
    | Gfx1030 | Gfx1031 | Gfx1032 | Gfx1033 | Gfx1034 | Gfx1035 | Gfx1036
    | Gfx1100 | Gfx1101 | Gfx1102 | Gfx1103

let targetName (processor: Processor) =
    match processor with
    | Gfx802 -> "gfx802" | Gfx803 -> "gfx803" | Gfx900 -> "gfx900" | Gfx902 -> "gfx902" | Gfx906 -> "gfx906" | Gfx90c -> "gfx90c"
    | Gfx1010 -> "gfx1010" | Gfx1011 -> "gfx1011" | Gfx1012 -> "gfx1012" | Gfx1013 -> "gfx1013"
    | Gfx1030 -> "gfx1030" | Gfx1031 -> "gfx1031" | Gfx1032 -> "gfx1032" | Gfx1033 -> "gfx1033" | Gfx1034 -> "gfx1034" | Gfx1035 -> "gfx1035" | Gfx1036 -> "gfx1036"
    | Gfx1100 -> "gfx1100" | Gfx1101 -> "gfx1101" | Gfx1102 -> "gfx1102" | Gfx1103 -> "gfx1103"

let waveSize = function
    | Gfx802 | Gfx803 | Gfx900 | Gfx902 | Gfx906 | Gfx90c -> 64
    | _ -> 32

type Argument = Storage of binding:int | Uniform of set:int * binding:int

/// Standalone .text, entry at byte zero (256-byte GPU alignment). Resource words
/// and properties are from the AMDHSA kernel descriptor, not a GCN register ABI.
/// Supply group counts after the pointer arguments; launch complete workgroups.
type Program = {
    Target: Processor
    Code: byte[]
    LocalSize: int * int * int
    Arguments: Argument[]
    KernargSize: int
    GroupSegmentBytes: int
    ComputePgmRsrc1: uint32
    ComputePgmRsrc2: uint32
    ComputePgmRsrc3: uint32
    KernelCodeProperties: uint16
} with
    /// Index in COMPUTE_USER_DATA, not the total number of user SGPRs in RSRC2.
    member p.KernargSgpr = if p.KernelCodeProperties &&& 1us <> 0us then 4 else 0
    /// The HSA loader normally patches LDS_SIZE in units of 128 dwords.
    member p.DispatchRsrc2 =
        (p.ComputePgmRsrc2 &&& ~~~(0x1ffu <<< 15)) ||| (uint32 ((p.GroupSegmentBytes + 511) / 512) <<< 15)
    /// COMPUTE_SHADER_EN | FORCE_START_AT_000 | COMPUTE_W32_EN (RDNA).
    member p.DispatchInitiator = if waveSize p.Target = 32 then 0x8041u else 0x41u

let packKernargs (program: Program) (gx, gy, gz) (gpuVa: Argument -> uint64) =
    if min gx (min gy gz) <= 0 then invalidArg "groups" "expected positive workgroup counts"
    let data = Array.zeroCreate<byte> program.KernargSize
    let put (offset: int) value = writeU32LE data offset value
    program.Arguments |> Array.iteri (fun i argument ->
        let address = gpuVa argument
        put (i*8) (uint32 address)
        put (i*8+4) (uint32 (address >>> 32)))
    let offset = program.Arguments.Length * 8
    put offset (uint32 gx)
    put (offset+4) (uint32 gy)
    put (offset+8) (uint32 gz)
    data

exception private CompilerError of string
let private reject message = raise (CompilerError message)

// Use the C ABI, with a fresh context and target machine per compilation.
module private LLVM =
    let triple = "amdgcn-amd-amdhsa"
#if RBT
    let emit (_cpu: Processor) (_unpack: nativeint -> Program) (_source: string) : Program =
        reject "RDNA LLVM native codegen requires host libLLVM.so; use emitLlvmIr or AmdBackend GCN3 on RBT-OS"
#else
    [<Literal>]
    let Lib = "libLLVM.so.21.1"
    [<DllImport(Lib)>] extern void LLVMInitializeAMDGPUTargetInfo()
    [<DllImport(Lib)>] extern void LLVMInitializeAMDGPUTarget()
    [<DllImport(Lib)>] extern void LLVMInitializeAMDGPUTargetMC()
    [<DllImport(Lib)>] extern void LLVMInitializeAMDGPUAsmPrinter()
    [<DllImport(Lib)>] extern nativeint LLVMContextCreate()
    [<DllImport(Lib)>] extern void LLVMContextDispose(nativeint context)
    [<DllImport(Lib)>] extern nativeint LLVMCreateMemoryBufferWithMemoryRangeCopy(string data, unativeint size, string name)
    [<DllImport(Lib)>] extern int LLVMParseIRInContext(nativeint context, nativeint buffer, nativeint& program, nativeint& msg)
    [<DllImport(Lib)>] extern int LLVMVerifyModule(nativeint program, int action, nativeint& msg)
    [<DllImport(Lib)>] extern void LLVMDisposeModule(nativeint program)
    [<DllImport(Lib)>] extern void LLVMDisposeMessage(nativeint msg)
    [<DllImport(Lib)>] extern int LLVMGetTargetFromTriple(string triple, nativeint& target, nativeint& msg)
    [<DllImport(Lib)>] extern nativeint LLVMCreateTargetMachine(nativeint target, string triple, string cpu, string features, int opt, int reloc, int model)
    [<DllImport(Lib)>] extern void LLVMDisposeTargetMachine(nativeint machine)
    [<DllImport(Lib)>] extern nativeint LLVMCreateTargetDataLayout(nativeint machine)
    [<DllImport(Lib)>] extern void LLVMSetModuleDataLayout(nativeint program, nativeint layout)
    [<DllImport(Lib)>] extern void LLVMDisposeTargetData(nativeint layout)
    [<DllImport(Lib)>] extern nativeint LLVMCreatePassBuilderOptions()
    [<DllImport(Lib)>] extern void LLVMDisposePassBuilderOptions(nativeint options)
    [<DllImport(Lib)>] extern nativeint LLVMRunPasses(nativeint program, string passes, nativeint machine, nativeint options)
    [<DllImport(Lib)>] extern nativeint LLVMGetErrorMessage(nativeint error)
    [<DllImport(Lib)>] extern void LLVMDisposeErrorMessage(nativeint msg)
    [<DllImport(Lib)>] extern int LLVMTargetMachineEmitToMemoryBuffer(nativeint machine, nativeint program, int fileType, nativeint& msg, nativeint& output)
    [<DllImport(Lib)>] extern nativeint LLVMGetBufferStart(nativeint buffer)
    [<DllImport(Lib)>] extern void LLVMDisposeMemoryBuffer(nativeint buffer)

    let private llvmCandidates = [| "libLLVM.so.21.1"; "libLLVM.so.20.1"; "libLLVM.so.19.1"; "libLLVM.so.18.1"; "libLLVM.so" |]
    let private installResolver = lazy (
        try
            NativeLibrary.SetDllImportResolver(typeof<Processor>.Assembly, fun name asm path ->
                if name <> Lib then 0n
                else
                    let mutable handle = 0n
                    for cand in llvmCandidates do
                        if handle = 0n then
                            NativeLibrary.TryLoad(cand, asm, path, &handle) |> ignore
                    handle)
        with :? InvalidOperationException -> ())
    let init = lazy (
        installResolver.Force()
        LLVMInitializeAMDGPUTargetInfo()
        LLVMInitializeAMDGPUTarget()
        LLVMInitializeAMDGPUTargetMC()
        LLVMInitializeAMDGPUAsmPrinter())

    let emit cpu unpack (source: string) =
        init.Force()
        let mutable msg = 0n
        let check status =
            if status <> 0 then
                let text = Marshal.PtrToStringUTF8 msg
                LLVMDisposeMessage msg
                reject text
            if msg <> 0n then LLVMDisposeMessage msg; msg <- 0n
        let mutable target = 0n
        LLVMGetTargetFromTriple(triple, &target, &msg) |> check
        let features = if waveSize cpu = 32 then "+wavefrontsize32,-wavefrontsize64" else "+wavefrontsize64"
        let machine = LLVMCreateTargetMachine(target, triple, targetName cpu, features, 2, 0, 0)
        if machine = 0n then reject "cannot create AMDGPU target machine"
        let context = LLVMContextCreate()
        let mutable program = 0n
        let mutable output = 0n
        let options = LLVMCreatePassBuilderOptions()
        try
            // All generated IR is ASCII; the parser consumes the input buffer.
            let input = LLVMCreateMemoryBufferWithMemoryRangeCopy(source, unativeint source.Length, "rdna")
            LLVMParseIRInContext(context, input, &program, &msg) |> check
            let layout = LLVMCreateTargetDataLayout machine
            LLVMSetModuleDataLayout(program, layout)
            LLVMDisposeTargetData layout
            LLVMVerifyModule(program, 2, &msg) |> check
            let error = LLVMRunPasses(program, "function(mem2reg,instcombine<no-verify-fixpoint>,simplifycfg)", machine, options)
            if error <> 0n then
                let ptr = LLVMGetErrorMessage error
                let text = Marshal.PtrToStringUTF8 ptr
                LLVMDisposeErrorMessage ptr
                reject text
            LLVMTargetMachineEmitToMemoryBuffer(machine, program, 1, &msg, &output) |> check
            unpack (LLVMGetBufferStart output)
        finally
            if output <> 0n then LLVMDisposeMemoryBuffer output
            if program <> 0n then LLVMDisposeModule program
            LLVMDisposePassBuilderOptions options
            LLVMContextDispose context
            LLVMDisposeTargetMachine machine
#endif

#if !RBT
// Only consume our single-kernel LLVM ELF64 object. The .rodata -> .text
// entry relocation is replaced by the explicit entry-at-zero contract above.
let private unpack target size (args: Argument[]) (elf: nativeint) =
    let u16 offset = uint16 (Marshal.ReadInt16(elf, offset))
    let u32 offset = uint32 (Marshal.ReadInt32(elf, offset))
    let index offset = int (Marshal.ReadInt64(elf, offset))
    let section i = index 40 + i * int (u16 58)
    let names = index (section (int (u16 62)) + 24)
    let mutable code = Array.empty
    let mutable kd = 0
    for i in 1 .. int (u16 60) - 1 do
        let header = section i
        let start = names + int (u32 header)
        let name = Marshal.PtrToStringUTF8(elf + nativeint start)
        let offset, length = index (header+24), index (header+32)
        match name with
        | ".text" ->
            code <- Array.zeroCreate<byte> length
            Marshal.Copy(elf + nativeint offset, code, 0, length)
        | ".rodata" when length = 64 -> kd <- offset
        | ".rela.text" | ".rel.text" when length <> 0 -> reject "kernel requires linking (code relocations)"
        | _ -> ()
    if kd = 0 || code.Length = 0 then reject "missing AMDHSA code or kernel descriptor"
    if u32 (kd+4) <> 0u then reject "kernel requires private scratch memory"
    let props = u16 (kd+56)
    // Kernarg pointer, optionally preceded by four private-segment SGPRs.
    // Require the exact wave mode; no scratch allocation or other AQL state.
    let expected = if waveSize target = 32 then 0x408us else 0x8us
    if (props &&& 0xfffeus) <> expected || u16 (kd+58) <> 0us then
        reject "unsupported AMDHSA user register layout"
    let kernargSize = int (u32 (kd+8))
    if kernargSize < args.Length * 8 + 12 then reject "invalid AMDHSA kernarg size"
    { Target = target; Code = code; LocalSize = size; Arguments = args
      KernargSize = kernargSize; GroupSegmentBytes = int (u32 kd)
      ComputePgmRsrc1 = u32 (kd+48); ComputePgmRsrc2 = u32 (kd+52)
      ComputePgmRsrc3 = u32 (kd+44); KernelCodeProperties = props }
#endif

let private shape = function
    | Scalar s -> s, 1
    | Vec(s, n) when n >= 2 && n <= 4 -> s, n
    | other -> reject (sprintf "unsupported type %s" (Print.ty other))

let private scalar = function F32 -> "float" | Bool -> "i1" | I32 | U32 -> "i32"

let private lower (k: Kernel) (sx, sy, sz) (args: Argument[]) =
    let declarations = HashSet<string>()
    let locals = StringBuilder()
    let body = StringBuilder()
    let line (text: string) = body.Append(text).Append('\n') |> ignore
    let mutable next = 0
    let fresh () =
        next <- next + 1
        ("t" + (string (next)))
    let emit instruction =
        let name = "%" + fresh()
        line ((string (name)) + " = " + (string (instruction)))
        name
    let intrinsic name ty parameters operands =
        declarations.Add(("declare " + (string (ty)) + " @llvm." + (string (name)) + "(" + (string (parameters)) + ")")) |> ignore
        emit ("call " + (string (ty)) + " @llvm." + (string (name)) + "(" + (string (operands)) + ")")
    let math name x = intrinsic (name + ".f32") "float" "float" ("float " + (string (x)))
    let barrier () =
        declarations.Add("declare void @llvm.amdgcn.s.barrier()") |> ignore
        line "fence syncscope(\"workgroup\") release"
        line "call void @llvm.amdgcn.s.barrier()"
        line "fence syncscope(\"workgroup\") acquire"
    let values = Dictionary<ValueId, ScalarTy * string[]>()
    let slots = Dictionary<ValueId, ScalarTy * string[]>()
    let require ok = if not ok then reject "incompatible RDNA operand types or vector widths"
    let get id =
        match values.TryGetValue id with
        | true, v -> v
        | _ -> reject ("expected SSA value " + (string (id)))
    let local id =
        match slots.TryGetValue id with
        | true, slot -> slot
        | _ -> reject ("unreachable local declaration " + (string (id)))
    let one id =
        let t, xs = get id
        require (xs.Length = 1)
        t, xs[0]
    let condition id =
        let t, x = one id
        require (t = Bool)
        x
    let offset id =
        let t, x = one id
        require (t = I32 || t = U32)
        x
    let define id ty (xs: string[]) =
        let t, n = shape ty
        require (n = xs.Length)
        values.Add(id, (t, xs))
    let constant t = function
        | CF32 x when t = F32 -> ("bitcast (i32 " + (string (singleToInt32Bits x)) + " to float)")
        | CI32 x when t = I32 -> string x
        | CU32 x when t = U32 -> string x
        | CBool x when t = Bool -> if x then "true" else "false"
        | _ -> reject "constant type mismatch"
    let binary t op a b =
        let ty = scalar t
        let fp = t = F32
        let signed = if t = I32 then "s" else "u"
        let bin name = emit ((string (name)) + " " + (string (ty)) + " " + (string (a)) + ", " + (string (b)))
        let numeric i f =
            require (t <> Bool)
            bin (if fp then f else i)
        let compare predicate =
            if fp then
                let p = if predicate = "ne" then "une" else "o" + predicate
                bin ("fcmp " + p)
            elif predicate = "eq" || predicate = "ne" then bin ("icmp " + predicate)
            else bin ("icmp " + signed + predicate)
        match op with
        | BinOp.Eq -> compare "eq" | BinOp.Ne -> compare "ne"
        | BinOp.Lt -> compare "lt" | BinOp.Le -> compare "le"
        | BinOp.Gt -> compare "gt" | BinOp.Ge -> compare "ge"
        | BinOp.Add -> numeric "add" "fadd"
        | BinOp.Sub -> numeric "sub" "fsub"
        | BinOp.Mul -> numeric "mul" "fmul"
        | BinOp.Div when fp -> bin "fdiv"
        | BinOp.Div | BinOp.Rem when t = I32 || t = U32 ->
            let name = signed + (if op = BinOp.Div then "div" else "rem")
            if t = I32 then
                // LLVM treats INT_MIN / -1 and division by zero as immediate UB,
                // so sanitize the denominator BEFORE sdiv/srem, then select the wrapped result.
                let minusOne = emit ("icmp eq i32 " + b + ", -1")
                let isZero = emit ("icmp eq i32 " + b + ", 0")
                let badDen = emit ("or i1 " + minusOne + ", " + isZero)
                let safeB = emit ("select i1 " + badDen + ", i32 1, i32 " + b)
                let result = emit (name + " i32 " + a + ", " + safeB)
                let wrapped = if op = BinOp.Div then emit ("sub i32 0, " + a) else "0"
                emit ("select i1 " + minusOne + ", i32 " + wrapped + ", i32 " + result)
            else
                let isZero = emit ("icmp eq i32 " + b + ", 0")
                let safeB = emit ("select i1 " + isZero + ", i32 1, i32 " + b)
                emit (name + " i32 " + a + ", " + safeB)
        | BinOp.Min | BinOp.Max when t <> Bool ->
            let pred = compare (if op = BinOp.Min then "lt" else "gt")
            emit ("select i1 " + (string (pred)) + ", " + (string (ty)) + " " + (string (a)) + ", " + (string (ty)) + " " + (string (b)))
        | BinOp.And when not fp -> bin "and"
        | BinOp.Or when not fp -> bin "or"
        | BinOp.Xor when not fp -> bin "xor"
        | BinOp.Shl | BinOp.AShr | BinOp.LShr when t = I32 || t = U32 ->
            let shift = emit ("and i32 " + (string (b)) + ", 31")
            emit ((string (Print.binOp op)) + " i32 " + (string (a)) + ", " + (string (shift)))
        | _ -> reject ("unsupported RDNA binary operation " + Print.binOp op + " on " + Print.scalarTy t)
    let unary src dst op x =
        let cast fromTy toTy name =
            require (src = fromTy && dst = toTy)
            emit ((string (name)) + " " + (string (scalar src)) + " " + (string (x)) + " to " + (string (scalar dst)))
        match op with
        | UnOp.FToI -> cast F32 I32 "fptosi"
        | UnOp.FToU -> cast F32 U32 "fptoui"
        | UnOp.IToF -> cast I32 F32 "sitofp"
        | UnOp.UToF -> cast U32 F32 "uitofp"
        | UnOp.BitcastFToI -> cast F32 I32 "bitcast"
        | UnOp.BitcastFToU -> cast F32 U32 "bitcast"
        | UnOp.BitcastIToF -> cast I32 F32 "bitcast"
        | UnOp.BitcastUToF -> cast U32 F32 "bitcast"
        | _ ->
            require (src = dst)
            match op, src with
            | UnOp.Neg, F32 -> emit ("fneg float " + (string (x)))
            | UnOp.Neg, (I32 | U32) -> emit ("sub i32 0, " + (string (x)))
            | UnOp.Not, Bool -> emit ("xor i1 " + (string (x)) + ", true")
            | UnOp.BitNot, (I32 | U32) -> emit ("xor i32 " + (string (x)) + ", -1")
            | UnOp.Abs, I32 -> intrinsic "abs.i32" "i32" "i32, i1" ("i32 " + (string (x)) + ", i1 false")
            | UnOp.Abs, U32 -> x
            | UnOp.Abs, F32 -> math "fabs" x
            | (UnOp.Sqrt | UnOp.Floor | UnOp.Ceil | UnOp.Trunc | UnOp.Exp2 | UnOp.Log2), F32 -> math (Print.unOp op) x
            // LLVM scales radians to the turns v_sin and v_cos take, and adds the
            // v_fract that GPUs before GFX9 need to stay within the input range.
            | (UnOp.Sin | UnOp.Cos), F32 -> math (Print.unOp op) x
            | UnOp.Round, F32 -> math "roundeven" x
            | UnOp.Rcp, F32 -> emit ("fdiv float 1.0, " + (string (x)))
            | UnOp.Rsqrt, F32 ->
                let root = math "sqrt" x
                emit ("fdiv float 1.0, " + (string (root)))
            | UnOp.Fract, F32 ->
                let floor = math "floor" x
                emit ("fsub float " + (string (x)) + ", " + (string (floor)))
            | _ -> reject ("unsupported RDNA unary operation " + Print.unOp op + " on " + Print.scalarTy src)
    let builtin b =
        let item axis = intrinsic ("amdgcn.workitem.id." + axis) "i32" "" ""
        let group axis = intrinsic ("amdgcn.workgroup.id." + axis) "i32" "" ""
        let globalId axis size =
            let baseId = emit ("mul i32 " + (string (group axis)) + ", " + (string (size)))
            emit ("add i32 " + (string (baseId)) + ", " + (string (item axis)))
        match b with
        | Builtin.WorkitemIdX -> item "x" | Builtin.WorkitemIdY -> item "y" | Builtin.WorkitemIdZ -> item "z"
        | Builtin.WorkgroupIdX -> group "x" | Builtin.WorkgroupIdY -> group "y" | Builtin.WorkgroupIdZ -> group "z"
        | Builtin.GlobalInvocationIdX -> globalId "x" sx
        | Builtin.GlobalInvocationIdY -> globalId "y" sy
        | Builtin.GlobalInvocationIdZ -> globalId "z" sz
        | Builtin.NumWorkgroupsX -> "%nx" | Builtin.NumWorkgroupsY -> "%ny" | Builtin.NumWorkgroupsZ -> "%nz"
        | Builtin.SubgroupSize -> "32"
        | Builtin.SubgroupLocalInvocationId ->
            intrinsic "amdgcn.mbcnt.lo" "i32" "i32, i32" "i32 -1, i32 0"
        | Builtin.SubgroupId ->
            let yz = emit ("mul i32 " + item "z" + ", " + string sy)
            let row = emit ("add i32 " + yz + ", " + item "y")
            let st = emit ("mul i32 " + row + ", " + string sx)
            let flat = emit ("add i32 " + st + ", " + item "x")
            emit ("lshr i32 " + flat + ", 5")
        | _ -> reject ("unsupported compute builtin " + Print.builtin b)
    let addresses = args |> Array.mapi (fun i arg -> arg, "%arg" + string i) |> dict
    let pointer arg off lane =
        let index = if lane = 0 then off else emit ("add i32 " + (string (off)) + ", " + (string (4*lane)))
        match arg with
        | Some binding ->
            let wide = emit ("zext i32 " + (string (index)) + " to i64")
            let p = emit ("getelementptr i8, ptr addrspace(1) " + (string (addresses[binding])) + ", i64 " + (string (wide)))
            ("ptr addrspace(1) " + (string (p)))
        | None ->
            if k.SharedBytes = 0 then reject "shared memory instruction without shared storage"
            let p = emit ("getelementptr i8, ptr addrspace(3) @lds, i32 " + (string (index)))
            ("ptr addrspace(3) " + (string (p)))
    let load id ty arg off =
        let t, n = shape ty
        require (t <> Bool)
        define id ty (Array.init n (fun lane -> emit ("load " + (string (scalar t)) + ", " + (string (pointer arg off lane)) + ", align 1")))
    let store arg off id =
        let t, xs = get id
        require (t <> Bool)
        xs |> Array.iteri (fun lane x -> line ("store " + (string (scalar t)) + " " + (string (x)) + ", " + (string (pointer arg off lane)) + ", align 1"))
    let atomic id ty op arg off src =
        let t, x = one src
        require (ty = Scalar t && (t = I32 || t = U32))
        let name =
            match op with
            | AAdd -> "add" | AXchg -> "xchg" | AOr -> "or" | AAnd -> "and" | AXor -> "xor"
            | AMin -> if t = I32 then "min" else "umin"
            | AMax -> if t = I32 then "max" else "umax"
        let scope = if Option.isSome arg then "agent" else "workgroup"
        define id ty [|emit ("atomicrmw " + (string (name)) + " " + (string (pointer arg (offset off) 0)) + ", i32 " + (string (x)) + " syncscope(\"" + (string (scope)) + "\") monotonic, align 4")|]
    let rec block loop (instructions: Block) =
        let mutable ended = false
        for ins in instructions.Instrs do
            if not ended then
                match ins with
                | Instr.Const(v, ty, c) ->
                    let t, _ = shape ty
                    let xs = match c with CVec cs -> List.toArray cs | _ -> [|c|]
                    define v ty (Array.map (constant t) xs)
                | Instr.LoadBuiltin(v, ty, b) ->
                    require (ty = Scalar I32 || ty = Scalar U32)
                    define v ty [|builtin b|]
                | Instr.Bin(v, ty, op, a, b) ->
                    let t, xs = get a
                    let u, ys = get b
                    let dst, n = shape ty
                    require (scalar t = scalar u && xs.Length = ys.Length)
                    match op with
                    | BinOp.Dot when t = F32 && dst = F32 && n = 1 ->
                        let products = arrayMap2 (binary t BinOp.Mul) xs ys
                        define v ty [|arrayReduce (binary t BinOp.Add) products|]
                    | _ ->
                        // Some producers annotate comparisons with their operand type.
                        let comparison =
                            match op with
                            | BinOp.Eq | BinOp.Ne | BinOp.Gt | BinOp.Ge | BinOp.Lt | BinOp.Le -> true
                            | _ -> false
                        require (n = xs.Length && (scalar dst = scalar t || (comparison && dst = Bool)))
                        let result, operand = if comparison then Bool, t else dst, dst
                        values.Add(v, (result, arrayMap2 (binary operand op) xs ys))
                | Instr.Un(v, ty, op, a) ->
                    let t, xs = get a
                    match op with
                    | UnOp.UnpackHalf2x16 ->
                        let v2h = emit ("bitcast i32 " + xs.[0] + " to <2 x half>")
                        let v2f = emit ("fpext <2 x half> " + v2h + " to <2 x float>")
                        let f0 = emit ("extractelement <2 x float> " + v2f + ", i32 0")
                        let f1 = emit ("extractelement <2 x float> " + v2f + ", i32 1")
                        define v ty [| f0; f1 |]
                    | UnOp.PackHalf2x16 ->
                        let h0 = emit ("fptrunc float " + xs.[0] + " to half")
                        let h1 = emit ("fptrunc float " + xs.[1] + " to half")
                        let v0 = emit ("insertelement <2 x half> undef, half " + h0 + ", i32 0")
                        let v1 = emit ("insertelement <2 x half> " + v0 + ", half " + h1 + ", i32 1")
                        let u = emit ("bitcast <2 x half> " + v1 + " to i32")
                        define v ty [| u |]
                    | UnOp.UnpackBfloat2x16 ->
                        let lo = emit ("shl i32 " + xs.[0] + ", 16")
                        let hi = emit ("and i32 " + xs.[0] + ", -65536")
                        let f0 = emit ("bitcast i32 " + lo + " to float")
                        let f1 = emit ("bitcast i32 " + hi + " to float")
                        define v ty [| f0; f1 |]
                    | UnOp.UnpackInt8x4 ->
                        let extractF shL =
                            let s1 = emit ("shl i32 " + xs.[0] + ", " + string shL)
                            let s2 = emit ("ashr i32 " + s1 + ", 24")
                            emit ("sitofp i32 " + s2 + " to float")
                        define v ty [| extractF 24; extractF 16; extractF 8; extractF 0 |]
                    | _ ->
                        define v ty (Array.map (unary t (fst (shape ty)) op) xs)
                | Instr.Compose(v, ty, ids) ->
                    let t, _ = shape ty
                    define v ty (ids |> List.toArray |> Array.collect (fun id ->
                        let s, xs = get id
                        require (scalar s = scalar t)
                        xs))
                | Instr.Extract(v, ty, a, lane) ->
                    let t, xs = get a
                    require (ty = Scalar t && lane >= 0 && lane < xs.Length)
                    define v ty [|xs[lane]|]
                | Instr.Insert(v, ty, a, lane, x) ->
                    let t, xs = get a
                    let s, y = one x
                    require (s = t && fst (shape ty) = t && lane >= 0 && lane < xs.Length)
                    let updated = Array.copy xs
                    updated.[lane] <- y
                    define v ty updated
                | Instr.Select(v, ty, c, a, b) ->
                    let t, xs = get a
                    let u, ys = get b
                    let pred = condition c
                    require (t = u && t = fst (shape ty) && xs.Length = ys.Length)
                    define v ty (arrayMap2 (fun x y -> emit ("select i1 " + (string (pred)) + ", " + (string (scalar t)) + " " + (string (x)) + ", " + (string (scalar t)) + " " + (string (y)))) xs ys)
                | Instr.AllocLocal(v, ty) ->
                    let t, n = shape ty
                    let pointers = Array.init n (fun _ ->
                        let ptr = "%" + fresh()
                        locals.Append(((string (ptr)) + " = alloca " + (string (scalar t)) + ", addrspace(5)\n")) |> ignore
                        ptr)
                    slots.Add(v, (t, pointers))
                | Instr.LoadLocal(v, ty, slot) ->
                    let t, pointers = local slot
                    require (fst (shape ty) = t)
                    define v ty (Array.map (fun ptr -> emit ("load " + (string (scalar t)) + ", ptr addrspace(5) " + (string (ptr)))) pointers)
                | Instr.StoreLocal(slot, x) ->
                    let t, pointers = local slot
                    let u, xs = get x
                    require (t = u && pointers.Length = xs.Length)
                    arrayIter2 (fun ptr y -> line ("store " + (string (scalar t)) + " " + (string (y)) + ", ptr addrspace(5) " + (string (ptr)))) pointers xs
                | Instr.LoadBuffer(v, ty, b, off) -> load v ty (Some(Storage b)) (offset off)
                | Instr.StoreBuffer(b, off, x) -> store (Some(Storage b)) (offset off) x
                | Instr.LoadUniform(v, ty, set, b) -> load v ty (Some(Uniform(set,b))) "0"
                | Instr.LoadUniformOffset(v, ty, set, b, off) -> load v ty (Some(Uniform(set,b))) (offset off)
                | Instr.LoadShared(v, ty, off) -> load v ty None (offset off)
                | Instr.StoreShared(off, x) -> store None (offset off) x
                | Instr.AtomicBuffer(v, ty, op, b, off, x) -> atomic v ty op (Some(Storage b)) off x
                | Instr.AtomicShared(v, ty, op, off, x) -> atomic v ty op None off x
                | Instr.Barrier -> barrier()
                | Instr.If(c, yes, no) ->
                    let left, right, merge = fresh(), fresh(), fresh()
                    line ("br i1 " + (string (condition c)) + ", label %" + (string (left)) + ", label %" + (string (right)))
                    line ((string (left)) + ":")
                    let l = block loop yes
                    if not l then line ("br label %" + (string (merge)))
                    line ((string (right)) + ":")
                    let r = block loop no
                    if not r then line ("br label %" + (string (merge)))
                    ended <- l && r
                    if not ended then line ((string (merge)) + ":")
                | Instr.Loop body ->
                    let start, finish = fresh(), fresh()
                    line ("br label %" + (string (start)))
                    line ((string (start)) + ":")
                    if not (block (Some(start, finish)) body) then line ("br label %" + (string (start)))
                    line ((string (finish)) + ":")
                | Instr.Break | Instr.Continue ->
                    let start, finish = Option.get loop
                    let target = if ins = Instr.Break then finish else start
                    line ("br label %" + (string (target)))
                    ended <- true
                | Instr.Return -> line "ret void"; ended <- true
                | Instr.SubgroupShuffle(v, ty, mode, x, laneArg) ->
                    let t, xs = get x
                    let _, lStr = one laneArg
                    let toI32 (s: string) = if t = F32 then emit ("bitcast float " + s + " to i32") else s
                    let fromI32 (s: string) = if t = F32 then emit ("bitcast i32 " + s + " to float") else s
                    let shufOne (vStr: string) =
                        let vi = toI32 vStr
                        let resI =
                            match mode with
                            | ShuffleMode.Xor ->
                                let myLane = builtin Builtin.SubgroupLocalInvocationId
                                let srcLane = emit ("xor i32 " + myLane + ", " + lStr)
                                let byteIdx = emit ("shl i32 " + srcLane + ", 2")
                                intrinsic "amdgcn.ds.bpermute" "i32" "i32, i32" ("i32 " + byteIdx + ", i32 " + vi)
                            | ShuffleMode.Idx ->
                                let byteIdx = emit ("shl i32 " + lStr + ", 2")
                                intrinsic "amdgcn.ds.bpermute" "i32" "i32, i32" ("i32 " + byteIdx + ", i32 " + vi)
                            | ShuffleMode.Down ->
                                let myLane = builtin Builtin.SubgroupLocalInvocationId
                                let srcLane = emit ("add i32 " + myLane + ", " + lStr)
                                let byteIdx = emit ("shl i32 " + srcLane + ", 2")
                                intrinsic "amdgcn.ds.bpermute" "i32" "i32, i32" ("i32 " + byteIdx + ", i32 " + vi)
                            | ShuffleMode.Up ->
                                let myLane = builtin Builtin.SubgroupLocalInvocationId
                                let srcLane = emit ("sub i32 " + myLane + ", " + lStr)
                                let byteIdx = emit ("shl i32 " + srcLane + ", 2")
                                intrinsic "amdgcn.ds.bpermute" "i32" "i32, i32" ("i32 " + byteIdx + ", i32 " + vi)
                        fromI32 resI
                    define v ty (Array.map shufOne xs)
                | Instr.SubgroupBroadcast(v, ty, x, laneArg) ->
                    let t, xs = get x
                    let _, lStr = one laneArg
                    let toI32 (s: string) = if t = F32 then emit ("bitcast float " + s + " to i32") else s
                    let fromI32 (s: string) = if t = F32 then emit ("bitcast i32 " + s + " to float") else s
                    define v ty (Array.map (fun s ->
                        let r = intrinsic "amdgcn.readlane" "i32" "i32, i32" ("i32 " + toI32 s + ", i32 " + lStr)
                        fromI32 r) xs)
                | Instr.SubgroupAdd(v, ty, x) ->
                    let t, xs = get x
                    let toI32 (s: string) = if t = F32 then emit ("bitcast float " + s + " to i32") else s
                    let fromI32 (s: string) = if t = F32 then emit ("bitcast i32 " + s + " to float") else s
                    let reduceOne (init: string) =
                        let mutable acc = init
                        for xorM in [| 16; 8; 4; 2; 1 |] do
                            let swzCtrl = 0x8000 ||| (xorM <<< 10) ||| 0x1F
                            let peerI = intrinsic "amdgcn.ds.swizzle" "i32" "i32, i32" ("i32 " + toI32 acc + ", i32 " + string swzCtrl)
                            let peer = fromI32 peerI
                            acc <- binary t BinOp.Add acc peer
                        acc
                    define v ty (Array.map reduceOne xs)
                | Instr.SubgroupMax(v, ty, x) ->
                    let t, xs = get x
                    let toI32 (s: string) = if t = F32 then emit ("bitcast float " + s + " to i32") else s
                    let fromI32 (s: string) = if t = F32 then emit ("bitcast i32 " + s + " to float") else s
                    let reduceOne (init: string) =
                        let mutable acc = init
                        for xorM in [| 16; 8; 4; 2; 1 |] do
                            let swzCtrl = 0x8000 ||| (xorM <<< 10) ||| 0x1F
                            let peerI = intrinsic "amdgcn.ds.swizzle" "i32" "i32, i32" ("i32 " + toI32 acc + ", i32 " + string swzCtrl)
                            let peer = fromI32 peerI
                            acc <- binary t BinOp.Max acc peer
                        acc
                    define v ty (Array.map reduceOne xs)
                | Instr.MatrixMulAcc(v, ty, prec, mmaShape, a, bVal, c) ->
                    let _, as' = get a
                    let _, bs' = get bVal
                    let _, cs' = get c
                    if mmaShape.M = 16 && mmaShape.N = 16 && mmaShape.K = 16 && prec = MmaPrecision.F16F32 then
                        // Emit RDNA3 WMMA intrinsic: @llvm.amdgcn.wmma.f32.16x16x16.f16
                        let packVec16 (words: string[]) =
                            let mutable vec = "undef"
                            for i = 0 to min 7 (words.Length - 1) do
                                let h2 = emit ("bitcast i32 " + words.[i] + " to <2 x half>")
                                let h0 = emit ("extractelement <2 x half> " + h2 + ", i32 0")
                                let h1 = emit ("extractelement <2 x half> " + h2 + ", i32 1")
                                vec <- emit ("insertelement <16 x half> " + vec + ", half " + h0 + ", i32 " + string (i * 2))
                                vec <- emit ("insertelement <16 x half> " + vec + ", half " + h1 + ", i32 " + string (i * 2 + 1))
                            vec
                        let packC8 (floats: string[]) =
                            let mutable vec = "zeroinitializer"
                            for i = 0 to min 7 (floats.Length - 1) do
                                vec <- emit ("insertelement <8 x float> " + vec + ", float " + floats.[i] + ", i32 " + string i)
                            vec
                        let vA = packVec16 as'
                        let vB = packVec16 bs'
                        let vC = packC8 cs'
                        let res8 = intrinsic "amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16" "<8 x float>" "<16 x half>, <16 x half>, <8 x float>" ("<16 x half> " + vA + ", <16 x half> " + vB + ", <8 x float> " + vC)
                        let _, nOut = shape ty
                        let out = Array.init nOut (fun i -> emit ("extractelement <8 x float> " + res8 + ", i32 " + string i))
                        define v ty out
                    else
                        let mutable acc = cs'.[0]
                        for i = 0 to as'.Length - 1 do
                            match prec with
                            | MmaPrecision.F32 ->
                                let prod = binary F32 BinOp.Mul as'.[i] bs'.[i]
                                acc <- binary F32 BinOp.Add acc prod
                            | MmaPrecision.F16F32 ->
                                let ha = emit ("fpext <2 x half> (bitcast i32 " + as'.[i] + " to <2 x half>) to <2 x float>")
                                let hb = emit ("fpext <2 x half> (bitcast i32 " + bs'.[i] + " to <2 x half>) to <2 x float>")
                                let a0 = emit ("extractelement <2 x float> " + ha + ", i32 0")
                                let a1 = emit ("extractelement <2 x float> " + ha + ", i32 1")
                                let b0 = emit ("extractelement <2 x float> " + hb + ", i32 0")
                                let b1 = emit ("extractelement <2 x float> " + hb + ", i32 1")
                                acc <- binary F32 BinOp.Add acc (binary F32 BinOp.Mul a0 b0)
                                acc <- binary F32 BinOp.Add acc (binary F32 BinOp.Mul a1 b1)
                            | _ ->
                                let prod = binary F32 BinOp.Mul as'.[i] bs'.[i]
                                acc <- binary F32 BinOp.Add acc prod
                        define v ty (Array.create (snd (shape ty)) acc)
                | _ -> reject "unsupported RDNA instruction"
        ended
    let threads = sx * sy * sz
    if k.SharedBytes > 0 then
        // Match the interpreter's zero-initialized shared allocation, including partial words.
        let yz = emit ("mul i32 " + (string (builtin Builtin.WorkitemIdZ)) + ", " + (string (sy)))
        let row = emit ("add i32 " + (string (yz)) + ", " + (string (builtin Builtin.WorkitemIdY)))
        let start = emit ("mul i32 " + (string (row)) + ", " + (string (sx)))
        let lane = emit ("add i32 " + (string (start)) + ", " + (string (builtin Builtin.WorkitemIdX)))
        line "br label %clear"
        line "clear:"
        line ("%word = phi i32 [" + (string (lane)) + ", %entry], [%next, %write]")
        line ("%more = icmp ult i32 %word, " + (string ((k.SharedBytes+3)/4)))
        line "br i1 %more, label %write, label %ready"
        line "write:"
        line "%dst = getelementptr i32, ptr addrspace(3) @lds, i32 %word"
        line "store i32 0, ptr addrspace(3) %dst, align 4"
        line ("%next = add i32 %word, " + (string (threads)))
        line "br label %clear"
        line "ready:"
        barrier()
    if not (block None k.Body) then line "ret void"
    let source = StringBuilder()
    let append (text: string) = source.Append(text).Append('\n') |> ignore
    append ("target triple = \"" + (string (LLVM.triple)) + "\"")
    if k.SharedBytes > 0 then
        append ("@lds = internal addrspace(3) global [" + (string ((k.SharedBytes+3)/4)) + " x i32] undef, align 4")
    for decl in declarations do append decl
    let parameters = args |> Array.mapi (fun i _ -> ("ptr addrspace(1) %arg" + (string (i)) + ", ")) |> String.concat ""
    append ("define amdgpu_kernel void @main(" + (string (parameters)) + "i32 %nx, i32 %ny, i32 %nz) #0 !reqd_work_group_size !0 {")
    append "entry:"
    source.Append(locals.ToString()).Append(body.ToString()) |> ignore
    append "}"
    // The raw dispatch has neither an AQL packet nor a runtime queue.
    append ("attributes #0 = { \"amdgpu-flat-work-group-size\"=\"" + (string (threads)) + "," + (string (threads)) + "\" \"amdgpu-implicitarg-num-bytes\"=\"0\"")
    append "  \"amdgpu-no-dispatch-ptr\" \"amdgpu-no-queue-ptr\" \"amdgpu-no-dispatch-id\" \"amdgpu-no-implicitarg-ptr\""
    append "  \"amdgpu-no-flat-scratch-init\" \"amdgpu-no-hostcall-ptr\" \"amdgpu-no-heap-ptr\" \"amdgpu-no-default-queue\""
    append "  \"amdgpu-no-multigrid-sync-arg\" \"amdgpu-no-completion-action\" }"
    append ("!0 = !{i32 " + (string (sx)) + ", i32 " + (string (sy)) + ", i32 " + (string (sz)) + "}")
    source.ToString()

/// Lower composite shader ops (Sign, Tan, Asin, Acos, Atan, Atan2, Pow, Step,
/// Length, Normalize, Distance, Cross, Reflect) into primitive IR ops shared by
/// Intel and AMD backends.
let internal lowerExtendedOps (k: Kernel) : Kernel =
    let types = Dictionary<ValueId, Ty>()
    let rec collectTypes (blk: Block) =
        for ins in blk.Instrs do
            match ins with
            | Instr.Const(v, t, _) | Instr.Bin(v, t, _, _, _) | Instr.Un(v, t, _, _)
            | Instr.Extract(v, t, _, _) | Instr.Insert(v, t, _, _, _) | Instr.Compose(v, t, _)
            | Instr.Select(v, t, _, _, _) | Instr.AllocLocal(v, t) | Instr.LoadLocal(v, t, _)
            | Instr.LoadInput(v, t, _) | Instr.LoadBuiltin(v, t, _) | Instr.LoadUniform(v, t, _, _)
            | Instr.LoadUniformOffset(v, t, _, _, _) | Instr.LoadBuffer(v, t, _, _)
            | Instr.LoadShared(v, t, _) | Instr.AtomicBuffer(v, t, _, _, _, _)
            | Instr.AtomicShared(v, t, _, _, _) | Instr.LoadImage(v, t, _, _)
            | Instr.MatrixTimesVector(v, t, _, _) -> types.[v] <- t
            | Instr.If(_, t, e) -> collectTypes t; collectTypes e
            | Instr.Loop bd -> collectTypes bd
            | _ -> ()
    collectTypes k.Body
    let tyWidth id =
        match types.TryGetValue id with
        | true, Vec(_, n) -> n
        | _ -> 1
    let rec hasExt (blk: Block) =
        blk.Instrs |> List.exists (function
            | Instr.Un(_, _, (UnOp.Sign | UnOp.Tan | UnOp.Asin | UnOp.Acos | UnOp.Atan | UnOp.Length | UnOp.Normalize), _)
            | Instr.Bin(_, _, (BinOp.Pow | BinOp.Atan2 | BinOp.Step | BinOp.Cross | BinOp.Reflect | BinOp.Distance), _, _) -> true
            | Instr.Bin(_, Vec(_, n), _, a, b) when (tyWidth a = 1 && tyWidth b = n) || (tyWidth a = n && tyWidth b = 1) -> true
            | Instr.If(_, t, e) -> hasExt t || hasExt e
            | Instr.Loop bd -> hasExt bd
            | _ -> false)
    if not (hasExt k.Body) then k
    else
    let mutable nextId = k.NextId
    let fresh () = let id = nextId in nextId <- nextId + 1; id

    let rec rwBlock (blk: Block) : Block =
        let out = ResizeArray<Instr>()
        let emitF (ty: Ty) (f: float32) =
            let id = fresh ()
            let c = match ty with Scalar F32 -> CF32 f | Vec(F32, n) -> CVec (List.init n (fun _ -> CF32 f)) | _ -> CF32 f
            out.Add(Instr.Const(id, ty, c)); id
        let emitI (ty: Ty) (x: int32) =
            let id = fresh ()
            let c = match ty with Scalar I32 -> CI32 x | Vec(I32, n) -> CVec (List.init n (fun _ -> CI32 x)) | _ -> CI32 x
            out.Add(Instr.Const(id, ty, c)); id
        let emitBin (ty: Ty) op a b = let id = fresh () in out.Add(Instr.Bin(id, ty, op, a, b)); id
        let emitUn (ty: Ty) op a = let id = fresh () in out.Add(Instr.Un(id, ty, op, a)); id
        let emitSel (ty: Ty) c a b = let id = fresh () in out.Add(Instr.Select(id, ty, c, a, b)); id
        let scalarOf = function Scalar s | Vec(s, _) -> s | Ptr _ -> F32
        let widthOf = function Vec(_, n) -> n | _ -> 1
        let boolTyOf ty = match ty with Vec(_, n) -> Vec(Bool, n) | _ -> Scalar Bool
        // Emit per-scalar helper for vector or scalar values.
        let mapScalar1 (dst: ValueId) (ty: Ty) (a: ValueId) (fn: ValueId -> ValueId) =
            let n = widthOf ty
            let st = Scalar (scalarOf ty)
            if n = 1 then
                let r = fn a
                // copy/rebind dst: move via add 0 or rewrite last instr's dst
                let last = out.[out.Count - 1]
                match last with
                | Instr.Bin(id, t, op, x, y) when id = r -> out.[out.Count - 1] <- Instr.Bin(dst, t, op, x, y)
                | Instr.Un(id, t, op, x) when id = r -> out.[out.Count - 1] <- Instr.Un(dst, t, op, x)
                | Instr.Select(id, t, c, x, y) when id = r -> out.[out.Count - 1] <- Instr.Select(dst, t, c, x, y)
                | _ -> out.Add(Instr.Bin(dst, ty, BinOp.Add, r, emitF ty 0.0f))
            else
                let parts =
                    [ for i in 0 .. n - 1 ->
                        let ai = fresh ()
                        out.Add(Instr.Extract(ai, st, a, i))
                        fn ai ]
                out.Add(Instr.Compose(dst, ty, parts))
        let mapScalar2 (dst: ValueId) (ty: Ty) (a: ValueId) (b: ValueId) (fn: ValueId -> ValueId -> ValueId) =
            let n = widthOf ty
            let st = Scalar (scalarOf ty)
            if n = 1 then
                let r = fn a b
                let last = out.[out.Count - 1]
                match last with
                | Instr.Bin(id, t, op, x, y) when id = r -> out.[out.Count - 1] <- Instr.Bin(dst, t, op, x, y)
                | Instr.Un(id, t, op, x) when id = r -> out.[out.Count - 1] <- Instr.Un(dst, t, op, x)
                | Instr.Select(id, t, c, x, y) when id = r -> out.[out.Count - 1] <- Instr.Select(dst, t, c, x, y)
                | _ -> out.Add(Instr.Bin(dst, ty, BinOp.Add, r, emitF ty 0.0f))
            else
                let parts =
                    [ for i in 0 .. n - 1 ->
                        let ai, bi = fresh (), fresh ()
                        out.Add(Instr.Extract(ai, st, a, i))
                        out.Add(Instr.Extract(bi, st, b, i))
                        fn ai bi ]
                out.Add(Instr.Compose(dst, ty, parts))
        let f = Scalar F32
        let b = Scalar Bool
        // Abramowitz-Stegun minimax atan polynomial on [0, 1], max err < 5e-5
        let atanPoly t =
            let t2 = emitBin f BinOp.Mul t t
            let p4 = emitF f 0.0208351f
            let p3 = emitBin f BinOp.Add (emitF f -0.0851330f) (emitBin f BinOp.Mul t2 p4)
            let p2 = emitBin f BinOp.Add (emitF f 0.1801410f) (emitBin f BinOp.Mul t2 p3)
            let p1 = emitBin f BinOp.Add (emitF f -0.3302995f) (emitBin f BinOp.Mul t2 p2)
            let p0 = emitBin f BinOp.Add (emitF f 0.9998660f) (emitBin f BinOp.Mul t2 p1)
            emitBin f BinOp.Mul t p0
        let emitAtan2S y x =
            let ax = emitUn f UnOp.Abs x
            let ay = emitUn f UnOp.Abs y
            let mn = emitBin f BinOp.Min ax ay
            let mx = emitBin f BinOp.Max ax ay
            let eps = emitF f 1e-30f
            let den = emitBin f BinOp.Max mx eps
            let t = emitBin f BinOp.Div mn den
            let p = atanPoly t
            let halfPi = emitF f 1.57079637f
            let pi = emitF f 3.14159274f
            let zero = emitF f 0.0f
            let ayGtAx = emitBin b BinOp.Gt ay ax
            let r0 = emitSel f ayGtAx (emitBin f BinOp.Sub halfPi p) p
            let xNeg = emitBin b BinOp.Lt x zero
            let r1 = emitSel f xNeg (emitBin f BinOp.Sub pi r0) r0
            let yNeg = emitBin b BinOp.Lt y zero
            emitSel f yNeg (emitUn f UnOp.Neg r1) r1
        let emitAtanS x =
            let ax = emitUn f UnOp.Abs x
            let one = emitF f 1.0f
            let zero = emitF f 0.0f
            let halfPi = emitF f 1.57079637f
            let gt1 = emitBin b BinOp.Gt ax one
            let invAx = emitUn f UnOp.Rcp (emitBin f BinOp.Max ax one)
            let t = emitSel f gt1 invAx ax
            let p = atanPoly t
            let r = emitSel f gt1 (emitBin f BinOp.Sub halfPi p) p
            let neg = emitBin b BinOp.Lt x zero
            emitSel f neg (emitUn f UnOp.Neg r) r
        let emitAsinS x =
            let x2 = emitBin f BinOp.Mul x x
            let oneMinus = emitBin f BinOp.Max (emitBin f BinOp.Sub (emitF f 1.0f) x2) (emitF f 0.0f)
            let rt = emitUn f UnOp.Sqrt oneMinus
            emitAtan2S x rt
        let emitAcosS x =
            let x2 = emitBin f BinOp.Mul x x
            let oneMinus = emitBin f BinOp.Max (emitBin f BinOp.Sub (emitF f 1.0f) x2) (emitF f 0.0f)
            let rt = emitUn f UnOp.Sqrt oneMinus
            emitAtan2S rt x

        for ins in blk.Instrs do
            match ins with
            | Instr.Un(v, ty, UnOp.Sign, a) ->
                if scalarOf ty = F32 then
                    mapScalar1 v ty a (fun x ->
                        let z = emitF f 0.0f
                        let p1 = emitF f 1.0f
                        let m1 = emitF f -1.0f
                        let gt = emitBin b BinOp.Gt x z
                        let lt = emitBin b BinOp.Lt x z
                        emitSel f gt p1 (emitSel f lt m1 z))
                else
                    mapScalar1 v ty a (fun x ->
                        let si = Scalar I32
                        let z = emitI si 0
                        let p1 = emitI si 1
                        let m1 = emitI si -1
                        let gt = emitBin b BinOp.Gt x z
                        let lt = emitBin b BinOp.Lt x z
                        emitSel si gt p1 (emitSel si lt m1 z))
            | Instr.Un(v, ty, UnOp.Tan, a) ->
                mapScalar1 v ty a (fun x -> emitBin f BinOp.Div (emitUn f UnOp.Sin x) (emitUn f UnOp.Cos x))
            | Instr.Un(v, ty, UnOp.Atan, a) -> mapScalar1 v ty a emitAtanS
            | Instr.Un(v, ty, UnOp.Asin, a) -> mapScalar1 v ty a emitAsinS
            | Instr.Un(v, ty, UnOp.Acos, a) -> mapScalar1 v ty a emitAcosS
            | Instr.Bin(v, ty, BinOp.Atan2, y, x) -> mapScalar2 v ty y x emitAtan2S
            | Instr.Bin(v, ty, BinOp.Pow, a, e) ->
                mapScalar2 v ty a e (fun x y -> emitUn f UnOp.Exp2 (emitBin f BinOp.Mul y (emitUn f UnOp.Log2 x)))
            | Instr.Bin(v, ty, BinOp.Step, edge, x) ->
                mapScalar2 v ty edge x (fun ed xv ->
                    let lt = emitBin b BinOp.Lt xv ed
                    emitSel f lt (emitF f 0.0f) (emitF f 1.0f))
            | Instr.Un(v, _ty, UnOp.Length, a) ->
                let aTy = match types.TryGetValue a with true, t -> t | _ -> Scalar F32
                if widthOf aTy = 1 then out.Add(Instr.Un(v, f, UnOp.Abs, a))
                else
                    let d = emitBin f BinOp.Dot a a
                    out.Add(Instr.Un(v, f, UnOp.Sqrt, d))
            | Instr.Un(v, ty, UnOp.Normalize, a) ->
                let n = widthOf ty
                if n = 1 then
                    mapScalar1 v ty a (fun x ->
                        let z = emitF f 0.0f
                        let gt = emitBin b BinOp.Gt x z
                        let lt = emitBin b BinOp.Lt x z
                        emitSel f gt (emitF f 1.0f) (emitSel f lt (emitF f -1.0f) z))
                else
                    let d = emitBin f BinOp.Dot a a
                    let invLen = emitUn f UnOp.Rsqrt d
                    let splat = fresh ()
                    out.Add(Instr.Compose(splat, ty, List.init n (fun _ -> invLen)))
                    out.Add(Instr.Bin(v, ty, BinOp.Mul, a, splat))
            | Instr.Bin(v, _ty, BinOp.Distance, a, bVal) ->
                let aTy = match types.TryGetValue a with true, t -> t | _ -> Scalar F32
                let diff = emitBin aTy BinOp.Sub a bVal
                if widthOf aTy = 1 then out.Add(Instr.Un(v, f, UnOp.Abs, diff))
                else
                    let d = emitBin f BinOp.Dot diff diff
                    out.Add(Instr.Un(v, f, UnOp.Sqrt, d))
            | Instr.Bin(v, ty, BinOp.Cross, a, bVal) ->
                let ax, ay, az = fresh (), fresh (), fresh ()
                let bx, by, bz = fresh (), fresh (), fresh ()
                out.Add(Instr.Extract(ax, f, a, 0)); out.Add(Instr.Extract(ay, f, a, 1)); out.Add(Instr.Extract(az, f, a, 2))
                out.Add(Instr.Extract(bx, f, bVal, 0)); out.Add(Instr.Extract(by, f, bVal, 1)); out.Add(Instr.Extract(bz, f, bVal, 2))
                let cx = emitBin f BinOp.Sub (emitBin f BinOp.Mul ay bz) (emitBin f BinOp.Mul az by)
                let cy = emitBin f BinOp.Sub (emitBin f BinOp.Mul az bx) (emitBin f BinOp.Mul ax bz)
                let cz = emitBin f BinOp.Sub (emitBin f BinOp.Mul ax by) (emitBin f BinOp.Mul ay bx)
                out.Add(Instr.Compose(v, ty, [ cx; cy; cz ]))
            | Instr.Bin(v, ty, BinOp.Reflect, iVal, nVal) ->
                let n = widthOf ty
                let d = if n = 1 then emitBin f BinOp.Mul nVal iVal else emitBin f BinOp.Dot nVal iVal
                let twoD = emitBin f BinOp.Mul (emitF f 2.0f) d
                let scaledN =
                    if n = 1 then emitBin f BinOp.Mul twoD nVal
                    else
                        let splat = fresh ()
                        out.Add(Instr.Compose(splat, ty, List.init n (fun _ -> twoD)))
                        emitBin ty BinOp.Mul splat nVal
                out.Add(Instr.Bin(v, ty, BinOp.Sub, iVal, scaledN))
            | Instr.Bin(v, (Vec(st, n) as ty), op, a, bVal) when (tyWidth a = 1 && tyWidth bVal = n) || (tyWidth a = n && tyWidth bVal = 1) ->
                let a' =
                    if tyWidth a = 1 then
                        let s = fresh ()
                        out.Add(Instr.Compose(s, Vec(st, n), List.init n (fun _ -> a)))
                        s
                    else a
                let b' =
                    if tyWidth bVal = 1 then
                        let s = fresh ()
                        out.Add(Instr.Compose(s, Vec(st, n), List.init n (fun _ -> bVal)))
                        s
                    else bVal
                out.Add(Instr.Bin(v, ty, op, a', b'))
            | Instr.If(c, t, e) -> out.Add(Instr.If(c, rwBlock t, rwBlock e))
            | Instr.Loop bd -> out.Add(Instr.Loop(rwBlock bd))
            | other -> out.Add other
        { Instrs = List.ofSeq out }
    let body' = rwBlock k.Body
    { k with Body = body'; NextId = nextId }

/// Lower a compute kernel to AMDHSA LLVM IR text (pure F#, works freestanding on RBT-OS).
let emitLlvmIr (k: Kernel) : Result<string, string> =
    match Validate.kernel k, k.Stage with
    | Error e, _ -> Error ("IR validation: " + e)
    | _, Compute ((x,y,z) as size) ->
        if max x (max y z) > 1024 || x*y*z > 1024 then Error "workgroup exceeds 1024 threads"
        elif k.SharedBytes < 0 || k.SharedBytes > 65536 then Error "invalid LDS size"
        else
            let args =
                [| for b in k.Buffers -> Storage b.Binding
                   for u in k.Uniforms -> Uniform(u.Set, u.Binding) |]
            let argOrder = function
                | Storage b -> 0, b, 0
                | Uniform(s, b) -> 1, s, b
            for i = 1 to args.Length - 1 do
                let key = args.[i]
                let keyOrd = argOrder key
                let mutable j = i - 1
                while j >= 0 && argOrder args.[j] > keyOrd do
                    args.[j + 1] <- args.[j]
                    j <- j - 1
                args.[j + 1] <- key
            let mutable duplicate = false
            for i in 1 .. args.Length - 1 do
                if args[i-1] = args[i] then duplicate <- true
            if duplicate then Error "duplicate kernarg binding"
            else
                try
                    let k = Lower.matrixProducts k |> lowerExtendedOps
                    Ok (lower k size args)
                with CompilerError e -> Error e
    | _ -> Error "RDNA requires a compute kernel"

let compile (processor: Processor) (k: Kernel) : Result<Program, string> =
    match Validate.kernel k, k.Stage with
    | Error e, _ -> Error ("IR validation: " + e)
    | _, Compute ((x,y,z) as size) ->
        if max x (max y z) > 1024 || x*y*z > 1024 then Error "workgroup exceeds 1024 threads"
        elif k.SharedBytes < 0 || k.SharedBytes > 65536 then Error "invalid LDS size"
        else
            let args =
                [| for b in k.Buffers -> Storage b.Binding
                   for u in k.Uniforms -> Uniform(u.Set, u.Binding) |]
            let argOrder = function
                | Storage b -> 0, b, 0
                | Uniform(s, b) -> 1, s, b
            for i = 1 to args.Length - 1 do
                let key = args.[i]
                let keyOrd = argOrder key
                let mutable j = i - 1
                while j >= 0 && argOrder args.[j] > keyOrd do
                    args.[j + 1] <- args.[j]
                    j <- j - 1
                args.[j + 1] <- key
            let mutable duplicate = false
            for i in 1 .. args.Length - 1 do
                if args[i-1] = args[i] then duplicate <- true
            if duplicate then Error "duplicate kernarg binding"
            else
                try
                    let k = Lower.matrixProducts k |> lowerExtendedOps
#if RBT
                    lower k size args |> LLVM.emit processor (fun _ -> reject "unreachable") |> Ok
#else
                    lower k size args |> LLVM.emit processor (unpack processor size args) |> Ok
#endif
                with
                | CompilerError e -> Error e
#if !RBT
                | :? DllNotFoundException as e -> Error e.Message
                | :? EntryPointNotFoundException as e -> Error e.Message
#endif
    | _ -> Error "RDNA requires a compute kernel"
