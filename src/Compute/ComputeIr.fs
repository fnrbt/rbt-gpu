module Rbt.Gpu.Compute.ComputeIr

// =============================================================================
// Ergonomic Pure-F# Compute Shader IR Builder (GPGPU / ML Primitives)
// =============================================================================
// Structured loop/branch emission, tiled Workgroup Shared Memory (LDS/SLM),
// Subgroup collectives, FP16/BF16/INT8/Q4_0/Q8_0 unpack helpers, and MMA.
// 100% pure F# freestanding compatible (zero reflection, rbtc-safe).

open System.Collections.Generic
open Gpu.Ir

/// Fluent builder for structured Compute Gpu.Ir.Kernel modules.
type ComputeBuilder(name: string, localSize: int * int * int) =
    let mutable nextId : ValueId = 0
    let mutable sharedBytes : int = 0
    let buffers = ResizeArray<BufferDecl>()
    let uniforms = ResizeArray<UniformDecl>()
    let blockStack = Stack<ResizeArray<Instr>>()
    do blockStack.Push(ResizeArray<Instr>())

    let cur () = blockStack.Peek()
    let fresh () =
        let id = nextId
        nextId <- nextId + 1
        id
    let emit (i: Instr) = cur().Add(i)

    member _.AddBuffer(binding: int, elemTy: Ty, bufName: string) =
        buffers.Add { Binding = binding; ElementTy = elemTy; Name = bufName }

    member _.AddUniform(set: int, binding: int, ty: Ty, uName: string) =
        uniforms.Add { Set = set; Binding = binding; Ty = ty; Name = uName }

    /// Reserve bytes of workgroup shared memory (LDS/SLM) and return its base byte offset.
    member _.AllocSharedBytes(bytes: int) : int =
        let aligned = ((sharedBytes + 3) / 4) * 4
        sharedBytes <- aligned + ((bytes + 3) / 4) * 4
        aligned

    // --- Constants ---
    member _.ConstF(f: float32) = let v = fresh () in emit (Instr.Const(v, Scalar F32, CF32 f)); v
    member _.ConstI(i: int32)   = let v = fresh () in emit (Instr.Const(v, Scalar I32, CI32 i)); v
    member _.ConstU(u: uint32)  = let v = fresh () in emit (Instr.Const(v, Scalar U32, CU32 u)); v
    member _.ConstB(b: bool)    = let v = fresh () in emit (Instr.Const(v, Scalar Bool, CBool b)); v

    // --- Builtins ---
    member _.Builtin(ty: Ty, btn: Builtin) = let v = fresh () in emit (Instr.LoadBuiltin(v, ty, btn)); v
    member this.WorkitemX() = this.Builtin(Scalar U32, Builtin.WorkitemIdX)
    member this.WorkitemY() = this.Builtin(Scalar U32, Builtin.WorkitemIdY)
    member this.WorkitemZ() = this.Builtin(Scalar U32, Builtin.WorkitemIdZ)
    member this.WorkgroupX() = this.Builtin(Scalar U32, Builtin.WorkgroupIdX)
    member this.WorkgroupY() = this.Builtin(Scalar U32, Builtin.WorkgroupIdY)
    member this.WorkgroupZ() = this.Builtin(Scalar U32, Builtin.WorkgroupIdZ)
    member this.GlobalX() = this.Builtin(Scalar U32, Builtin.GlobalInvocationIdX)
    member this.GlobalY() = this.Builtin(Scalar U32, Builtin.GlobalInvocationIdY)
    member this.GlobalZ() = this.Builtin(Scalar U32, Builtin.GlobalInvocationIdZ)
    member this.SubgroupId() = this.Builtin(Scalar U32, Builtin.SubgroupId)
    member this.SubgroupLocalId() = this.Builtin(Scalar U32, Builtin.SubgroupLocalInvocationId)
    member this.SubgroupSize() = this.Builtin(Scalar U32, Builtin.SubgroupSize)

    // --- Locals ---
    member _.AllocLocal(ty: Ty) = let v = fresh () in emit (Instr.AllocLocal(v, ty)); v
    member _.LoadLocal(ty: Ty, slot: ValueId) = let v = fresh () in emit (Instr.LoadLocal(v, ty, slot)); v
    member _.StoreLocal(slot: ValueId, x: ValueId) = emit (Instr.StoreLocal(slot, x))
    member this.Local(ty: Ty, init: ValueId) =
        let slot = this.AllocLocal(ty)
        this.StoreLocal(slot, init)
        slot

    // --- Binary / Unary / Vector / Select ---
    member _.Bin(ty: Ty, op: BinOp, a: ValueId, b: ValueId) =
        let v = fresh () in emit (Instr.Bin(v, ty, op, a, b)); v
    member _.Un(ty: Ty, op: UnOp, a: ValueId) =
        let v = fresh () in emit (Instr.Un(v, ty, op, a)); v
    member _.Extract(ty: Ty, vec: ValueId, idx: int) =
        let v = fresh () in emit (Instr.Extract(v, ty, vec, idx)); v
    member _.Compose(ty: Ty, parts: ValueId list) =
        let v = fresh () in emit (Instr.Compose(v, ty, parts)); v
    member _.Select(ty: Ty, cond: ValueId, a: ValueId, b: ValueId) =
        let v = fresh () in emit (Instr.Select(v, ty, cond, a, b)); v

    // Integer U32 ops
    member this.AddU(a, b) = this.Bin(Scalar U32, BinOp.Add, a, b)
    member this.SubU(a, b) = this.Bin(Scalar U32, BinOp.Sub, a, b)
    member this.MulU(a, b) = this.Bin(Scalar U32, BinOp.Mul, a, b)
    member this.DivU(a, b) = this.Bin(Scalar U32, BinOp.Div, a, b)
    member this.RemU(a, b) = this.Bin(Scalar U32, BinOp.Rem, a, b)
    member this.AndU(a, b) = this.Bin(Scalar U32, BinOp.And, a, b)
    member this.OrU(a, b)  = this.Bin(Scalar U32, BinOp.Or, a, b)
    member this.XorU(a, b) = this.Bin(Scalar U32, BinOp.Xor, a, b)
    member this.ShlU(a, b) = this.Bin(Scalar U32, BinOp.Shl, a, b)
    member this.ShrU(a, b) = this.Bin(Scalar U32, BinOp.LShr, a, b)
    member this.MinU(a, b) = this.Bin(Scalar U32, BinOp.Min, a, b)
    member this.MaxU(a, b) = this.Bin(Scalar U32, BinOp.Max, a, b)
    member this.LtU(a, b)  = this.Bin(Scalar Bool, BinOp.Lt, a, b)
    member this.LeU(a, b)  = this.Bin(Scalar Bool, BinOp.Le, a, b)
    member this.GtU(a, b)  = this.Bin(Scalar Bool, BinOp.Gt, a, b)
    member this.GeU(a, b)  = this.Bin(Scalar Bool, BinOp.Ge, a, b)
    member this.EqU(a, b)  = this.Bin(Scalar Bool, BinOp.Eq, a, b)
    member this.NeU(a, b)  = this.Bin(Scalar Bool, BinOp.Ne, a, b)

    // Integer I32 ops
    member this.AddI(a, b)  = this.Bin(Scalar I32, BinOp.Add, a, b)
    member this.SubI(a, b)  = this.Bin(Scalar I32, BinOp.Sub, a, b)
    member this.MulI(a, b)  = this.Bin(Scalar I32, BinOp.Mul, a, b)
    member this.ShlI(a, b)  = this.Bin(Scalar I32, BinOp.Shl, a, b)
    member this.AShrI(a, b) = this.Bin(Scalar I32, BinOp.AShr, a, b)
    member this.LtI(a, b)   = this.Bin(Scalar Bool, BinOp.Lt, a, b)

    // Float32 ops
    member this.AddF(a, b) = this.Bin(Scalar F32, BinOp.Add, a, b)
    member this.SubF(a, b) = this.Bin(Scalar F32, BinOp.Sub, a, b)
    member this.MulF(a, b) = this.Bin(Scalar F32, BinOp.Mul, a, b)
    member this.DivF(a, b) = this.Bin(Scalar F32, BinOp.Div, a, b)
    member this.MinF(a, b) = this.Bin(Scalar F32, BinOp.Min, a, b)
    member this.MaxF(a, b) = this.Bin(Scalar F32, BinOp.Max, a, b)
    member this.PowF(a, b) = this.Bin(Scalar F32, BinOp.Pow, a, b)
    member this.NegF(a)    = this.Un(Scalar F32, UnOp.Neg, a)
    member this.AbsF(a)    = this.Un(Scalar F32, UnOp.Abs, a)
    member this.SqrtF(a)   = this.Un(Scalar F32, UnOp.Sqrt, a)
    member this.RsqrtF(a)  = this.Un(Scalar F32, UnOp.Rsqrt, a)
    member this.RcpF(a)    = this.Un(Scalar F32, UnOp.Rcp, a)
    member this.SinF(a)    = this.Un(Scalar F32, UnOp.Sin, a)
    member this.CosF(a)    = this.Un(Scalar F32, UnOp.Cos, a)
    member this.Exp2F(a)   = this.Un(Scalar F32, UnOp.Exp2, a)
    member this.Log2F(a)   = this.Un(Scalar F32, UnOp.Log2, a)
    /// Natural exp(x) = exp2(x * log2(e)), clamped for numerical safety.
    member this.ExpF(a) =
        let clamped = this.MaxF(this.ConstF(-80.0f), this.MinF(this.ConstF(80.0f), a))
        this.Exp2F(this.MulF(clamped, this.ConstF(1.4426950408889634f)))
    /// Numerically stable tanh(x) = 1 - 2 / (exp(2x) + 1) clamped to [-10, 10].
    member this.TanhF(a) =
        let c = this.MaxF(this.ConstF(-10.0f), this.MinF(this.ConstF(10.0f), a))
        let e2 = this.ExpF(this.MulF(this.ConstF(2.0f), c))
        let num = this.SubF(e2, this.ConstF(1.0f))
        let den = this.AddF(e2, this.ConstF(1.0f))
        this.DivF(num, den)
    member this.LtF(a, b) = this.Bin(Scalar Bool, BinOp.Lt, a, b)
    member this.LeF(a, b) = this.Bin(Scalar Bool, BinOp.Le, a, b)
    member this.GtF(a, b) = this.Bin(Scalar Bool, BinOp.Gt, a, b)
    member this.GeF(a, b) = this.Bin(Scalar Bool, BinOp.Ge, a, b)

    // Bool / Casts
    member this.AndB(a, b) = this.Bin(Scalar Bool, BinOp.And, a, b)
    member this.OrB(a, b)  = this.Bin(Scalar Bool, BinOp.Or, a, b)
    member this.NotB(a)    = this.Un(Scalar Bool, UnOp.Not, a)
    member this.UToF(a)    = this.Un(Scalar F32, UnOp.UToF, a)
    member this.IToF(a)    = this.Un(Scalar F32, UnOp.IToF, a)
    member this.FToI(a)    = this.Un(Scalar I32, UnOp.FToI, a)
    member this.FToU(a)    = this.Un(Scalar U32, UnOp.FToU, a)
    member this.BitcastF2U(a) = this.Un(Scalar U32, UnOp.BitcastFToU, a)
    member this.BitcastU2F(a) = this.Un(Scalar F32, UnOp.BitcastUToF, a)
    member this.BitcastU2I(a) = this.Un(Scalar I32, UnOp.BitcastFToI, this.BitcastU2F(a))
    member this.BitcastI2U(a) = this.Un(Scalar U32, UnOp.BitcastFToU, this.Un(Scalar F32, UnOp.BitcastIToF, a))

    // Low-precision unpack / pack primitives
    member this.UnpackHalf2x16(u)   = this.Un(Vec(F32, 2), UnOp.UnpackHalf2x16, u)
    member this.PackHalf2x16(v2)    = this.Un(Scalar U32, UnOp.PackHalf2x16, v2)
    member this.UnpackBfloat2x16(u) = this.Un(Vec(F32, 2), UnOp.UnpackBfloat2x16, u)
    member this.UnpackInt8x4(u)     = this.Un(Vec(F32, 4), UnOp.UnpackInt8x4, u)

    // --- Buffers, Uniforms, Shared Memory, Barriers ---
    member _.LoadBuf(ty: Ty, binding: int, byteOff: ValueId) =
        let v = fresh () in emit (Instr.LoadBuffer(v, ty, binding, byteOff)); v
    member _.StoreBuf(binding: int, byteOff: ValueId, value: ValueId) =
        emit (Instr.StoreBuffer(binding, byteOff, value))
    member _.LoadUbo(ty: Ty, set: int, binding: int, byteOff: ValueId) =
        let v = fresh () in emit (Instr.LoadUniformOffset(v, ty, set, binding, byteOff)); v
    member _.LoadShared(ty: Ty, byteOff: ValueId) =
        let v = fresh () in emit (Instr.LoadShared(v, ty, byteOff)); v
    member _.StoreShared(byteOff: ValueId, value: ValueId) =
        emit (Instr.StoreShared(byteOff, value))
    member _.WorkgroupBarrier() = emit Instr.Barrier

    /// Load a 32-bit float at element index `idxU` from an f32 storage buffer.
    member this.LoadBufF32(binding: int, idxU: ValueId) =
        this.LoadBuf(Scalar F32, binding, this.ShlU(idxU, this.ConstU 2u))
    member this.StoreBufF32(binding: int, idxU: ValueId, value: ValueId) =
        this.StoreBuf(binding, this.ShlU(idxU, this.ConstU 2u), value)
    member this.LoadBufU32(binding: int, idxU: ValueId) =
        this.LoadBuf(Scalar U32, binding, this.ShlU(idxU, this.ConstU 2u))
    member this.StoreBufU32(binding: int, idxU: ValueId, value: ValueId) =
        this.StoreBuf(binding, this.ShlU(idxU, this.ConstU 2u), value)

    /// Load an aligned 16-bit uint16 (at even byte offset) from a u32 storage buffer.
    /// Zero extensions required (works identically on Software, Vulkan 1.0/1.1, Intel/AMD/NVIDIA).
    member this.LoadU16AlignedFromU32Buf(binding: int, evenByteOffU: ValueId) =
        let wordByteOff = this.AndU(evenByteOffU, this.ConstU 0xFFFFFFFCu)
        let shift = this.ShlU(this.AndU(evenByteOffU, this.ConstU 2u), this.ConstU 3u)
        let word = this.LoadBuf(Scalar U32, binding, wordByteOff)
        this.AndU(this.ShrU(word, shift), this.ConstU 0xFFFFu)

    /// Load an IEEE-754 FP16 scalar at an even byte offset from a u32 storage buffer as f32.
    member this.LoadF16FromU32Buf(binding: int, evenByteOffU: ValueId) =
        let h16 = this.LoadU16AlignedFromU32Buf(binding, evenByteOffU)
        let v2 = this.UnpackHalf2x16(h16)
        this.Extract(Scalar F32, v2, 0)

    /// Load from workgroup shared memory by f32 element index + base byte offset.
    member this.LoadSharedF32(baseBytes: int, idxU: ValueId) =
        let off =
            if baseBytes = 0 then this.ShlU(idxU, this.ConstU 2u)
            else this.AddU(this.ConstU(uint32 baseBytes), this.ShlU(idxU, this.ConstU 2u))
        this.LoadShared(Scalar F32, off)

    member this.StoreSharedF32(baseBytes: int, idxU: ValueId, value: ValueId) =
        let off =
            if baseBytes = 0 then this.ShlU(idxU, this.ConstU 2u)
            else this.AddU(this.ConstU(uint32 baseBytes), this.ShlU(idxU, this.ConstU 2u))
        this.StoreShared(off, value)

    member this.LoadSharedU32(baseBytes: int, idxU: ValueId) =
        let off =
            if baseBytes = 0 then this.ShlU(idxU, this.ConstU 2u)
            else this.AddU(this.ConstU(uint32 baseBytes), this.ShlU(idxU, this.ConstU 2u))
        this.LoadShared(Scalar U32, off)

    member this.StoreSharedU32(baseBytes: int, idxU: ValueId, value: ValueId) =
        let off =
            if baseBytes = 0 then this.ShlU(idxU, this.ConstU 2u)
            else this.AddU(this.ConstU(uint32 baseBytes), this.ShlU(idxU, this.ConstU 2u))
        this.StoreShared(off, value)

    // --- Subgroup / Warp Collectives & MMA ---
    member _.SubgroupShuffle(ty: Ty, mode: ShuffleMode, x: ValueId, laneOrDelta: ValueId) =
        let v = fresh () in emit (Instr.SubgroupShuffle(v, ty, mode, x, laneOrDelta)); v
    member _.SubgroupAdd(ty: Ty, x: ValueId) =
        let v = fresh () in emit (Instr.SubgroupAdd(v, ty, x)); v
    member _.SubgroupMax(ty: Ty, x: ValueId) =
        let v = fresh () in emit (Instr.SubgroupMax(v, ty, x)); v
    member _.SubgroupBroadcast(ty: Ty, x: ValueId, lane: ValueId) =
        let v = fresh () in emit (Instr.SubgroupBroadcast(v, ty, x, lane)); v
    member _.MatrixMulAcc(ty: Ty, prec: MmaPrecision, shape: MmaShape, a: ValueId, b: ValueId, c: ValueId) =
        let v = fresh () in emit (Instr.MatrixMulAcc(v, ty, prec, shape, a, b, c)); v

    // --- Structured Control Flow ---
    member _.Break() = emit Instr.Break
    member _.Continue() = emit Instr.Continue
    member _.Return() = emit Instr.Return

    member _.IfElse(cond: ValueId, thenFn: unit -> unit, elseFn: unit -> unit) =
        blockStack.Push(ResizeArray<Instr>())
        thenFn ()
        let thenBlk = { Instrs = List.ofSeq (blockStack.Pop()) }
        blockStack.Push(ResizeArray<Instr>())
        elseFn ()
        let elseBlk = { Instrs = List.ofSeq (blockStack.Pop()) }
        emit (Instr.If(cond, thenBlk, elseBlk))

    member this.IfThen(cond: ValueId, thenFn: unit -> unit) =
        this.IfElse(cond, thenFn, fun () -> ())

    member _.Loop(bodyFn: unit -> unit) =
        blockStack.Push(ResizeArray<Instr>())
        bodyFn ()
        let blk = { Instrs = List.ofSeq (blockStack.Pop()) }
        emit (Instr.Loop blk)

    /// Structured unsigned loop: `for i = startU; i < endU; i += stepU do bodyFn i`.
    member this.ForRangeU(startU: ValueId, endU: ValueId, stepU: ValueId, bodyFn: ValueId -> unit) =
        let iSlot = this.Local(Scalar U32, startU)
        this.Loop(fun () ->
            let iVal = this.LoadLocal(Scalar U32, iSlot)
            let doneCond = this.GeU(iVal, endU)
            this.IfThen(doneCond, fun () -> this.Break())
            bodyFn iVal
            let nextI = this.AddU(iVal, stepU)
            this.StoreLocal(iSlot, nextI))

    /// Build the validated Compute Gpu.Ir.Kernel.
    member _.Build() : Kernel =
        emit Instr.Return
        let root = { Instrs = List.ofSeq (blockStack.Pop()) }
        { Name = name
          Stage = Compute localSize
          Inputs = []
          Outputs = []
          Uniforms = List.ofSeq uniforms
          Buffers = List.ofSeq buffers
          Textures = []
          Body = root
          NextId = nextId
          SharedBytes = sharedBytes }
