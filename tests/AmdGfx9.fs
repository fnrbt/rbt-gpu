/// Wave64 interpreter for LLVM's GFX9 buffer raster kernels. LLVM supplies
/// instruction boundaries and opcodes; all operands are decoded from .text.
module AmdGfx9

open System
open Gpu.Rdna
open Gpu.AmdGcn3

let private bits (w:uint32) lo mask = int (w >>> lo) &&& mask
let private floatOf = BitConverter.UInt32BitsToSingle
let private wordOf = BitConverter.SingleToUInt32Bits
let private pair (s:uint32[]) i = uint64 s[i] ||| (uint64 s[i+1] <<< 32)
let private putPair (s:uint32[]) i (x:uint64) = s[i] <- uint32 x; s[i+1] <- uint32 (x >>> 32)

let execute (p:Gpu.Rdna.Program) (user:uint32[]) groupX (read:uint64->uint32) (write:uint64->uint32->unit) =
    if p.Target <> Gfx902 || p.LocalSize <> (64,1,1) || p.GroupSegmentBytes <> 0 then invalidArg "p" "expected a single GFX902 wave per group"
    let decoded = AmdDisasm.decode p |> Array.map (fun (at,size,text) ->
        let name = text.Split([|' ';'\t'|]).[0].Replace("_e64","").Replace("_e32","")
        at,struct (name,size,BitConverter.ToUInt32(p.Code,at),if size=8 then BitConverter.ToUInt32(p.Code,at+4) else 0u)) |> dict
    let s = Array.zeroCreate<uint32> 128
    let v = Array2D.zeroCreate<uint32> 256 64
    let mutable scc = false
    user.CopyTo(s,0)
    if p.DispatchRsrc2 &&& 0x80u <> 0u then s[user.Length] <- uint32 groupX
    putPair s 126 UInt64.MaxValue
    for lane in 0..63 do v[0,lane] <- uint32 lane
    let mutable pc,steps = 0,0
    while pc <> -1 do
        steps <- steps+1
        if steps > 100000 then failwith "wave did not terminate"
        let struct (op,size,w,ext) = decoded[pc]
        let unsupported () = failwithf "unsupported GFX9 %s at %x: %08x %08x" op pc w ext
        let exec,vcc = pair s 126,pair s 106
        let lanes body =
            let mutable mask = exec
            while mask <> 0UL do
                let lane = Numerics.BitOperations.TrailingZeroCount mask
                body lane
                mask <- mask &&& (mask-1UL)
        let src lane code =
            if code < 128 then s[code]
            elif code >= 256 then v[code-256,lane]
            elif code = 248 then 0x3e22f983u // 1/(2*pi)
            else
                match decodeSrc9 code (fun () -> ext) with
                | OpInlineInt x -> uint32 x
                | OpInlineFloat x -> wordOf x
                | OpLiteral x -> x
                | _ -> unsupported()
        let wide code = if code < 128 then pair s code else uint64 (int64 (int32 (src 0 code)))
        let a,b,d = bits w 0 255,bits w 8 255,bits w 16 127
        let x,y =
            if w >>> 23 = 0x17du then src 0 a,0u
            elif w >>> 23 = 0x17eu || w >>> 30 = 2u && w >>> 28 <> 11u then src 0 a,src 0 b
            else 0u,0u
        let set value = s[d] <- value; scc <- value <> 0u
        let set64 value = putPair s d value; scc <- value <> 0UL
        let branch take = if take then pc <- pc + 4*int (int16 w)
        pc <- pc + size
        match op with
        | "s_endpgm" -> pc <- -1
        | "s_nop" | "s_waitcnt" -> () // synchronous memory
        | "s_branch" -> branch true
        | "s_cbranch_execz" -> branch (exec=0UL)
        | "s_cbranch_execnz" -> branch (exec<>0UL)
        | "s_cbranch_vccnz" -> branch (vcc<>0UL)
        | "s_cbranch_vccz" -> branch (vcc=0UL)
        | "s_cbranch_scc0" -> branch (not scc)
        | "s_cbranch_scc1" -> branch scc
        | "s_movk_i32" -> s[d] <- uint32 (int32 (int16 w))
        | "s_mov_b32" -> s[d] <- x
        | "s_mov_b64" -> putPair s d (wide a)
        | "s_and_saveexec_b64" ->
            let mask = wide a &&& exec
            putPair s d exec; putPair s 126 mask; scc <- mask <> 0UL
        | "s_and_b64" -> set64 (wide a &&& wide b)
        | "s_or_b64" -> set64 (wide a ||| wide b)
        | "s_xor_b64" -> set64 (wide a ^^^ wide b)
        | "s_and_b32" -> set (x &&& y)
        | "s_or_b32" -> set (x ||| y)
        | "s_cmp_lt_u32" -> scc <- x < y
        | "s_cselect_b32" -> s[d] <- if scc then x else y
        | "s_cselect_b64" -> putPair s d (wide (if scc then a else b))
        | "s_lshl_b32" -> set (x <<< int y)
        | "s_lshr_b32" -> set (x >>> int y)
        | "s_mul_i32" -> s[d] <- x*y
        | "s_bfe_i32" ->
            let offset,width = int y &&& 31,min (32-(int y &&& 31)) (bits y 16 127)
            set (if width=0 then 0u else uint32 (int (x <<< (32-offset-width)) >>> (32-width)))
        | "s_add_i32" -> s[d] <- x+y; scc <- ((x ^^^ (x+y)) &&& (y ^^^ (x+y))) >>> 31 <> 0u
        | "s_add_u32" | "s_addc_u32" ->
            let r = uint64 x + uint64 y + (if op="s_addc_u32" && scc then 1UL else 0UL)
            s[d] <- uint32 r; scc <- r > 0xffffffffUL
        | name when name.StartsWith "s_load_dword" ->
            if w &&& 0x24000u <> 0x20000u then unsupported()
            let addr = pair s (2 * bits w 0 63) + uint64 (bits ext 0 0x1fffff)
            let count = 1 <<< bits w 18 7
            for j = 0 to count-1 do s[bits w 6 127+j] <- read (addr+uint64 (4*j))
        | "global_load_dword" | "global_load_dwordx2" | "global_load_dwordx4" | "global_store_dword" ->
            let addr,data,sg,dst = bits ext 0 255,bits ext 8 255,bits ext 16 127,bits ext 24 255
            let off = uint64 (int64 (int (w <<< 19) >>> 19))
            lanes (fun lane ->
                let lo = uint64 v[addr,lane]
                let baseVa = if sg=127 then uint64 v[addr+1,lane] <<< 32 else pair s sg
                let va = baseVa + lo + off
                if op="global_store_dword" then write va v[data,lane]
                else
                    let count = if op.EndsWith "x4" then 4 elif op.EndsWith "x2" then 2 else 1
                    for i = 0 to count-1 do v[dst+i,lane] <- read (va+uint64 (4*i)))
        | "v_readfirstlane_b32" ->
            let lane = if exec=0UL then 0 else Numerics.BitOperations.TrailingZeroCount exec
            s[bits w 17 127] <- src lane (bits w 0 511)
        | name when name.StartsWith "v_" ->
            let vop3 = w >>> 26 = 0x34u
            let sdwa = not vop3 && bits w 0 511 = 249
            let cmp = name.StartsWith "v_cmp_"
            let dst = if vop3 then a else bits w 17 255
            let s0 = if vop3 then bits ext 0 511 elif sdwa then 256+bits ext 0 255 else bits w 0 511
            let s1 = if vop3 then bits ext 9 511 else 256+bits w 9 255
            let s2 = if vop3 then bits ext 18 511 else 106
            let mutable flags = 0UL
            let flag lane yes = if yes then flags <- flags ||| (1UL <<< lane)
            let scale = op="v_div_scale_f32"
            let carry = op="v_add_co_u32" || op="v_addc_co_u32"
            lanes (fun lane ->
                let operand n sel =
                    let z = src lane sel
                    if not vop3 || not (name.EndsWith "_f32") then z else
                    let z = if not scale && bits w (8+n) 1 = 1 then z &&& 0x7fffffffu else z
                    if bits ext (29+n) 1 = 1 then z ^^^ 0x80000000u else z
                let x,y = operand 0 s0,operand 1 s1
                let z () = operand 2 s2
                let fx,fy = floatOf x,floatOf y
                if cmp then
                    flag lane (match name with
                               | "v_cmp_gt_i32" -> int x > int y | "v_cmp_lt_i32" -> int x < int y
                               | "v_cmp_gt_u32" -> x > y | "v_cmp_lt_u32" -> x < y
                               | "v_cmp_lt_f32" -> fx < fy | "v_cmp_gt_f32" -> fx > fy
                               | "v_cmp_eq_f32" -> fx = fy | "v_cmp_le_f32" -> fx <= fy
                               | _ -> unsupported())
                else
                    let result =
                        match name with
                        | "v_mov_b32" -> x
                        | "v_add_u32" -> x+y | "v_sub_u32" -> x-y
                        | "v_add_co_u32" | "v_addc_co_u32" ->
                            let cin = if name="v_addc_co_u32" then wide s2 >>> lane &&& 1UL else 0UL
                            let r = uint64 x + uint64 y + cin
                            flag lane (r>0xffffffffUL); uint32 r
                        | "v_and_b32" -> x &&& y | "v_or_b32" -> x ||| y
                        | "v_or3_b32" -> x ||| y ||| z()
                        | "v_ashrrev_i32" -> uint32 (int y >>> int x)
                        | "v_lshlrev_b32" -> y <<< int x
                        | "v_lshl_or_b32" -> (x <<< int y) ||| z()
                        | "v_cndmask_b32" -> if wide s2 >>> lane &&& 1UL <> 0UL then y else x
                        | "v_cvt_f32_i32" -> wordOf (single (int x))
                        | "v_cvt_i32_f32" -> uint32 (int (Math.Clamp(double fx,double Int32.MinValue,double Int32.MaxValue)))
                        | "v_cvt_i32_f32_sdwa" when bits ext 16 255 = 6 && bits ext 8 255 < 4 ->
                            (uint32 (int fx) &&& 255u) <<< (8 * bits ext 8 3)
                        | n when n.StartsWith "v_cvt_f32_ubyte" -> wordOf (single (bits x (8*(int n[n.Length-1]-48)) 255))
                        | "v_add_f32" -> wordOf (fx+fy) | "v_sub_f32" -> wordOf (fx-fy)
                        | "v_mul_f32" -> wordOf (fx*fy)
                        | "v_floor_f32" -> wordOf (MathF.Floor fx)
                        | "v_rcp_f32" -> wordOf (1.f / fx)
                        // The operand is in turns, not radians.
                        | "v_fract_f32" -> wordOf (fx - MathF.Floor fx)
                        | "v_sin_f32" -> wordOf (single (Math.Sin(2.0 * Math.PI * double fx)))
                        | "v_cos_f32" -> wordOf (single (Math.Cos(2.0 * Math.PI * double fx)))
                        | "v_fma_f32" -> wordOf (MathF.FusedMultiplyAdd(fx,fy,floatOf (z())))
                        | "v_div_scale_f32" ->
                            // Normal-range Newton iteration needs no prescale. Reject
                            // exceptional exponents rather than silently bypass rescaling.
                            let normal t = t=0.f || abs t >= 1.e-15f && abs t <= 1.e15f
                            if not (normal fy && normal (floatOf (z()))) then unsupported()
                            x
                        | "v_div_fmas_f32" ->
                            let q = MathF.FusedMultiplyAdd(fx,fy,floatOf (z()))
                            wordOf (if vcc >>> lane &&& 1UL = 0UL then q else MathF.ScaleB(q,32))
                        | "v_div_fixup_f32" ->
                            let numerator = z()
                            if fy = 0.f || floatOf numerator = 0.f then wordOf (floatOf numerator / fy)
                            else (x &&& 0x7fffffffu) ||| ((numerator ^^^ y) &&& 0x80000000u)
                        | _ -> unsupported()
                    v[dst,lane] <- if vop3 && w &&& 0x8000u <> 0u then wordOf (Math.Clamp(floatOf result,0.f,1.f)) else result)
            if cmp then putPair s (if vop3 then dst else 106) flags
            if scale || carry then putPair s (if vop3 then bits w 8 127 else 106) flags
        | _ -> unsupported()
