module internal Gpu.DxbcAlu

open Gpu.Ir
open Gpu.DxbcFormat

// DXBC registers have no persistent numeric type. Track the current SSA value
// of each component, interpreting its bits only when a typed opcode reads it.
[<Struct>]
type Value = { Id:ValueId; Kind:ScalarTy }

let lanes mask = [for i in 0..3 do if mask &&& (1 <<< i) <> 0 then yield i]

let lowerAlu (operand:unit -> Operand) (validateDest:Operand -> unit)
             (read:ScalarTy -> Operand -> int -> Value) (get:Register -> int -> int -> Value)
             (put:Register -> int -> int -> Value -> unit) (literal:ScalarTy -> uint32 -> Value)
             (unary:ScalarTy -> UnOp -> Value -> Value) (bin:BinOp -> Value -> Value -> Value)
             (select:Value -> Value -> Value -> Value) (cast:ScalarTy -> Value -> Value)
             (derivative:int -> Value -> Value) =
    let uint = literal U32
    let fp = literal F32
    let shr x n = bin BinOp.LShr x (uint n)
    let shl x n = bin BinOp.Shl x (uint n)
    let mask x m = bin BinOp.And x (uint m)
    let count x = mask x 31u
    let add = bin BinOp.Add
    let sub = bin BinOp.Sub
    let mul = bin BinOp.Mul
    let either = bin BinOp.Or
    let isZero x = bin BinOp.Eq x (uint 0u)
    let flag c = select c (uint 1u) (uint 0u)
    let nonzero x = bin BinOp.Ne x (uint 0u)
    let saturate x =
        check (x.Kind = F32) "saturate on non-float result"
        let zero = fp 0u
        // An unordered comparison must produce zero for _sat(NaN).
        select (bin BinOp.Ge x zero) (bin BinOp.Min x (fp 0x3f800000u)) zero
    let toInteger signed x =
        // Avoid ever converting NaN or an out-of-range value, even on targets
        // with undefined conversion results. INT_MAX and UINT_MAX round up in f32.
        let lower = fp (if signed then 0xcf000000u else 0u)
        let upper = fp (if signed then 0x4f000000u else 0x4f800000u)
        let fallback = if signed then select (bin BinOp.Eq x x) lower (fp 0u) else lower
        let bounded = select (bin BinOp.Ge x lower) x fallback
        let overflow = bin BinOp.Ge bounded upper
        let safe = select overflow (fp 0u) bounded
        if signed then select overflow (literal I32 0x7fffffffu) (unary I32 UnOp.FToI safe)
        else select overflow (uint 0xffffffffu) (unary U32 UnOp.FToU safe)
    let packHalf x =
        // D3D truncates toward zero, including finite overflow. Subnormals
        // have no hidden bit, so shift the full significand into units of 2^-24.
        let bits = cast U32 x
        let sign = mask (shr bits 16u) 0x8000u
        let mag = mask bits 0x7fffffffu
        let exp = shr mag 23u
        let shift = bin BinOp.Min (sub (uint 126u) exp) (uint 24u)
        let tiny = bin BinOp.LShr (either (mask mag 0x7fffffu) (uint 0x800000u)) shift
        let normal = bin BinOp.Min (sub (shr mag 13u) (uint 0x1c000u)) (uint 0x7bffu)
        let finite = select (bin BinOp.Lt exp (uint 113u)) tiny normal
        let special = select (bin BinOp.Eq mag (uint 0x7f800000u)) (uint 0x7c00u) (uint 0x7e00u)
        either sign (select (bin BinOp.Eq exp (uint 255u)) special finite)
    let unpackHalf x =
        let sign = shl (mask x 0x8000u) 16u
        let mag = mask x 0x7fffu
        let tiny = mul (unary F32 UnOp.UToF mag) (fp 0x33800000u)
        let bias = select (bin BinOp.Ge mag (uint 0x7c00u)) (uint 0x70000000u) (uint 0x38000000u)
        let expanded = add (shl mag 13u) bias
        either sign (select (bin BinOp.Lt mag (uint 0x400u)) (cast U32 tiny) expanded) |> cast F32
    let multiplyHigh signed x y =
        // Base-65536 partial products, accumulating carries before the next
        // cross product so that no intermediate overflows a DWORD.
        let lo z = mask z 0xffffu
        let hi z = shr z 16u
        let a,b,c,d = lo x,hi x,lo y,hi y
        let t = add (mul b c) (hi (mul a c))
        let u = add (mul a d) (lo t)
        let high = add (mul b d) (add (hi t) (hi u))
        if not signed then high else
        let correction v w = select (bin BinOp.Ge v (uint 0x80000000u)) w (uint 0u)
        sub (sub high (correction x y)) (correction y x)
    let countBits x =
        // Sum adjacent 1-, 2- and 4-bit fields, then sum the bytes.
        let p = sub x (mask (shr x 1u) 0x55555555u)
        let q = add (mask p 0x33333333u) (mask (shr p 2u) 0x33333333u)
        shr (mul (mask (add q (shr q 4u)) 0x0f0f0f0fu) (uint 0x01010101u)) 24u
    let reverseBits x =
        let swap v shift m = either (shl (mask v m) shift) (mask (shr v shift) m)
        let pairs = swap x 1u 0x55555555u
        let nibbles = swap (swap pairs 2u 0x33333333u) 4u 0x0f0f0f0fu
        let bytes = swap nibbles 8u 0x00ff00ffu
        either (shl bytes 16u) (shr bytes 16u)
    let firstBit opcode x =
        // firstbit_hi and firstbit_shi count *from* the MSB, not from bit 0.
        let bits =
            if opcode = 137 then bin BinOp.Xor x (sub (uint 0u) (shr x 31u)) else x
        let n =
            if opcode = 136 then
                // Isolate the lowest set bit and count all bits below it.
                countBits (sub (bin BinOp.And bits (sub (uint 0u) bits)) (uint 1u))
            else
                let mutable filled = bits
                for shift in [1u;2u;4u;8u;16u] do filled <- either filled (shr filled shift)
                countBits (unary U32 UnOp.BitNot filled)
        select (isZero bits) (uint 0xffffffffu) n
    let extractField signed width offset x =
        let w,o = count width,count offset
        if not signed then
            bin BinOp.And (bin BinOp.LShr x o) (sub (bin BinOp.Shl (uint 1u) w) (uint 1u))
        else
            // Clamp the top of the field to bit 31 and keep all IR shifts in
            // range even in the width=0 case, which must produce zero.
            let top = bin BinOp.Min (add w o) (uint 32u)
            let left = count (sub (uint 32u) top)
            let aligned = bin BinOp.Shl x left
            let right = count (add left o)
            let extended = bin BinOp.AShr (cast I32 aligned) (cast I32 right)
            select (isZero w) (literal I32 0u) extended
    let insertField width offset x y =
        let w,o = count width,count offset
        let field = bin BinOp.Shl (sub (bin BinOp.Shl (uint 1u) w) (uint 1u)) o
        either (bin BinOp.And (bin BinOp.Shl x o) field) (bin BinOp.And y (unary U32 UnOp.BitNot field))
    let lower opcode sat =
        let dual =
            match opcode with
            | 38 | 77 | 78 | 81 | 132 | 133 | 142 -> true
            | _ -> false
        let destination optional =
            let d = operand()
            if optional && d.File = Null then check d.Plain "invalid null destination"
            else validateDest d
            d
        let d = destination (dual && opcode <> 132 && opcode <> 133 && opcode <> 142)
        let second = if dual then destination (opcode <> 142) else d
        if dual then
            check (d.File <> second.File || d.Index <> second.Index ||
                   (opcode <> 142 && d.File <> Null && d.Mask &&& second.Mask = 0)) "conflicting destinations"
        let write (target:Operand) i x = put target.File target.Index i (if sat then saturate x else x)
        // Capture every active source component before publishing either
        // result. In particular, either destination may alias a swizzled source.
        let stage fetch store =
            let values = [for i in lanes (d.Mask ||| second.Mask) -> struct(i,fetch i)]
            for struct(i,x) in values do store i x
        let assign evaluate = stage evaluate (write d)
        let active (target:Operand) i = target.Mask &&& (1 <<< i) <> 0
        let a = operand()
        let map kind f = assign (fun i -> f (read kind a i))
        let one kind result op = map kind (unary result op)
        let pair kind f =
            let y = operand()
            assign (fun i -> f (read kind a i) (read kind y i))
        let two kind op =
            pair kind (fun a b ->
                let x = bin op a b
                if x.Kind = Bool then select x (uint 0xffffffffu) (uint 0u) else x)
        match opcode with
        | 0 -> two F32 BinOp.Add | 1 -> two U32 BinOp.And
        | 11 | 12 -> map F32 (derivative opcode)
        | 14 -> two F32 BinOp.Div
        | 15 | 16 | 17 ->
            let y = operand()
            let product i = mul (read F32 a i) (read F32 y i)
            let mutable sum = product 0
            for i in 1 .. opcode-14 do sum <- add sum (product i)
            assign (fun _ -> sum)
        | 24 -> two F32 BinOp.Eq | 25 -> one F32 F32 UnOp.Exp2 | 26 -> one F32 F32 UnOp.Fract
        | 27 | 28 -> map F32 (toInteger (opcode = 27))
        | 29 -> two F32 BinOp.Ge
        | 30 -> two I32 BinOp.Add | 32 -> two I32 BinOp.Eq | 33 -> two I32 BinOp.Ge | 34 -> two I32 BinOp.Lt
        | 35 | 50 | 82 ->
            let y,z = operand(),operand()
            let k = if opcode = 50 then F32 elif opcode = 35 then I32 else U32
            assign (fun i -> add (mul (read k a i) (read k y i)) (read k z i))
        | 36 -> two I32 BinOp.Max | 37 -> two I32 BinOp.Min
        | 38 | 78 | 81 | 132 | 133 ->
            let b = operand()
            let source r i = if opcode = 38 then cast U32 (read I32 r i) else read U32 r i
            stage (fun i -> struct(source a i,source b i)) (fun i struct(x,y) ->
                let first,last = active d i,active second i
                match opcode with
                | 38 | 81 ->
                    if first then write d i (multiplyHigh (opcode = 38) x y)
                    if last then write second i (mul x y)
                | 78 ->
                    // Select is eager. Protect Div and Rem themselves against 0.
                    let zero = isZero y
                    let divisor = select zero (uint 1u) y
                    let result op = select zero (uint 0xffffffffu) (bin op x divisor)
                    if first then write d i (result BinOp.Div)
                    if last then write second i (result BinOp.Rem)
                | 132 ->
                    let sum = add x y
                    if first then write d i sum
                    if last then write second i (flag (bin BinOp.Lt sum x))
                | _ ->
                    if first then write d i (sub x y)
                    if last then write second i (flag (bin BinOp.Lt x y)))
        | 39 -> two I32 BinOp.Ne | 40 -> one I32 I32 UnOp.Neg
        | 41 | 42 | 85 ->
            let op = if opcode = 42 then BinOp.AShr elif opcode = 41 then BinOp.Shl else BinOp.LShr
            pair U32 (fun x y ->
                let shift = count y
                if opcode = 42 then bin op (cast I32 x) (cast I32 shift) else bin op x shift)
        | 43 -> one I32 F32 UnOp.IToF | 47 -> one F32 F32 UnOp.Log2
        | 49 -> two F32 BinOp.Lt
        | 51 | 52 ->
            let op = if opcode = 51 then BinOp.Min else BinOp.Max
            pair F32 (fun x y ->
                // DXBC returns the numeric operand regardless of the NaN's position.
                select (bin BinOp.Ne x x) y (select (bin BinOp.Ne y y) x (bin op x y)))
        | 54 ->
            assign (fun i ->
                if not sat && a.Modifier = 0 && a.Width = 2 && (a.File = Temp || a.File = Input) then
                    get a.File a.Index (a.Channel i)
                else read F32 a i)
        | 55 | 142 ->
            let y,z = operand(),operand()
            let kind = if dual then U32 else F32
            stage (fun i -> struct(nonzero (read U32 a i),read kind y i,read kind z i)) (fun i struct(c,x,y) ->
                if active d i then write d i (if dual then select c y x else select c x y)
                if dual && active second i then write second i (select c x y))
        | 56 -> two F32 BinOp.Mul | 57 -> two F32 BinOp.Ne | 59 -> one U32 U32 UnOp.BitNot
        | 60 -> two U32 BinOp.Or | 64 -> one F32 F32 UnOp.Round | 65 -> one F32 F32 UnOp.Floor
        | 66 -> one F32 F32 UnOp.Ceil | 67 -> one F32 F32 UnOp.Trunc | 68 -> one F32 F32 UnOp.Rsqrt
        | 75 -> one F32 F32 UnOp.Sqrt
        | 77 ->
            stage (read F32 a) (fun i x ->
                if active d i then write d i (unary F32 UnOp.Sin x)
                if active second i then write second i (unary F32 UnOp.Cos x))
        | 79 -> two U32 BinOp.Lt | 80 -> two U32 BinOp.Ge
        | 83 -> two U32 BinOp.Max | 84 -> two U32 BinOp.Min
        | 86 -> one U32 F32 UnOp.UToF | 87 -> two U32 BinOp.Xor | 129 -> one F32 F32 UnOp.Rcp
        | 130 -> map F32 packHalf
        | 131 ->
            check (a.Modifier <= 1) "invalid half modifier"
            let raw = { a with Modifier=0 }
            assign (fun i ->
                let x = unpackHalf (read U32 raw i)
                if a.Modifier = 0 then x else unary F32 UnOp.Neg x)
        | 134 -> map U32 countBits
        | 135 | 136 | 137 -> map U32 (firstBit opcode)
        | 138 | 139 ->
            let b,c = operand(),operand()
            assign (fun i -> extractField (opcode = 139) (read U32 a i) (read U32 b i) (read U32 c i))
        | 140 ->
            let b,c,e = operand(),operand(),operand()
            assign (fun i -> insertField (read U32 a i) (read U32 b i) (read U32 c i) (read U32 e i))
        | 141 -> map U32 reverseBits
        // The IR derivative leaves the choice of quad row/column to the provider.
        | 122 | 123 | 124 | 125 -> reject "coarse/fine derivatives are not expressible in the IR"
        | _ -> reject (sprintf "unsupported opcode %d" opcode)
    lower
