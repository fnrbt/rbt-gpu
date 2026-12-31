module Rbt.Gpu.Metal.ObjcRuntime

// Pure-F# Objective-C runtime P/Invoke layer for macOS ARM64 & x64.
// Zero C, zero Objective-C .m files, zero MoltenVK.
//
// Important macOS ARM64 ABI rule:
//   objc_msgSend MUST be called through non-variadic P/Invoke signatures whose
//   exact parameter and return types match the target Objective-C method so
//   arguments pass in the proper AAPCS64 integer/FP/HFA registers.

#if !RBT
open System
open System.Runtime.InteropServices

let [<Literal>] private LibObjc = "/usr/lib/libobjc.A.dylib"

// --- Core runtime entry points ----------------------------------------------

[<DllImport(LibObjc, EntryPoint = "objc_getClass", CharSet = CharSet.Ansi)>]
extern nativeint objc_getClass(string name)

[<DllImport(LibObjc, EntryPoint = "sel_registerName", CharSet = CharSet.Ansi)>]
extern nativeint sel_registerName(string name)

[<DllImport(LibObjc, EntryPoint = "objc_autoreleasePoolPush")>]
extern nativeint objc_autoreleasePoolPush()

[<DllImport(LibObjc, EntryPoint = "objc_autoreleasePoolPop")>]
extern void objc_autoreleasePoolPop(nativeint pool)

// --- Metal & CoreGraphics value structs passed/returned by value ------------

[<Struct; StructLayout(LayoutKind.Sequential)>]
type MTLOrigin =
    val mutable X: unativeint
    val mutable Y: unativeint
    val mutable Z: unativeint
    new(x: uint64, y: uint64, z: uint64) = { X = unativeint x; Y = unativeint y; Z = unativeint z }

[<Struct; StructLayout(LayoutKind.Sequential)>]
type MTLSize =
    val mutable Width: unativeint
    val mutable Height: unativeint
    val mutable Depth: unativeint
    new(w: uint64, h: uint64, d: uint64) = { Width = unativeint w; Height = unativeint h; Depth = unativeint d }

[<Struct; StructLayout(LayoutKind.Sequential)>]
type MTLRegion =
    val mutable Origin: MTLOrigin
    val mutable Size: MTLSize
    new(x: uint64, y: uint64, z: uint64, w: uint64, h: uint64, d: uint64) =
        { Origin = MTLOrigin(x, y, z); Size = MTLSize(w, h, d) }

[<Struct; StructLayout(LayoutKind.Sequential)>]
type MTLClearColor =
    val mutable Red: double
    val mutable Green: double
    val mutable Blue: double
    val mutable Alpha: double
    new(r: double, g: double, b: double, a: double) = { Red = r; Green = g; Blue = b; Alpha = a }

[<Struct; StructLayout(LayoutKind.Sequential)>]
type MTLViewport =
    val mutable OriginX: double
    val mutable OriginY: double
    val mutable Width: double
    val mutable Height: double
    val mutable ZNear: double
    val mutable ZFar: double
    new(x: double, y: double, w: double, h: double, zn: double, zf: double) =
        { OriginX = x; OriginY = y; Width = w; Height = h; ZNear = zn; ZFar = zf }

[<Struct; StructLayout(LayoutKind.Sequential)>]
type MTLScissorRect =
    val mutable X: unativeint
    val mutable Y: unativeint
    val mutable Width: unativeint
    val mutable Height: unativeint
    new(x: uint64, y: uint64, w: uint64, h: uint64) =
        { X = unativeint x; Y = unativeint y; Width = unativeint w; Height = unativeint h }

[<Struct; StructLayout(LayoutKind.Sequential)>]
type CGSize =
    val mutable Width: double
    val mutable Height: double
    new(w: double, h: double) = { Width = w; Height = h }

[<Struct; StructLayout(LayoutKind.Sequential)>]
type NSRange =
    val mutable Location: unativeint
    val mutable Length: unativeint
    new(loc: uint64, len: uint64) = { Location = unativeint loc; Length = unativeint len }

// --- Strongly-typed objc_msgSend P/Invoke overloads -------------------------

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr(nativeint receiver, nativeint sel)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_IntPtr(nativeint receiver, nativeint sel, nativeint a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_IntPtr_IntPtr(nativeint receiver, nativeint sel, nativeint a0, nativeint a1)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_IntPtr_IntPtr_OutPtr(nativeint receiver, nativeint sel, nativeint a0, nativeint a1, nativeint& outErr)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_IntPtr_OutPtr(nativeint receiver, nativeint sel, nativeint a0, nativeint& outErr)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_NUInt(nativeint receiver, nativeint sel, unativeint a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_NUInt_NUInt(nativeint receiver, nativeint sel, unativeint a0, unativeint a1)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_NUInt_NUInt_NUInt_Byte(nativeint receiver, nativeint sel, unativeint a0, unativeint a1, unativeint a2, byte a3)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern nativeint msgSend_IntPtr_NUInt_NUInt_NSRange_NSRange(nativeint receiver, nativeint sel, unativeint pixelFmt, unativeint texType, NSRange levels, NSRange slices)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern unativeint msgSend_NUInt(nativeint receiver, nativeint sel)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern byte msgSend_Bool(nativeint receiver, nativeint sel)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern byte msgSend_Bool_IntPtr(nativeint receiver, nativeint sel, nativeint a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void(nativeint receiver, nativeint sel)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_IntPtr(nativeint receiver, nativeint sel, nativeint a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_NUInt(nativeint receiver, nativeint sel, unativeint a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_UInt32(nativeint receiver, nativeint sel, uint32 a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_UInt32_UInt32(nativeint receiver, nativeint sel, uint32 a0, uint32 a1)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_Byte(nativeint receiver, nativeint sel, byte a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_Float(nativeint receiver, nativeint sel, float32 a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_Float_Float_Float(nativeint receiver, nativeint sel, float32 a0, float32 a1, float32 a2)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_Float_Float_Float_Float(nativeint receiver, nativeint sel, float32 a0, float32 a1, float32 a2, float32 a3)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_Double(nativeint receiver, nativeint sel, double a0)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_ClearColor(nativeint receiver, nativeint sel, MTLClearColor c)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_Viewport(nativeint receiver, nativeint sel, MTLViewport vp)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_ScissorRect(nativeint receiver, nativeint sel, MTLScissorRect sr)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_CGSize(nativeint receiver, nativeint sel, CGSize sz)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_IntPtr_NUInt(nativeint receiver, nativeint sel, nativeint a0, unativeint a1)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_IntPtr_NUInt_NUInt(nativeint receiver, nativeint sel, nativeint a0, unativeint a1, unativeint a2)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_Region_NUInt_NUInt_IntPtr_NUInt_NUInt(
    nativeint receiver, nativeint sel,
    MTLRegion region, unativeint mipLevel, unativeint slice,
    nativeint pixelBytes, unativeint bytesPerRow, unativeint bytesPerImage)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_Void_IntPtr_NUInt_NUInt_Region_NUInt_NUInt(
    nativeint receiver, nativeint sel,
    nativeint dstBytes, unativeint bytesPerRow, unativeint bytesPerImage,
    MTLRegion region, unativeint mipLevel, unativeint slice)

// Draw / indexed draw / compute dispatch / blit signatures
[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_DrawPrimitives(
    nativeint receiver, nativeint sel,
    unativeint primType, unativeint vertexStart, unativeint vertexCount,
    unativeint instanceCount, unativeint baseInstance)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_DrawIndexedPrimitives(
    nativeint receiver, nativeint sel,
    unativeint primType, unativeint indexCount, unativeint indexType,
    nativeint indexBuffer, unativeint indexBufferOffset,
    unativeint instanceCount, nativeint baseVertex, unativeint baseInstance)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_DispatchThreadgroups(
    nativeint receiver, nativeint sel,
    MTLSize threadgroupsPerGrid, MTLSize threadsPerThreadgroup)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_BlitBufToBuf(
    nativeint receiver, nativeint sel,
    nativeint srcBuf, unativeint srcOff,
    nativeint dstBuf, unativeint dstOff, unativeint size)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_BlitBufToTex(
    nativeint receiver, nativeint sel,
    nativeint srcBuf, unativeint srcOff, unativeint srcBytesPerRow, unativeint srcBytesPerImage,
    MTLSize srcSize, nativeint dstTex, unativeint dstSlice, unativeint dstLevel, MTLOrigin dstOrigin)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_BlitTexToBuf(
    nativeint receiver, nativeint sel,
    nativeint srcTex, unativeint srcSlice, unativeint srcLevel, MTLOrigin srcOrigin, MTLSize srcSize,
    nativeint dstBuf, unativeint dstOff, unativeint dstBytesPerRow, unativeint dstBytesPerImage)

[<DllImport(LibObjc, EntryPoint = "objc_msgSend")>]
extern void msgSend_BlitTexToTex(
    nativeint receiver, nativeint sel,
    nativeint srcTex, unativeint srcSlice, unativeint srcLevel, MTLOrigin srcOrigin, MTLSize srcSize,
    nativeint dstTex, unativeint dstSlice, unativeint dstLevel, MTLOrigin dstOrigin)

// --- Framework loading & Foundation helpers ---------------------------------

let mutable private frameworksLoaded = false
let private loadLock = obj()

let ensureFrameworksLoaded () =
    if not frameworksLoaded then
        lock loadLock (fun () ->
            if not frameworksLoaded then
                let mutable h = 0n
                NativeLibrary.TryLoad("/System/Library/Frameworks/Foundation.framework/Foundation", &h) |> ignore
                NativeLibrary.TryLoad("/System/Library/Frameworks/Metal.framework/Metal", &h) |> ignore
                NativeLibrary.TryLoad("/System/Library/Frameworks/QuartzCore.framework/QuartzCore", &h) |> ignore
                frameworksLoaded <- true)

let private selRetain = lazy (sel_registerName("retain"))
let private selRelease = lazy (sel_registerName("release"))
let private selAlloc = lazy (sel_registerName("alloc"))
let private selInit = lazy (sel_registerName("init"))
let private selStringWithUTF8 = lazy (sel_registerName("stringWithUTF8String:"))
let private selUTF8String = lazy (sel_registerName("UTF8String"))
let private selLocalizedDescription = lazy (sel_registerName("localizedDescription"))
let private clsNSString = lazy (ensureFrameworksLoaded (); objc_getClass("NSString"))

let retain (objPtr: nativeint) : nativeint =
    if objPtr <> 0n then msgSend_IntPtr(objPtr, selRetain.Value) else 0n

let release (objPtr: nativeint) : unit =
    if objPtr <> 0n then msgSend_Void(objPtr, selRelease.Value)

let allocInit (clsName: string) : nativeint =
    ensureFrameworksLoaded ()
    let cls = objc_getClass(clsName)
    if cls = 0n then failwithf "ObjcRuntime: class '%s' not found" clsName
    let inst = msgSend_IntPtr(cls, selAlloc.Value)
    msgSend_IntPtr(inst, selInit.Value)

let inline withAutoreleasePool (f: unit -> 'T) : 'T =
    let pool = objc_autoreleasePoolPush()
    try f ()
    finally objc_autoreleasePoolPop(pool)

let nsString (s: string) : nativeint =
    let utf8 = System.Text.Encoding.UTF8.GetBytes(s + "\u0000")
    let h = GCHandle.Alloc(utf8, GCHandleType.Pinned)
    try
        msgSend_IntPtr_IntPtr(clsNSString.Value, selStringWithUTF8.Value, h.AddrOfPinnedObject())
    finally
        h.Free()

let fromNSString (nsStr: nativeint) : string =
    if nsStr = 0n then ""
    else
        let cstr = msgSend_IntPtr(nsStr, selUTF8String.Value)
        if cstr = 0n then ""
        else Marshal.PtrToStringUTF8(cstr)

let nsErrorDescription (err: nativeint) : string =
    if err = 0n then "unknown Metal error"
    else
        let desc = msgSend_IntPtr(err, selLocalizedDescription.Value)
        fromNSString desc
#endif
