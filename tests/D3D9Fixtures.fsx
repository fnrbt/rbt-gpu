open System

// vs2, vs3, ps2 and ps3 are unmodified output of vkd3d-compiler 1.17, entry point main:
//   vkd3d-compiler -x hlsl -b d3dbc -p PROFILE
// with PROFILE vs_2_0 or vs_3_0 for vs.hlsl, and ps_2_0 or ps_3_0 for ps.hlsl.

// vs.hlsl:
//
// struct VS_INPUT
// {
//     float4 position : POSITION0;
//     float4 uv : TEXCOORD0;
// };
//
// struct VS_OUTPUT
// {
//     float4 position : POSITION0;
//     float4 uv : TEXCOORD0;
// };
//
// VS_OUTPUT main(VS_INPUT input)
// {
//     VS_OUTPUT output;
//     output.position = input.position;
//     output.uv = input.uv;
//     return output;
// }

/// -p vs_2_0
let vs2 = Convert.FromBase64String "AAL+//7/DQBDVEFCHAAAABwAAAAAAv7/AAAAABwAAAAAAAAAAAAAAHZrZDNkLXNoYWRlciAxLjE3AKurHwAAAgAAAIAAAA+QHwAAAgUAAIABAA+QAQAAAgAAD4AAAOSQAQAAAgEAD4ABAOSQAQAAAgAAD8AAAOSAAQAAAgAAD+ABAOSA//8AAA=="
/// -p vs_3_0
let vs3 = Convert.FromBase64String "AAP+//7/DQBDVEFCHAAAABwAAAAAA/7/AAAAABwAAAAAAAAAAAAAAHZrZDNkLXNoYWRlciAxLjE3AKurHwAAAgAAAIAAAA+QHwAAAgUAAIABAA+QHwAAAgAAAIAAAA/gHwAAAgUAAIABAA/gAQAAAgAAD4AAAOSQAQAAAgEAD4ABAOSQAQAAAgAAD+AAAOSAAQAAAgEAD+ABAOSA//8AAA=="

// ps.hlsl:
//
// sampler2D tex : register(s0);
// float4 tint : register(c0);
//
// float4 main(float4 uv : TEXCOORD0) : COLOR0
// {
//     return tex2D(tex, uv.xy) * tint;
// }

/// -p ps_2_0
let ps2 = Convert.FromBase64String "AAL///7/IgBDVEFCHAAAAHAAAAAAAv//AgAAABwAAAAAAAAAAAAAAEQAAAADAAAAAQAAAEgAAAAAAAAAWAAAAAIAAAABAAAAYAAAAAAAAAB0ZXgABAAMAAEAAQABAAAAAQAAAHRpbnQAq6urAQADAAEABAABAAAAAQAAAHZrZDNkLXNoYWRlciAxLjE3AKurHwAAAgAAAIAAAA+wHwAAAgAAAJAACA+gAQAAAgAAD4AAAOSwQgAAAwAAD4AAAASAAAjkoAEAAAIBAA+AAADkoAUAAAMAAA+AAADkgAEA5IABAAACAAgPgAAA5ID//wAA"
/// -p ps_3_0
let ps3 = Convert.FromBase64String "AAP///7/IgBDVEFCHAAAAHAAAAAAA///AgAAABwAAAAAAAAAAAAAAEQAAAADAAAAAQAAAEgAAAAAAAAAWAAAAAIAAAABAAAAYAAAAAAAAAB0ZXgABAAMAAEAAQABAAAAAQAAAHRpbnQAq6urAQADAAEABAABAAAAAQAAAHZrZDNkLXNoYWRlciAxLjE3AKurHwAAAgUAAIAAAA+QHwAAAgAAAJAACA+gAQAAAgAAD4AAAOSQQgAAAwAAD4AAAASAAAjkoAEAAAIBAA+AAADkoAUAAAMAAA+AAADkgAEA5IABAAACAAgPgAAA5ID//wAA"

// The predication pair is hand-assembled for this test; no compiler produced it.
let private tokens (words:uint32[]) = words |> Array.collect (fun word -> BitConverter.GetBytes word)

/// Predicated writes make o1.x 1 at the right corners and o1.y 1 at the left
/// ones, and keep the 0 written before at the others. With the quad's corners at
/// x = -1 and 1 they interpolate to u and 1-u.
let vsPredicated =
    tokens [|
        0xfffe0300u
        0x0200001fu; 0x80000000u; 0x900f0000u                           // dcl_position v0
        0x0200001fu; 0x80000005u; 0x900f0001u                           // dcl_texcoord v1
        0x0200001fu; 0x80000000u; 0xe00f0000u                           // dcl_position o0
        0x0200001fu; 0x80000005u; 0xe00f0001u                           // dcl_texcoord o1
        0x05000051u; 0xa00f0000u                                        // def c0, 0, 1, 0.25, 0.5
        0x00000000u; 0x3f800000u; 0x3e800000u; 0x3f000000u
        0x02000001u; 0xe00f0000u; 0x90e40000u                           // mov o0, v0
        0x02000001u; 0xe00f0001u; 0xa0e00000u                           // mov o1, c0.xxzw
        0x0301005eu; 0xb0011000u; 0x90000000u; 0xa0000000u              // setp_gt p0.x, v0.x, c0.x
        0x13000001u; 0xe0010001u; 0xb0001000u; 0xa0550000u              // (p0.x) mov o1.x, c0.y
        0x13000001u; 0xe0020001u; 0xbd001000u; 0xa0550000u              // (!p0.x) mov o1.y, c0.y
        0x0000ffffu |]

/// With v0 = (u, 1-u, 0.25, 0.5): p0 = (u >= 0.25, u <= 0.75, false, true).
let psPredicated =
    tokens [|
        0xffff0300u
        0x0200001fu; 0x80000005u; 0x900f0000u                           // dcl_texcoord v0
        0x05000051u; 0xa00f0000u                                        // def c0, 0.25, 0.25, 0.5, 0.25
        0x3e800000u; 0x3e800000u; 0x3f000000u; 0x3e800000u
        0x05000051u; 0xa00f0001u                                        // def c1, 0.2, 0.4, 0.6, 0.8
        0x3e4ccccdu; 0x3ecccccdu; 0x3f19999au; 0x3f4ccccdu
        0x05000051u; 0xa00f0002u                                        // def c2, 1, 0, 0, 1
        0x3f800000u; 0x00000000u; 0x00000000u; 0x3f800000u
        0x0303005eu; 0xb00f1000u; 0x90e40000u; 0xa0e40000u              // setp_ge p0, v0, c0
        0x02000001u; 0x800f0000u; 0xa0e40001u                           // mov r0, c1
        0x13000001u; 0x800f0000u; 0xb0e41000u; 0xa0e40002u              // (p0) mov r0, c2
        0x13000001u; 0x80060000u; 0xbd001000u; 0x80d80000u              // (!p0.x) mov r0.yz, r0.xzyw
        0x02000001u; 0x800f0800u; 0x80e40000u                           // mov oC0, r0
        0x13000001u; 0x80080800u; 0xb0551000u; 0xa0550001u              // (p0.y) mov oC0.w, c1.y
        0x0000ffffu |]

// The texldd and texldb shaders are hand-assembled too. They sample a 2x1 texture at
// u = 0.375 and pack one LOD per channel, through the red channel of s0. Gradients
// are chosen so that swapping width and height, or replacing the length of a
// gradient by its larger component, changes a channel.

/// ps_3_0, with c0.zz = (0, 0) and c1 = (0.9, 0, 0.45, 0). Larger gradient in texels:
/// 0, 1.8, 0.9 and length(0.9, 0.9).
let psTexldd =
    tokens [|
        0xffff0300u
        0x0200001fu; 0x90000000u; 0xa00f0800u                           // dcl_2d s0
        0x05000051u; 0xa00f0000u                                        // def c0, 0.375, 0.5, 0, 0
        0x3ec00000u; 0x3f000000u; 0x00000000u; 0x00000000u
        0x05000051u; 0xa00f0001u                                        // def c1, 0.9, 0, 0.45, 0
        0x3f666666u; 0x00000000u; 0x3ee66666u; 0x00000000u
        0x0500005du; 0x80010000u; 0xa0e40000u; 0xa0000800u; 0xa0aa0000u; 0xa0aa0000u // texldd r0.x, c0, s0.x, c0.z, c0.z
        0x0500005du; 0x80020000u; 0xa0e40000u; 0xa0000800u; 0xa0e40001u; 0xa0aa0000u // texldd r0.y, c0, s0.x, c1, c0.z
        0x0500005du; 0x80040000u; 0xa0e40000u; 0xa0000800u; 0xa0aa0000u; 0xa0e10001u // texldd r0.z, c0, s0.x, c0.z, c1.yxzw
        0x0500005du; 0x80080000u; 0xa0e40000u; 0xa0000800u; 0xa0020001u; 0xa0aa0000u // texldd r0.w, c0, s0.x, c1.zxxx, c0.z
        0x02000001u; 0x800f0800u; 0x80e40000u                           // mov oC0, r0
        0x0000ffffu |]

/// The same constants in dynamic control flow. Larger gradient in texels:
/// left 1.8, 0.9, 0.9 (on both axes) and length(0.9, 0.9); right 0.9, 1.8, 1.8 and 0.
let psTexlddFlow =
    tokens [|
        0xffff0300u
        0x0200001fu; 0x80000005u; 0x900f0000u                           // dcl_texcoord v0
        0x0200001fu; 0x90000000u; 0xa00f0800u                           // dcl_2d s0
        0x05000051u; 0xa00f0000u                                        // def c0, 0.375, 0.5, 0, 0
        0x3ec00000u; 0x3f000000u; 0x00000000u; 0x00000000u
        0x05000051u; 0xa00f0001u                                        // def c1, 0.9, 0, 0.45, 0
        0x3f666666u; 0x00000000u; 0x3ee66666u; 0x00000000u
        0x02040029u; 0x90000000u; 0xa0550000u                           // if_lt v0.x, c0.y
        0x0500005du; 0x80010000u; 0xa0e40000u; 0xa0000800u; 0xa0aa0000u; 0xa0e40001u // texldd r0.x, c0, s0.x, c0.z, c1
        0x0500005du; 0x80020000u; 0xa0e40000u; 0xa0000800u; 0xa0e10001u; 0xa0aa0000u // texldd r0.y, c0, s0.x, c1.yxzw, c0.z
        0x0500005du; 0x80040000u; 0xa0e40000u; 0xa0000800u; 0xa0560001u; 0xa0e10001u // texldd r0.z, c0, s0.x, c1.zyyy, c1.yxzw
        0x0500005du; 0x80080000u; 0xa0e40000u; 0xa0000800u; 0xa0aa0000u; 0xa0020001u // texldd r0.w, c0, s0.x, c0.z, c1.zxxx
        0x0000002au                                                     // else
        0x0500005du; 0x80010000u; 0xa0e40000u; 0xa0000800u; 0xa0560001u; 0xa0aa0000u // texldd r0.x, c0, s0.x, c1.zyyy, c0.z
        0x0500005du; 0x80020000u; 0xa0e40000u; 0xa0000800u; 0xa0e10001u; 0xa0e40001u // texldd r0.y, c0, s0.x, c1.yxzw, c1
        0x0500005du; 0x80040000u; 0xa0e40000u; 0xa0000800u; 0xa1e40001u; 0xa0aa0000u // texldd r0.z, c0, s0.x, -c1, c0.z
        0x0500005du; 0x80080000u; 0xa0e40000u; 0xa0000800u; 0xa0aa0000u; 0xa0aa0000u // texldd r0.w, c0, s0.x, c0.z, c0.z
        0x0000002bu                                                     // endif
        0x02000001u; 0x800f0800u; 0x80e40000u                           // mov oC0, r0
        0x0000ffffu |]

/// On a 16 pixel quad v = 2*v0.y moves 0.125 texel per pixel, which is LOD -3 before
/// the biases -6, 6, 2.5 and 4.
let psTexldb =
    tokens [|
        0xffff0300u
        0x0200001fu; 0x80000005u; 0x900f0000u                           // dcl_texcoord v0
        0x0200001fu; 0x90000000u; 0xa00f0800u                           // dcl_2d s0
        0x05000051u; 0xa00f0000u                                        // def c0, 0.375, 0, -6, 6
        0x3ec00000u; 0x00000000u; 0xc0c00000u; 0x40c00000u
        0x05000051u; 0xa00f0001u                                        // def c1, 0.375, 0, 2.5, 4
        0x3ec00000u; 0x00000000u; 0x40200000u; 0x40800000u
        0x02000001u; 0x800f0001u; 0xa0e40000u                           // mov r1, c0
        0x02000001u; 0x800f0002u; 0xa0e40001u                           // mov r2, c1
        0x03000002u; 0x80020001u; 0x90550000u; 0x90550000u              // add r1.y, v0.y, v0.y
        0x03000002u; 0x80020002u; 0x90550000u; 0x90550000u              // add r2.y, v0.y, v0.y
        0x03020042u; 0x80010000u; 0x80a40001u; 0xa0000800u              // texldb r0.x, r1.xyzz, s0.x
        0x03020042u; 0x80020000u; 0x80e40001u; 0xa0000800u              // texldb r0.y, r1, s0.x
        0x03020042u; 0x80040000u; 0x80a40002u; 0xa0000800u              // texldb r0.z, r2.xyzz, s0.x
        0x03020042u; 0x80080000u; 0x80e40002u; 0xa0000800u              // texldb r0.w, r2, s0.x
        0x02000001u; 0x800f0800u; 0x80e40000u                           // mov oC0, r0
        0x0000ffffu |]

/// Red: no gradient with bias 15. Green: v = 2*v0.x with bias 4. Blue: 0.125 texel on
/// each axis with bias 2.8, which adding up the axes would minify. Alpha: like green,
/// but only written on the left half and 1 otherwise.
let psTexldbPredicated =
    tokens [|
        0xffff0300u
        0x0200001fu; 0x80000005u; 0x900f0000u                           // dcl_texcoord v0
        0x0200001fu; 0x90000000u; 0xa00f0800u                           // dcl_2d s0
        0x05000051u; 0xa00f0000u                                        // def c0, 0.375, 0.5, 15, 1
        0x3ec00000u; 0x3f000000u; 0x41700000u; 0x3f800000u
        0x05000051u; 0xa00f0001u                                        // def c1, 0.375, 0, 2.8, 4
        0x3ec00000u; 0x00000000u; 0x40333333u; 0x40800000u
        0x02000001u; 0x800f0001u; 0xa0e40000u                           // mov r1, c0
        0x02000001u; 0x800f0002u; 0xa0e40001u                           // mov r2, c1
        0x02000001u; 0x800f0003u; 0xa0e40001u                           // mov r3, c1
        0x03000002u; 0x80020002u; 0x90000000u; 0x90000000u              // add r2.y, v0.x, v0.x
        0x03000002u; 0x80020003u; 0x90550000u; 0x90550000u              // add r3.y, v0.y, v0.y
        0x03000002u; 0x80020003u; 0x80550003u; 0x80550002u              // add r3.y, r3.y, r2.y
        0x0304005eu; 0xb0011000u; 0x90000000u; 0xa0550000u              // setp_lt p0.x, v0.x, c0.y
        0x02000001u; 0x800f0000u; 0xa0ff0000u                           // mov r0, c0.w
        0x03020042u; 0x80010000u; 0x80a40001u; 0xa0000800u              // texldb r0.x, r1.xyzz, s0.x
        0x03020042u; 0x80020000u; 0x80e40002u; 0xa0000800u              // texldb r0.y, r2, s0.x
        0x03020042u; 0x80040000u; 0x80a40003u; 0xa0000800u              // texldb r0.z, r3.xyzz, s0.x
        0x14020042u; 0x80080000u; 0xb0001000u; 0x80e40002u; 0xa0000800u // (p0.x) texldb r0.w, r2, s0.x
        0x02000001u; 0x800f0800u; 0x80e40000u                           // mov oC0, r0
        0x0000ffffu |]

// The vsWine* and psWine* blobs are unmodified D3DXAssembleShader output of Wine 9's
// builtin d3dx9_36.

/// vs_3_0
/// dcl_position v0; dcl_texcoord v1; dcl_position o0; dcl_texcoord o1
/// def c0, 0.5, 1, 0, 0
/// mov o0, v0
/// mov r0, v1
/// setp_ge p0.x, v1.x, c0.x
/// if p0.x
///   mov r0.z, c0.y
/// else
///   mov r0.z, c0.z
/// endif
/// mov o1, r0
let vsWinePredicate = Convert.FromBase64String "AAP+/x8AAAIAAACAAAAPkB8AAAIFAACAAQAPkB8AAAIAAACAAAAP4B8AAAIFAACAAQAP4FEAAAUAAA+gAAAAPwAAgD8AAAAAAAAAAAEAAAIAAA/gAADkkAEAAAIAAA+AAQDkkF4AAwMAEAGwAQAAkAAAAKAoAAABABAAsAEAAAIAAASAAABVoCoAAAABAAACAAAEgAAAqqArAAAAAQAAAgEAD+AAAOSA//8AAA=="

/// ps_3_0
/// dcl_texcoord v0
/// def c0, 0.5, 0, 0, 0; def c1, 1, 0, 0, 1; def c2, 0, 1, 0, 1; def c3, 0, 0, 0, 1
/// mov r0, c3
/// setp_gt p0.x, v0.z, c0.x
/// (p0.x) mov r0, c1
/// (!p0.x) mov r0, c2
/// mov oC0, r0
let psWinePredicate = Convert.FromBase64String "AAP//x8AAAIFAACAAAAPkFEAAAUAAA+gAAAAPwAAAAAAAAAAAAAAAFEAAAUBAA+gAACAPwAAAAAAAAAAAACAP1EAAAUCAA+gAAAAAAAAgD8AAAAAAACAP1EAAAUDAA+gAAAAAAAAAAAAAAAAAACAPwEAAAIAAA+AAwDkoF4AAQMAEAGwAACqkAAAAKABAAATAAAPgAAQALABAOSgAQAAEwAAD4AAEAC9AgDkoAEAAAIACA+AAADkgP//AAA="

/// vs_3_0
/// dcl_position v0; dcl_texcoord v1; dcl_position o0; dcl_texcoord o1
/// mov o0, v0
/// call l2
/// ret
/// label l2
/// mov o1, v1
/// ret
let vsWineCall = Convert.FromBase64String "AAP+/x8AAAIAAACAAAAPkB8AAAIFAACAAQAPkB8AAAIAAACAAAAP4B8AAAIFAACAAQAP4AEAAAIAAA/gAADkkBkAAAECEOSgHAAAAB4AAAECEOSgAQAAAgEAD+ABAOSQHAAAAP//AAA="

/// ps_3_0
/// dcl_texcoord v0
/// def c0, 0.5, 0, 0, 0; def c1, 1, 0, 0, 1; def c2, 0, 1, 0, 1
/// mov r0, c1
/// setp_gt p0.x, v0.x, c0.x
/// callnz l0, !p0.x
/// mov oC0, r0
/// ret
/// label l0
/// call l1
/// ret
/// label l1
/// mov r0, c2
/// ret
let psWineCall = Convert.FromBase64String "AAP//x8AAAIFAACAAAAPkFEAAAUAAA+gAAAAPwAAAAAAAAAAAAAAAFEAAAUBAA+gAACAPwAAAAAAAAAAAACAP1EAAAUCAA+gAAAAAAAAgD8AAAAAAACAPwEAAAIAAA+AAQDkoF4AAQMAEAGwAAAAkAAAAKAaAAACABDkoAAQAL0BAAACAAgPgAAA5IAcAAAAHgAAAQAQ5KAZAAABARDkoBwAAAAeAAABARDkoAEAAAIAAA+AAgDkoBwAAAD//wAA"

/// vs_3_0
/// dcl_position v0; dcl_texcoord0 v1; dcl_position o0; dcl_texcoord0 o4.xy; dcl_texcoord1 o4.zw
/// def c0, 0, 1, 0.5, 0
/// mov o0, v0
/// mov o4.x, v1.x
/// mov o4.yzw, c0.yyyx
let vsWinePacked = Convert.FromBase64String "AAP+/x8AAAIAAACAAAAPkB8AAAIFAACAAQAPkB8AAAIAAACAAAAP4B8AAAIFAACABAAD4B8AAAIFAAGABAAM4FEAAAUAAA+gAAAAAAAAgD8AAAA/AAAAAAEAAAIAAA/gAADkkAEAAAIEAAHgAQAAkAEAAAIEAA7gAAAVoP//AAA="

/// ps_3_0
/// dcl_texcoord1 v2.zw; dcl_texcoord0 v2.xy
/// def c0, 0.5, 0, 0, 0
/// add r0.x, v2.x, -c0.x
/// cmp r0.xy, r0.x, v2.zwzw, v2.wywy
/// mov r0.zw, v2.wzwz
/// mov oC0, r0
let psWinePacked = Convert.FromBase64String "AAP//x8AAAIFAAGAAgAMkB8AAAIFAACAAgADkFEAAAUAAA+gAAAAPwAAAAAAAAAAAAAAAAIAAAMAAAGAAgAAkAAAAKFYAAAEAAADgAAAAIACAO6QAgB3kAEAAAIAAAyAAgC7kAEAAAIACA+AAADkgP//AAA="
