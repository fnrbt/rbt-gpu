module internal Rbt.Gpu.Vulkan.VkNative

// Pure-F# P/Invoke bindings for Vulkan 1.0 core over libvulkan.so.1 (x86_64 Linux ABI).

open System
open System.Runtime.InteropServices

[<Literal>]
let LibVulkan = "libvulkan.so.1"

// --- Constants & sTypes -----------------------------------------------------

let VK_SUCCESS = 0
let VK_TIMEOUT = 2
let VK_TRUE = 1u
let VK_FALSE = 0u
let VK_WHOLE_SIZE = 0xFFFFFFFFFFFFFFFFUL
let VK_QUEUE_FAMILY_IGNORED = 0xFFFFFFFFu

let VK_STRUCTURE_TYPE_APPLICATION_INFO = 0u
let VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1u
let VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2u
let VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3u
let VK_STRUCTURE_TYPE_SUBMIT_INFO = 4u
let VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5u
let VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8u
let VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12u
let VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO = 14u
let VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO = 15u
let VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16u
let VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18u
let VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO = 19u
let VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO = 20u
let VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO = 22u
let VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO = 23u
let VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO = 24u
let VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO = 25u
let VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO = 26u
let VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO = 27u
let VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO = 28u
let VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29u
let VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30u
let VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO = 31u
let VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32u
let VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33u
let VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34u
let VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35u
let VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO = 37u
let VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO = 38u
let VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39u
let VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40u
let VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42u
let VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO = 43u
let VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER = 45u
let VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46u

// Physical device types
let VK_PHYSICAL_DEVICE_TYPE_OTHER = 0u
let VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1u
let VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2u
let VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3u
let VK_PHYSICAL_DEVICE_TYPE_CPU = 4u

// Queue flags
let VK_QUEUE_GRAPHICS_BIT = 1u
let VK_QUEUE_COMPUTE_BIT = 2u
let VK_QUEUE_TRANSFER_BIT = 4u

// Memory property flags
let VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 1u
let VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 2u
let VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 4u

// Buffer usage flags
let VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1u
let VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2u
let VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x10u
let VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20u
let VK_BUFFER_USAGE_INDEX_BUFFER_BIT = 0x40u
let VK_BUFFER_USAGE_VERTEX_BUFFER_BIT = 0x80u
let VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT = 0x100u

// Image usage flags
let VK_IMAGE_USAGE_TRANSFER_SRC_BIT = 0x1u
let VK_IMAGE_USAGE_TRANSFER_DST_BIT = 0x2u
let VK_IMAGE_USAGE_SAMPLED_BIT = 0x4u
let VK_IMAGE_USAGE_STORAGE_BIT = 0x8u
let VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT = 0x10u
let VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT = 0x20u

// Image create flags
let VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT = 0x10u

// Image layouts
let VK_IMAGE_LAYOUT_UNDEFINED = 0u
let VK_IMAGE_LAYOUT_GENERAL = 1u
let VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL = 2u
let VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL = 3u
let VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL = 5u
let VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL = 6u
let VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL = 7u

// Image aspect flags
let VK_IMAGE_ASPECT_COLOR_BIT = 1u
let VK_IMAGE_ASPECT_DEPTH_BIT = 2u
let VK_IMAGE_ASPECT_STENCIL_BIT = 4u

// Formats
let VK_FORMAT_R8_UNORM = 9u
let VK_FORMAT_R8G8_UNORM = 16u
let VK_FORMAT_R8G8B8A8_UNORM = 37u
let VK_FORMAT_R8G8B8A8_SRGB = 43u
let VK_FORMAT_B8G8R8A8_UNORM = 44u
let VK_FORMAT_B8G8R8A8_SRGB = 50u
let VK_FORMAT_R16G16B16A16_SFLOAT = 97u
let VK_FORMAT_R32_UINT = 98u
let VK_FORMAT_R32_SINT = 99u
let VK_FORMAT_R32_SFLOAT = 100u
let VK_FORMAT_R32G32_UINT = 101u
let VK_FORMAT_R32G32_SINT = 102u
let VK_FORMAT_R32G32_SFLOAT = 103u
let VK_FORMAT_R32G32B32_UINT = 104u
let VK_FORMAT_R32G32B32_SINT = 105u
let VK_FORMAT_R32G32B32_SFLOAT = 106u
let VK_FORMAT_R32G32B32A32_UINT = 107u
let VK_FORMAT_R32G32B32A32_SINT = 108u
let VK_FORMAT_R32G32B32A32_SFLOAT = 109u
let VK_FORMAT_D16_UNORM = 124u
let VK_FORMAT_D32_SFLOAT = 126u
let VK_FORMAT_D24_UNORM_S8_UINT = 129u

// Shader stages
let VK_SHADER_STAGE_VERTEX_BIT = 0x1u
let VK_SHADER_STAGE_FRAGMENT_BIT = 0x10u
let VK_SHADER_STAGE_COMPUTE_BIT = 0x20u

// Descriptor types
let VK_DESCRIPTOR_TYPE_SAMPLER = 0u
let VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER = 1u
let VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE = 2u
let VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3u
let VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6u
let VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7u

// Pipeline bind points
let VK_PIPELINE_BIND_POINT_GRAPHICS = 0u
let VK_PIPELINE_BIND_POINT_COMPUTE = 1u

// Pipeline stage flags
let VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT = 0x1u
let VK_PIPELINE_STAGE_VERTEX_SHADER_BIT = 0x8u
let VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT = 0x80u
let VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT = 0x100u
let VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT = 0x200u
let VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT = 0x400u
let VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800u
let VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000u
let VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x2000u
let VK_PIPELINE_STAGE_ALL_COMMANDS_BIT = 0x10000u

// Access flags
let VK_ACCESS_SHADER_READ_BIT = 0x20u
let VK_ACCESS_SHADER_WRITE_BIT = 0x40u
let VK_ACCESS_COLOR_ATTACHMENT_READ_BIT = 0x80u
let VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT = 0x100u
let VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT = 0x200u
let VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT = 0x400u
let VK_ACCESS_TRANSFER_READ_BIT = 0x800u
let VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000u

// Dynamic states
let VK_DYNAMIC_STATE_VIEWPORT = 0u
let VK_DYNAMIC_STATE_SCISSOR = 1u
let VK_DYNAMIC_STATE_DEPTH_BIAS = 3u
let VK_DYNAMIC_STATE_BLEND_CONSTANTS = 4u
let VK_DYNAMIC_STATE_STENCIL_REFERENCE = 8u

// Misc
let VK_SHARING_MODE_EXCLUSIVE = 0u
let VK_IMAGE_TYPE_1D = 0u
let VK_IMAGE_TYPE_2D = 1u
let VK_IMAGE_TYPE_3D = 2u
let VK_IMAGE_VIEW_TYPE_1D = 0u
let VK_IMAGE_VIEW_TYPE_2D = 1u
let VK_IMAGE_VIEW_TYPE_3D = 2u
let VK_IMAGE_VIEW_TYPE_CUBE = 3u
let VK_IMAGE_VIEW_TYPE_2D_ARRAY = 5u
let VK_IMAGE_TILING_OPTIMAL = 0u
let VK_SAMPLE_COUNT_1_BIT = 1u
let VK_POLYGON_MODE_FILL = 0u
let VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT = 1u
let VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 2u
let VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0u
let VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 1u
let VK_SUBPASS_CONTENTS_INLINE = 0u
let VK_INDEX_TYPE_UINT16 = 0u
let VK_INDEX_TYPE_UINT32 = 1u
let VK_SUBPASS_EXTERNAL = 0xFFFFFFFFu

// --- Structs (x86_64 Linux sequential layout) -----------------------------

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkApplicationInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable pApplicationName: nativeint
    val mutable applicationVersion: uint32
    val mutable pEngineName: nativeint
    val mutable engineVersion: uint32
    val mutable apiVersion: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkInstanceCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable pApplicationInfo: nativeint
    val mutable enabledLayerCount: uint32
    val mutable ppEnabledLayerNames: nativeint
    val mutable enabledExtensionCount: uint32
    val mutable ppEnabledExtensionNames: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkQueueFamilyProperties =
    val mutable queueFlags: uint32
    val mutable queueCount: uint32
    val mutable timestampValidBits: uint32
    val mutable minImageTransferGranularityWidth: uint32
    val mutable minImageTransferGranularityHeight: uint32
    val mutable minImageTransferGranularityDepth: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkImageFormatProperties =
    val mutable maxWidth: uint32
    val mutable maxHeight: uint32
    val mutable maxDepth: uint32
    val mutable maxMipLevels: uint32
    val mutable maxArrayLayers: uint32
    val mutable sampleCounts: uint32
    val mutable maxResourceSize: uint64

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDeviceQueueCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable queueFamilyIndex: uint32
    val mutable queueCount: uint32
    val mutable pQueuePriorities: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDeviceCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable queueCreateInfoCount: uint32
    val mutable pQueueCreateInfos: nativeint
    val mutable enabledLayerCount: uint32
    val mutable ppEnabledLayerNames: nativeint
    val mutable enabledExtensionCount: uint32
    val mutable ppEnabledExtensionNames: nativeint
    val mutable pEnabledFeatures: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkMemoryRequirements =
    val mutable size: uint64
    val mutable alignment: uint64
    val mutable memoryTypeBits: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkMemoryAllocateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable allocationSize: uint64
    val mutable memoryTypeIndex: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkBufferCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable size: uint64
    val mutable usage: uint32
    val mutable sharingMode: uint32
    val mutable queueFamilyIndexCount: uint32
    val mutable pQueueFamilyIndices: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkImageCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable imageType: uint32
    val mutable format: uint32
    val mutable width: uint32
    val mutable height: uint32
    val mutable depth: uint32
    val mutable mipLevels: uint32
    val mutable arrayLayers: uint32
    val mutable samples: uint32
    val mutable tiling: uint32
    val mutable usage: uint32
    val mutable sharingMode: uint32
    val mutable queueFamilyIndexCount: uint32
    val mutable pQueueFamilyIndices: nativeint
    val mutable initialLayout: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkImageSubresourceRange =
    val mutable aspectMask: uint32
    val mutable baseMipLevel: uint32
    val mutable levelCount: uint32
    val mutable baseArrayLayer: uint32
    val mutable layerCount: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkImageViewCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable image: uint64
    val mutable viewType: uint32
    val mutable format: uint32
    val mutable r: uint32
    val mutable g: uint32
    val mutable b: uint32
    val mutable a: uint32
    val mutable subresourceRange: VkImageSubresourceRange

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkSamplerCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable magFilter: uint32
    val mutable minFilter: uint32
    val mutable mipmapMode: uint32
    val mutable addressModeU: uint32
    val mutable addressModeV: uint32
    val mutable addressModeW: uint32
    val mutable mipLodBias: float32
    val mutable anisotropyEnable: uint32
    val mutable maxAnisotropy: float32
    val mutable compareEnable: uint32
    val mutable compareOp: uint32
    val mutable minLod: float32
    val mutable maxLod: float32
    val mutable borderColor: uint32
    val mutable unnormalizedCoordinates: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkShaderModuleCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable codeSize: unativeint
    val mutable pCode: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDescriptorSetLayoutBinding =
    val mutable binding: uint32
    val mutable descriptorType: uint32
    val mutable descriptorCount: uint32
    val mutable stageFlags: uint32
    val mutable pImmutableSamplers: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDescriptorSetLayoutCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable bindingCount: uint32
    val mutable pBindings: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDescriptorPoolSize =
    val mutable ``type``: uint32
    val mutable descriptorCount: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDescriptorPoolCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable maxSets: uint32
    val mutable poolSizeCount: uint32
    val mutable pPoolSizes: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDescriptorSetAllocateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable descriptorPool: uint64
    val mutable descriptorSetCount: uint32
    val mutable pSetLayouts: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDescriptorBufferInfo =
    val mutable buffer: uint64
    val mutable offset: uint64
    val mutable range: uint64

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkDescriptorImageInfo =
    val mutable sampler: uint64
    val mutable imageView: uint64
    val mutable imageLayout: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkWriteDescriptorSet =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable dstSet: uint64
    val mutable dstBinding: uint32
    val mutable dstArrayElement: uint32
    val mutable descriptorCount: uint32
    val mutable descriptorType: uint32
    val mutable pImageInfo: nativeint
    val mutable pBufferInfo: nativeint
    val mutable pTexelBufferView: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineLayoutCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable setLayoutCount: uint32
    val mutable pSetLayouts: nativeint
    val mutable pushConstantRangeCount: uint32
    val mutable pPushConstantRanges: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineShaderStageCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable stage: uint32
    val mutable ``module``: uint64
    val mutable pName: nativeint
    val mutable pSpecializationInfo: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkComputePipelineCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable stage: VkPipelineShaderStageCreateInfo
    val mutable layout: uint64
    val mutable basePipelineHandle: uint64
    val mutable basePipelineIndex: int32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkVertexInputBindingDescription =
    val mutable binding: uint32
    val mutable stride: uint32
    val mutable inputRate: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkVertexInputAttributeDescription =
    val mutable location: uint32
    val mutable binding: uint32
    val mutable format: uint32
    val mutable offset: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineVertexInputStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable vertexBindingDescriptionCount: uint32
    val mutable pVertexBindingDescriptions: nativeint
    val mutable vertexAttributeDescriptionCount: uint32
    val mutable pVertexAttributeDescriptions: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineInputAssemblyStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable topology: uint32
    val mutable primitiveRestartEnable: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkViewport =
    val mutable x: float32
    val mutable y: float32
    val mutable width: float32
    val mutable height: float32
    val mutable minDepth: float32
    val mutable maxDepth: float32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkRect2D =
    val mutable x: int32
    val mutable y: int32
    val mutable width: uint32
    val mutable height: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineViewportStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable viewportCount: uint32
    val mutable pViewports: nativeint
    val mutable scissorCount: uint32
    val mutable pScissors: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineRasterizationStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable depthClampEnable: uint32
    val mutable rasterizerDiscardEnable: uint32
    val mutable polygonMode: uint32
    val mutable cullMode: uint32
    val mutable frontFace: uint32
    val mutable depthBiasEnable: uint32
    val mutable depthBiasConstantFactor: float32
    val mutable depthBiasClamp: float32
    val mutable depthBiasSlopeFactor: float32
    val mutable lineWidth: float32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineMultisampleStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable rasterizationSamples: uint32
    val mutable sampleShadingEnable: uint32
    val mutable minSampleShading: float32
    val mutable pSampleMask: nativeint
    val mutable alphaToCoverageEnable: uint32
    val mutable alphaToOneEnable: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkStencilOpState =
    val mutable failOp: uint32
    val mutable passOp: uint32
    val mutable depthFailOp: uint32
    val mutable compareOp: uint32
    val mutable compareMask: uint32
    val mutable writeMask: uint32
    val mutable reference: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineDepthStencilStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable depthTestEnable: uint32
    val mutable depthWriteEnable: uint32
    val mutable depthCompareOp: uint32
    val mutable depthBoundsTestEnable: uint32
    val mutable stencilTestEnable: uint32
    val mutable front: VkStencilOpState
    val mutable back: VkStencilOpState
    val mutable minDepthBounds: float32
    val mutable maxDepthBounds: float32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineColorBlendAttachmentState =
    val mutable blendEnable: uint32
    val mutable srcColorBlendFactor: uint32
    val mutable dstColorBlendFactor: uint32
    val mutable colorBlendOp: uint32
    val mutable srcAlphaBlendFactor: uint32
    val mutable dstAlphaBlendFactor: uint32
    val mutable alphaBlendOp: uint32
    val mutable colorWriteMask: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineColorBlendStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable logicOpEnable: uint32
    val mutable logicOp: uint32
    val mutable attachmentCount: uint32
    val mutable pAttachments: nativeint
    val mutable blendConst0: float32
    val mutable blendConst1: float32
    val mutable blendConst2: float32
    val mutable blendConst3: float32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkPipelineDynamicStateCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable dynamicStateCount: uint32
    val mutable pDynamicStates: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkGraphicsPipelineCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable stageCount: uint32
    val mutable pStages: nativeint
    val mutable pVertexInputState: nativeint
    val mutable pInputAssemblyState: nativeint
    val mutable pTessellationState: nativeint
    val mutable pViewportState: nativeint
    val mutable pRasterizationState: nativeint
    val mutable pMultisampleState: nativeint
    val mutable pDepthStencilState: nativeint
    val mutable pColorBlendState: nativeint
    val mutable pDynamicState: nativeint
    val mutable layout: uint64
    val mutable renderPass: uint64
    val mutable subpass: uint32
    val mutable basePipelineHandle: uint64
    val mutable basePipelineIndex: int32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkAttachmentDescription =
    val mutable flags: uint32
    val mutable format: uint32
    val mutable samples: uint32
    val mutable loadOp: uint32
    val mutable storeOp: uint32
    val mutable stencilLoadOp: uint32
    val mutable stencilStoreOp: uint32
    val mutable initialLayout: uint32
    val mutable finalLayout: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkAttachmentReference =
    val mutable attachment: uint32
    val mutable layout: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkSubpassDescription =
    val mutable flags: uint32
    val mutable pipelineBindPoint: uint32
    val mutable inputAttachmentCount: uint32
    val mutable pInputAttachments: nativeint
    val mutable colorAttachmentCount: uint32
    val mutable pColorAttachments: nativeint
    val mutable pResolveAttachments: nativeint
    val mutable pDepthStencilAttachment: nativeint
    val mutable preserveAttachmentCount: uint32
    val mutable pPreserveAttachments: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkSubpassDependency =
    val mutable srcSubpass: uint32
    val mutable dstSubpass: uint32
    val mutable srcStageMask: uint32
    val mutable dstStageMask: uint32
    val mutable srcAccessMask: uint32
    val mutable dstAccessMask: uint32
    val mutable dependencyFlags: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkRenderPassCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable attachmentCount: uint32
    val mutable pAttachments: nativeint
    val mutable subpassCount: uint32
    val mutable pSubpasses: nativeint
    val mutable dependencyCount: uint32
    val mutable pDependencies: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkFramebufferCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable renderPass: uint64
    val mutable attachmentCount: uint32
    val mutable pAttachments: nativeint
    val mutable width: uint32
    val mutable height: uint32
    val mutable layers: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkCommandPoolCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable queueFamilyIndex: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkCommandBufferAllocateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable commandPool: uint64
    val mutable level: uint32
    val mutable commandBufferCount: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkCommandBufferBeginInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32
    val mutable pInheritanceInfo: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkClearValue =
    val mutable v0: uint32
    val mutable v1: uint32
    val mutable v2: uint32
    val mutable v3: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkRenderPassBeginInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable renderPass: uint64
    val mutable framebuffer: uint64
    val mutable renderArea: VkRect2D
    val mutable clearValueCount: uint32
    val mutable pClearValues: nativeint

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkMemoryBarrier =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable srcAccessMask: uint32
    val mutable dstAccessMask: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkImageMemoryBarrier =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable srcAccessMask: uint32
    val mutable dstAccessMask: uint32
    val mutable oldLayout: uint32
    val mutable newLayout: uint32
    val mutable srcQueueFamilyIndex: uint32
    val mutable dstQueueFamilyIndex: uint32
    val mutable image: uint64
    val mutable subresourceRange: VkImageSubresourceRange

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkBufferCopy =
    val mutable srcOffset: uint64
    val mutable dstOffset: uint64
    val mutable size: uint64

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkImageSubresourceLayers =
    val mutable aspectMask: uint32
    val mutable mipLevel: uint32
    val mutable baseArrayLayer: uint32
    val mutable layerCount: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkBufferImageCopy =
    val mutable bufferOffset: uint64
    val mutable bufferRowLength: uint32
    val mutable bufferImageHeight: uint32
    val mutable imageSubresource: VkImageSubresourceLayers
    val mutable offsetX: int32
    val mutable offsetY: int32
    val mutable offsetZ: int32
    val mutable extentW: uint32
    val mutable extentH: uint32
    val mutable extentD: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkImageCopy =
    val mutable srcSubresource: VkImageSubresourceLayers
    val mutable srcOffsetX: int32
    val mutable srcOffsetY: int32
    val mutable srcOffsetZ: int32
    val mutable dstSubresource: VkImageSubresourceLayers
    val mutable dstOffsetX: int32
    val mutable dstOffsetY: int32
    val mutable dstOffsetZ: int32
    val mutable extentW: uint32
    val mutable extentH: uint32
    val mutable extentD: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkFenceCreateInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable flags: uint32

[<Struct; StructLayout(LayoutKind.Sequential)>]
type VkSubmitInfo =
    val mutable sType: uint32
    val mutable pNext: nativeint
    val mutable waitSemaphoreCount: uint32
    val mutable pWaitSemaphores: nativeint
    val mutable pWaitDstStageMask: nativeint
    val mutable commandBufferCount: uint32
    val mutable pCommandBuffers: nativeint
    val mutable signalSemaphoreCount: uint32
    val mutable pSignalSemaphores: nativeint

// --- P/Invoke functions -----------------------------------------------------

[<DllImport(LibVulkan)>]
extern int vkCreateInstance(VkInstanceCreateInfo& pCreateInfo, nativeint pAllocator, nativeint& pInstance)

[<DllImport(LibVulkan)>]
extern void vkDestroyInstance(nativeint instance, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkEnumeratePhysicalDevices(nativeint instance, uint32& pPhysicalDeviceCount, nativeint pPhysicalDevices)

[<DllImport(LibVulkan)>]
extern void vkGetPhysicalDeviceProperties(nativeint physicalDevice, nativeint pProperties)

[<DllImport(LibVulkan)>]
extern void vkGetPhysicalDeviceProperties2(nativeint physicalDevice, nativeint pProperties)

[<DllImport(LibVulkan)>]
extern void vkGetPhysicalDeviceMemoryProperties(nativeint physicalDevice, nativeint pMemoryProperties)

[<DllImport(LibVulkan)>]
extern void vkGetPhysicalDeviceQueueFamilyProperties(nativeint physicalDevice, uint32& pQueueFamilyPropertyCount, nativeint pQueueFamilyProperties)

[<DllImport(LibVulkan)>]
extern int vkGetPhysicalDeviceImageFormatProperties(nativeint physicalDevice, uint32 format, uint32 imageType, uint32 tiling, uint32 usage, uint32 flags, VkImageFormatProperties& pImageFormatProperties)

[<DllImport(LibVulkan)>]
extern int vkCreateDevice(nativeint physicalDevice, VkDeviceCreateInfo& pCreateInfo, nativeint pAllocator, nativeint& pDevice)

[<DllImport(LibVulkan)>]
extern void vkDestroyDevice(nativeint device, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern void vkGetDeviceQueue(nativeint device, uint32 queueFamilyIndex, uint32 queueIndex, nativeint& pQueue)

[<DllImport(LibVulkan)>]
extern int vkDeviceWaitIdle(nativeint device)

[<DllImport(LibVulkan)>]
extern int vkCreateBuffer(nativeint device, VkBufferCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pBuffer)

[<DllImport(LibVulkan)>]
extern void vkDestroyBuffer(nativeint device, uint64 buffer, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern void vkGetBufferMemoryRequirements(nativeint device, uint64 buffer, VkMemoryRequirements& pMemoryRequirements)

[<DllImport(LibVulkan)>]
extern int vkBindBufferMemory(nativeint device, uint64 buffer, uint64 memory, uint64 memoryOffset)

[<DllImport(LibVulkan)>]
extern int vkCreateImage(nativeint device, VkImageCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pImage)

[<DllImport(LibVulkan)>]
extern void vkDestroyImage(nativeint device, uint64 image, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern void vkGetImageMemoryRequirements(nativeint device, uint64 image, VkMemoryRequirements& pMemoryRequirements)

[<DllImport(LibVulkan)>]
extern int vkBindImageMemory(nativeint device, uint64 image, uint64 memory, uint64 memoryOffset)

[<DllImport(LibVulkan)>]
extern int vkCreateImageView(nativeint device, VkImageViewCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pView)

[<DllImport(LibVulkan)>]
extern void vkDestroyImageView(nativeint device, uint64 imageView, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkAllocateMemory(nativeint device, VkMemoryAllocateInfo& pAllocateInfo, nativeint pAllocator, uint64& pMemory)

[<DllImport(LibVulkan)>]
extern void vkFreeMemory(nativeint device, uint64 memory, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkMapMemory(nativeint device, uint64 memory, uint64 offset, uint64 size, uint32 flags, nativeint& ppData)

[<DllImport(LibVulkan)>]
extern void vkUnmapMemory(nativeint device, uint64 memory)

[<DllImport(LibVulkan)>]
extern int vkCreateSampler(nativeint device, VkSamplerCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pSampler)

[<DllImport(LibVulkan)>]
extern void vkDestroySampler(nativeint device, uint64 sampler, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkCreateShaderModule(nativeint device, VkShaderModuleCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pShaderModule)

[<DllImport(LibVulkan)>]
extern void vkDestroyShaderModule(nativeint device, uint64 shaderModule, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkCreateDescriptorSetLayout(nativeint device, VkDescriptorSetLayoutCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pSetLayout)

[<DllImport(LibVulkan)>]
extern void vkDestroyDescriptorSetLayout(nativeint device, uint64 descriptorSetLayout, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkCreateDescriptorPool(nativeint device, VkDescriptorPoolCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pDescriptorPool)

[<DllImport(LibVulkan)>]
extern void vkDestroyDescriptorPool(nativeint device, uint64 descriptorPool, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkAllocateDescriptorSets(nativeint device, VkDescriptorSetAllocateInfo& pAllocateInfo, uint64& pDescriptorSets)

[<DllImport(LibVulkan)>]
extern int vkFreeDescriptorSets(nativeint device, uint64 descriptorPool, uint32 descriptorSetCount, uint64& pDescriptorSets)

[<DllImport(LibVulkan)>]
extern void vkUpdateDescriptorSets(nativeint device, uint32 descriptorWriteCount, nativeint pDescriptorWrites, uint32 descriptorCopyCount, nativeint pDescriptorCopies)

[<DllImport(LibVulkan)>]
extern int vkCreatePipelineLayout(nativeint device, VkPipelineLayoutCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pPipelineLayout)

[<DllImport(LibVulkan)>]
extern void vkDestroyPipelineLayout(nativeint device, uint64 pipelineLayout, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkCreateComputePipelines(nativeint device, uint64 pipelineCache, uint32 createInfoCount, VkComputePipelineCreateInfo& pCreateInfos, nativeint pAllocator, uint64& pPipelines)

[<DllImport(LibVulkan)>]
extern int vkCreateGraphicsPipelines(nativeint device, uint64 pipelineCache, uint32 createInfoCount, VkGraphicsPipelineCreateInfo& pCreateInfos, nativeint pAllocator, uint64& pPipelines)

[<DllImport(LibVulkan)>]
extern void vkDestroyPipeline(nativeint device, uint64 pipeline, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkCreateRenderPass(nativeint device, VkRenderPassCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pRenderPass)

[<DllImport(LibVulkan)>]
extern void vkDestroyRenderPass(nativeint device, uint64 renderPass, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkCreateFramebuffer(nativeint device, VkFramebufferCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pFramebuffer)

[<DllImport(LibVulkan)>]
extern void vkDestroyFramebuffer(nativeint device, uint64 framebuffer, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkCreateCommandPool(nativeint device, VkCommandPoolCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pCommandPool)

[<DllImport(LibVulkan)>]
extern void vkDestroyCommandPool(nativeint device, uint64 commandPool, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkAllocateCommandBuffers(nativeint device, VkCommandBufferAllocateInfo& pAllocateInfo, nativeint& pCommandBuffers)

[<DllImport(LibVulkan)>]
extern void vkFreeCommandBuffers(nativeint device, uint64 commandPool, uint32 commandBufferCount, nativeint& pCommandBuffers)

[<DllImport(LibVulkan)>]
extern int vkBeginCommandBuffer(nativeint commandBuffer, VkCommandBufferBeginInfo& pBeginInfo)

[<DllImport(LibVulkan)>]
extern int vkEndCommandBuffer(nativeint commandBuffer)

[<DllImport(LibVulkan)>]
extern void vkCmdPipelineBarrier(nativeint commandBuffer, uint32 srcStageMask, uint32 dstStageMask, uint32 dependencyFlags, uint32 memoryBarrierCount, nativeint pMemoryBarriers, uint32 bufferMemoryBarrierCount, nativeint pBufferMemoryBarriers, uint32 imageMemoryBarrierCount, nativeint pImageMemoryBarriers)

[<DllImport(LibVulkan)>]
extern void vkCmdBeginRenderPass(nativeint commandBuffer, VkRenderPassBeginInfo& pRenderPassBegin, uint32 contents)

[<DllImport(LibVulkan)>]
extern void vkCmdEndRenderPass(nativeint commandBuffer)

[<DllImport(LibVulkan)>]
extern void vkCmdBindPipeline(nativeint commandBuffer, uint32 pipelineBindPoint, uint64 pipeline)

[<DllImport(LibVulkan)>]
extern void vkCmdBindDescriptorSets(nativeint commandBuffer, uint32 pipelineBindPoint, uint64 layout, uint32 firstSet, uint32 descriptorSetCount, uint64& pDescriptorSets, uint32 dynamicOffsetCount, nativeint pDynamicOffsets)

[<DllImport(LibVulkan)>]
extern void vkCmdBindVertexBuffers(nativeint commandBuffer, uint32 firstBinding, uint32 bindingCount, uint64& pBuffers, uint64& pOffsets)

[<DllImport(LibVulkan)>]
extern void vkCmdBindIndexBuffer(nativeint commandBuffer, uint64 buffer, uint64 offset, uint32 indexType)

[<DllImport(LibVulkan)>]
extern void vkCmdSetViewport(nativeint commandBuffer, uint32 firstViewport, uint32 viewportCount, VkViewport& pViewports)

[<DllImport(LibVulkan)>]
extern void vkCmdSetScissor(nativeint commandBuffer, uint32 firstScissor, uint32 scissorCount, VkRect2D& pScissors)

[<DllImport(LibVulkan)>]
extern void vkCmdSetDepthBias(nativeint commandBuffer, float32 depthBiasConstantFactor, float32 depthBiasClamp, float32 depthBiasSlopeFactor)

[<DllImport(LibVulkan)>]
extern void vkCmdSetBlendConstants(nativeint commandBuffer, float32[] blendConstants)

[<DllImport(LibVulkan)>]
extern void vkCmdSetStencilReference(nativeint commandBuffer, uint32 faceMask, uint32 reference)

[<DllImport(LibVulkan)>]
extern void vkCmdDraw(nativeint commandBuffer, uint32 vertexCount, uint32 instanceCount, uint32 firstVertex, uint32 firstInstance)

[<DllImport(LibVulkan)>]
extern void vkCmdDrawIndexed(nativeint commandBuffer, uint32 indexCount, uint32 instanceCount, uint32 firstIndex, int32 vertexOffset, uint32 firstInstance)

[<DllImport(LibVulkan)>]
extern void vkCmdDispatch(nativeint commandBuffer, uint32 groupCountX, uint32 groupCountY, uint32 groupCountZ)

[<DllImport(LibVulkan)>]
extern void vkCmdCopyBuffer(nativeint commandBuffer, uint64 srcBuffer, uint64 dstBuffer, uint32 regionCount, VkBufferCopy& pRegions)

[<DllImport(LibVulkan)>]
extern void vkCmdCopyBufferToImage(nativeint commandBuffer, uint64 srcBuffer, uint64 dstImage, uint32 dstImageLayout, uint32 regionCount, VkBufferImageCopy& pRegions)

[<DllImport(LibVulkan)>]
extern void vkCmdCopyImageToBuffer(nativeint commandBuffer, uint64 srcImage, uint32 srcImageLayout, uint64 dstBuffer, uint32 regionCount, VkBufferImageCopy& pRegions)

[<DllImport(LibVulkan)>]
extern void vkCmdCopyImage(nativeint commandBuffer, uint64 srcImage, uint32 srcImageLayout, uint64 dstImage, uint32 dstImageLayout, uint32 regionCount, VkImageCopy& pRegions)

[<DllImport(LibVulkan)>]
extern void vkCmdClearColorImage(nativeint commandBuffer, uint64 image, uint32 imageLayout, VkClearValue& pColor, uint32 rangeCount, VkImageSubresourceRange& pRanges)

[<DllImport(LibVulkan)>]
extern int vkCreateFence(nativeint device, VkFenceCreateInfo& pCreateInfo, nativeint pAllocator, uint64& pFence)

[<DllImport(LibVulkan)>]
extern void vkDestroyFence(nativeint device, uint64 fence, nativeint pAllocator)

[<DllImport(LibVulkan)>]
extern int vkWaitForFences(nativeint device, uint32 fenceCount, uint64& pFences, uint32 waitAll, uint64 timeout)

[<DllImport(LibVulkan)>]
extern int vkQueueSubmit(nativeint queue, uint32 submitCount, VkSubmitInfo& pSubmits, uint64 fence)
