-- Forge allows one publish entry per registry and ecosystem in an action, so
-- each package is published by its own action.
local function nuget(id)
    return function(_)
        return {
            output = "package",
            base = "set -euo pipefail; python3 .forge/publish-nuget " .. id,
            packages = {
                read = { { registry = "41021897", ecosystem = "nuget" } },
                publish = { { registry = "41021897", ecosystem = "nuget", mode = "explicit", prefix = id } },
            },
        }
    end
end

return {
    select = function(ctx)
        if string.match(ctx.ref_name, "^refs/tags/v%d+%.%d+%.%d+$") then
            return {
                "publish-core",
                "publish-intel",
                "publish-backends",
                "publish-frontends",
                "publish-gles3",
                "publish-vulkan",
            }
        end
        return {}
    end,
    ["publish-core"] = nuget("Rbt.Gpu.Core"),
    ["publish-intel"] = nuget("Rbt.Gpu.Intel"),
    ["publish-backends"] = nuget("Rbt.Gpu.Backends"),
    ["publish-frontends"] = nuget("Rbt.Gpu.Frontends"),
    ["publish-gles3"] = nuget("Rbt.Gpu.Gles3"),
    ["publish-vulkan"] = nuget("Rbt.Gpu.Vulkan"),
}
